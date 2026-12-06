#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen/hip/kvarn_layout.hpp"
#include "tests/support/kv_record.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/attention/kvarn.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {

namespace kvarn = gufo::testing::kvarn;
using gufo::hip::kKvarnFp16Tokens;
using gufo::hip::kKvarnGroupTokens;
using gufo::hip::KvarnFp16Row;
using gufo::hip::KvarnKvView;
using gufo::hip::KvarnRecord;
using gufo::test::DeviceBuffer;

constexpr unsigned kHeads = 24, kKvHeads = 4, kGqa = 6, kDim = 256;
constexpr unsigned kGroup = kKvarnGroupTokens, kRowWidth = kKvHeads * kDim;
constexpr unsigned kLayers = 2, kLayer = 1;
constexpr std::size_t kFp16LayerElements =
    static_cast<std::size_t>(kKvarnFp16Tokens) * kRowWidth;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << '\n';
  if (!ok)
    ++failures;
}

void ParallelFor(std::size_t n, const std::function<void(std::size_t)>& f) {
  const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (std::size_t i; (i = next++) < n;)
        f(i);
    });
  for (auto& thread : pool)
    thread.join();
}

// FP16 -> rotated FP16, the K0 reference's rotation of a stored row.
void RotateRow(const std::uint16_t* in, std::uint16_t* out) {
  std::vector<float> x(kDim);
  for (unsigned d = 0; d < kDim; ++d)
    x[d] = kvarn::HalfToFloat(in[d]);
  kvarn::Hadamard(x);
  for (unsigned d = 0; d < kDim; ++d)
    out[d] = kvarn::FloatToHalf(x[d]);
}

template<class T>
void Hadamard(T* x) {
  for (unsigned length = 1; length < kDim; length <<= 1)
    for (unsigned i = 0; i < kDim; i += length << 1)
      for (unsigned j = i; j < i + length; ++j) {
        const T a = x[j], b = x[j + length];
        x[j] = a + b;
        x[j + length] = a - b;
      }
  for (unsigned i = 0; i < kDim; ++i)
    x[i] /= 16.0;
}

// K rows with per-channel offsets and outlier channels, V rows plain.
struct Rows {
  std::vector<float> k, v;  // [token][kv][256]
};
Rows RandomRows(unsigned tokens, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> gain(kRowWidth), mean(kRowWidth);
  for (unsigned i = 0; i < kRowWidth; ++i) {
    const bool outlier = (i * 2654435761U >> 7) % 37 == 0;
    gain[i] = outlier ? 6.0F : 0.5F + 0.5F * std::abs(normal(rng));
    mean[i] = outlier ? 3.0F * normal(rng) : 0.3F * normal(rng);
  }
  Rows rows;
  rows.k.resize(static_cast<std::size_t>(tokens) * kRowWidth);
  rows.v.resize(rows.k.size());
  for (std::size_t i = 0; i < rows.k.size(); ++i) {
    rows.k[i] = normal(rng) * gain[i % kRowWidth] + mean[i % kRowWidth];
    rows.v[i] = normal(rng);
  }
  return rows;
}

std::vector<std::uint16_t> ToHalf(std::span<const float> x) {
  std::vector<std::uint16_t> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = kvarn::FloatToHalf(x[i]);
  return out;
}

// One sequence's KVarN storage on the device: the record plane of a pool
// whose blocks the table scatters, and the FP16 sink and tail plane.
struct Storage {
  int bits;
  unsigned pool_blocks;
  std::size_t record_row;
  std::vector<std::uint32_t> table;
  DeviceBuffer<std::uint8_t> records;
  DeviceBuffer<std::uint32_t> blocks;
  DeviceBuffer<std::uint16_t> k_rows, v_rows;
  DeviceBuffer<unsigned> counters;

  Storage(int value_bits, unsigned logical_blocks)
      : bits(value_bits),
        pool_blocks(logical_blocks + 3),
        record_row(kKvHeads * KvarnRecord(value_bits).bytes),
        records(std::size_t{kLayers} * pool_blocks * 2 * record_row),
        k_rows(kLayers * kFp16LayerElements),
        v_rows(kLayers * kFp16LayerElements),
        counters(std::vector<unsigned>(kKvHeads, 0)) {
    // Reversed, above the spare blocks, so a kernel that ignores the table
    // reads the wrong records.
    for (unsigned b = 0; b < logical_blocks; ++b)
      table.push_back(pool_blocks - 1 - b);
    std::vector<std::uint32_t> sorted = table;
    std::ranges::sort(sorted);
    if (std::ranges::adjacent_find(sorted) != sorted.end())
      throw std::logic_error("test block table repeats a block");
    blocks = DeviceBuffer<std::uint32_t>(table);
    HIP_CHECK(hipMemset(records.data(), 0x7b, records.size()));
    HIP_CHECK(hipMemset(k_rows.data(), 0, k_rows.size() * 2));
    HIP_CHECK(hipMemset(v_rows.data(), 0, v_rows.size() * 2));
  }
  [[nodiscard]] KvarnKvView View() {
    return {.value_bits = bits,
            .kv_heads = kKvHeads,
            .records = records.data(),
            .records_layer_pitch = std::size_t{pool_blocks} * 2 * record_row,
            .blocks = blocks.data(),
            .k_rows = k_rows.data(),
            .v_rows = v_rows.data(),
            .counters = counters.data()};
  }
  // Host offset of a group's record in one layer.
  [[nodiscard]] std::size_t RecordOffset(unsigned layer, unsigned group,
                                         unsigned kv) const {
    return layer * (std::size_t{pool_blocks} * 2 * record_row) +
           (std::size_t{table[group / 2]} * 2 + group % 2) * record_row +
           kv * KvarnRecord(bits).bytes;
  }
};

// A record -> logical tiles: K [256 channels][128 tokens], V [128][256].
kvarn::QuantizedTile Unpack(const std::uint8_t* record, int bits, bool key) {
  const auto r = KvarnRecord(bits);
  kvarn::QuantizedTile out;
  const auto halves = [&](std::size_t offset, std::size_t n) {
    std::vector<std::uint16_t> v(n);
    std::memcpy(v.data(), record + offset, 2 * n);
    return v;
  };
  if (key) {
    out.codes.resize(kDim * kGroup);
    const auto* words = reinterpret_cast<const std::uint32_t*>(record);
    for (unsigned t = 0; t < kGroup; ++t)
      for (unsigned c = 0; c < kDim; ++c) {
        const unsigned j = c % 8;
        const unsigned nibble = (j % 2 == 0) ? j / 2 : 4 + j / 2;
        out.codes[c * kGroup + t] =
            (words[t * 32 + c / 8] >> (4 * nibble)) & 15;
      }
    out.scale = halves(r.k_scale, kDim);
    out.zero = halves(r.k_zero, kDim);
    out.column = halves(r.k_column, kGroup);
  } else {
    out.codes.resize(kGroup * kDim);
    const auto* words =
        reinterpret_cast<const std::uint32_t*>(record + r.v_codes);
    for (unsigned c = 0; c < kDim; ++c)
      for (unsigned t = 0; t < kGroup; ++t) {
        unsigned code;
        if (bits == 2) {
          const unsigned u = t % 16;
          const unsigned crumb = (u % 2 == 0) ? u / 2 : 8 + u / 2;
          code = (words[c * 8 + t / 16] >> (2 * crumb)) & 3;
        } else {
          const unsigned u = t % 8;
          const unsigned nibble = (u % 2 == 0) ? u / 2 : 4 + u / 2;
          code = (words[c * 16 + t / 8] >> (4 * nibble)) & 15;
        }
        out.codes[t * kDim + c] = static_cast<std::uint8_t>(code);
      }
    out.scale = halves(r.v_scale, kGroup);
    out.zero = halves(r.v_zero, kGroup);
    out.column = halves(r.v_column, kDim);
  }
  return out;
}

// Scalar Hadamard of the FP16 input, followed by the K and V record definition.
kvarn::QuantizedTile ReferenceTile(const Rows& rows, unsigned first,
                                   unsigned head, bool key, int bits) {
  const auto& input = key ? rows.k : rows.v;
  std::vector<float> tile(kDim * kGroup), row(kDim);
  for (unsigned t = 0; t < kGroup; ++t) {
    const auto at = (std::size_t{first + t} * kKvHeads + head) * kDim;
    for (unsigned d = 0; d < kDim; ++d)
      row[d] = kvarn::RoundHalf(input[at + d]);
    kvarn::Hadamard(row);
    for (unsigned d = 0; d < kDim; ++d)
      tile[key ? d * kGroup + t : t * kDim + d] = kvarn::RoundHalf(row[d]);
  }
  return kvarn::QuantizeTileCodes(tile, key ? kDim : kGroup,
                                  key ? kGroup : kDim, key ? 4 : bits, true, 8);
}

double RecordError(const std::uint8_t* bytes, int bits, bool key,
                   const kvarn::QuantizedTile& expected) {
  const auto got = Unpack(bytes, bits, key);
  return gufo::testing::kv::TileError(expected, [&](unsigned r, unsigned c) {
    return gufo::testing::kv::TileValue(got, r, c);
  });
}

// Recompute both differing records and boundary records from the accepted
// logical rows. Identical interior records avoid duplicate CPU balancing.
double CheckStoredRows(const Storage& first, const Storage& second,
                       const Rows& accepted, unsigned length,
                       unsigned flushed) {
  const auto a = first.records.CopyToHost(), b = second.records.CopyToHost();
  const auto ak = first.k_rows.CopyToHost(), bk = second.k_rows.CopyToHost();
  const auto av = first.v_rows.CopyToHost(), bv = second.v_rows.CopyToHost();
  double worst = 0;
  for (unsigned layer = 0; layer < kLayers; ++layer)
    for (unsigned h = 0; h < kKvHeads; ++h) {
      for (unsigned g = 1; g < flushed / kGroup; ++g) {
        const auto* x = a.data() + first.RecordOffset(layer, g, h);
        const auto* y = b.data() + second.RecordOffset(layer, g, h);
        if (g != 1 && g + 1 != flushed / kGroup &&
            std::memcmp(x, y, KvarnRecord(first.bits).bytes) == 0)
          continue;
        for (bool key : {true, false}) {
          const auto ref =
              ReferenceTile(accepted, g * kGroup, h, key, first.bits);
          for (const auto* record : {x, y})
            worst = std::max(worst, RecordError(record, first.bits, key, ref));
        }
      }
      for (unsigned t = 0; t < length; ++t) {
        if (t >= kGroup && t < flushed)
          continue;
        const auto offset = layer * kFp16LayerElements +
                            std::size_t{KvarnFp16Row(t)} * kRowWidth + h * kDim;
        for (bool key : {true, false}) {
          const auto& src = key ? accepted.k : accepted.v;
          const auto& x = key ? ak : av;
          const auto& y = key ? bk : bv;
          const auto input = std::span(src).subspan(
              (std::size_t{t} * kKvHeads + h) * kDim, kDim);
          std::vector<float> ref(kDim);
          std::ranges::transform(input, ref.begin(), kvarn::RoundHalf);
          kvarn::Hadamard(ref);
          for (unsigned d = 0; d < kDim; ++d)
            for (auto half : {x[offset + d], y[offset + d]})
              if (!gufo::testing::kv::Within(
                      kvarn::HalfToFloat(half), ref[d],
                      gufo::testing::kv::HalfStep(ref[d]) + 1e-6F))
                return INFINITY;
        }
      }
    }
  return worst;
}

// Dequantized [token 128][channel 256] rows (rotated frame) of a record.
std::vector<float> DequantRows(const std::uint8_t* record, int bits, bool key) {
  const auto t = Unpack(record, bits, key);
  std::vector<float> out(kGroup * kDim);
  const std::size_t cols = key ? kGroup : kDim;
  const std::size_t rows = key ? kDim : kGroup;
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < cols; ++c) {
      const float value = (static_cast<float>(t.codes[r * cols + c]) *
                               kvarn::HalfToFloat(t.scale[r]) +
                           kvarn::HalfToFloat(t.zero[r])) *
                          kvarn::HalfToFloat(t.column[c]);
      const std::size_t token = key ? c : r, channel = key ? r : c;
      out[token * kDim + channel] = value;
    }
  return out;
}

// Causal gated attention in F32; key/value(t, kv) give 256 floats.
std::vector<float> Attention(
    std::span<const float> q, std::span<const float> gate, unsigned rows,
    unsigned length, bool rotate,
    const std::function<const float*(unsigned, unsigned)>& key,
    const std::function<const float*(unsigned, unsigned)>& value,
    bool round_q = false) {
  std::vector<float> out(static_cast<std::size_t>(rows) * kHeads * kDim);
  ParallelFor(rows * kHeads, [&](std::size_t index) {
    const unsigned r = index / kHeads, head = index % kHeads, kv = head / kGqa;
    float qv[kDim];
    for (unsigned d = 0; d < kDim; ++d)
      qv[d] = q[index * kDim + d];
    if (rotate || round_q)
      Hadamard(qv);
    if (round_q) {
      // The kernel's FP16 query in the rotated frame.
      for (unsigned d = 0; d < kDim; ++d)
        qv[d] = kvarn::RoundHalf(static_cast<float>(qv[d]));
      if (!rotate)
        Hadamard(qv);
    }
    const unsigned last = length - rows + r;
    std::vector<float> s(last + 1);
    float mx = -INFINITY;
    for (unsigned t = 0; t <= last; ++t) {
      const float* k = key(t, kv);
      float dot = 0;
      for (unsigned d = 0; d < kDim; ++d)
        dot += qv[d] * k[d];
      s[t] = dot / 16.F;
      mx = std::max(mx, s[t]);
    }
    float sum = 0, o[kDim] = {};
    for (unsigned t = 0; t <= last; ++t) {
      const float p = std::exp(s[t] - mx);
      sum += p;
      const float* v = value(t, kv);
      for (unsigned d = 0; d < kDim; ++d)
        o[d] += p * v[d];
    }
    for (unsigned d = 0; d < kDim; ++d)
      o[d] /= sum;
    if (rotate)
      Hadamard(o);
    for (unsigned d = 0; d < kDim; ++d)
      out[index * kDim + d] =
          o[d] / (1.F + std::exp(-static_cast<float>(gate[index * kDim + d])));
  });
  return out;
}

double RelativeError(std::span<const float> got,
                     const std::vector<float>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    if (!std::isfinite(d))
      return INFINITY;
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / den);
}

std::vector<float> RandomFloats(std::size_t n, unsigned seed, float sigma) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0F, sigma);
  std::vector<float> x(n);
  for (auto& v : x)
    v = normal(rng);
  return x;
}

// Write: rows across the sink/ring boundary and the ring wrap, with host
// and device positions, are the K0 rotation of the FP16 rows within FP16
// storage precision.
void TestWrite() {
  Storage storage(2, 4);
  struct Case {
    unsigned start, rows;
    bool device_position;
  };
  for (const Case c :
       {Case{0, 1, false}, Case{124, 8, false}, Case{380, 8, true},
        Case{511, 1, true}, Case{256, 129, false}}) {
    const auto rows = RandomRows(c.rows, 17 + c.start);
    DeviceBuffer<float> k(rows.k), v(rows.v);
    DeviceBuffer<std::uint32_t> pos(std::vector<std::uint32_t>{c.start});
    gufo::hip::LaunchKvarnWriteRows(k.data(), v.data(), storage.View(), kLayer,
                                    c.device_position ? pos.data() : nullptr,
                                    c.device_position ? 0 : c.start, c.rows,
                                    nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto kh = storage.k_rows.CopyToHost();
    const auto vh = storage.v_rows.CopyToHost();
    std::size_t mismatches = 0;
    for (unsigned r = 0; r < c.rows; ++r)
      for (unsigned kv = 0; kv < kKvHeads; ++kv)
        for (const bool key : {true, false}) {
          const auto& src = key ? rows.k : rows.v;
          const auto half = ToHalf(std::span(src).subspan(
              (static_cast<std::size_t>(r) * kKvHeads + kv) * kDim, kDim));
          std::uint16_t expected[kDim];
          RotateRow(half.data(), expected);
          const auto& got = key ? kh : vh;
          const std::size_t base =
              kLayer * kFp16LayerElements +
              static_cast<std::size_t>(KvarnFp16Row(c.start + r)) * kRowWidth +
              kv * kDim;
          for (unsigned d = 0; d < kDim; ++d)
            mismatches += !gufo::testing::kv::Within(
                kvarn::HalfToFloat(got[base + d]),
                kvarn::HalfToFloat(expected[d]),
                gufo::testing::kv::HalfStep(kvarn::HalfToFloat(expected[d])));
        }
    Check(mismatches == 0, "write start=" + std::to_string(c.start) +
                               " rows=" + std::to_string(c.rows) +
                               (c.device_position ? " device" : " host") +
                               " mismatches=" + std::to_string(mismatches));
  }
}

template<unsigned Width, int ValueBits>
void TestNarrowRecord() {
  using namespace gufo::hip;
  constexpr unsigned heads = 3, n = kGroup * heads * Width;
  using Reader =
      attention::PagedPairRecords<4, ValueBits, KvarnValueOrder::kChannelMajor,
                                  Width>;
  constexpr auto record_bytes = Reader::layout.bytes;
  const auto k = RandomFloats(n, 77 + Width, 1.F),
             v = RandomFloats(n, 31 + Width, 1.F);
  DeviceBuffer<float> dk(k), dv(v);
  DeviceBuffer<std::uint16_t> pk(kKvarnFp16Tokens * heads * Width),
      pv(pk.size());
  DeviceBuffer<std::uint8_t> records(
      std::vector<std::uint8_t>(4 * heads * record_bytes, 0xCD));
  DeviceBuffer<unsigned> table(std::vector<unsigned>{1});
  KvarnKvView view{.value_bits = ValueBits,
                   .kv_heads = heads,
                   .head_dim = Width,
                   .records = records.data(),
                   .records_layer_pitch = records.size(),
                   .blocks = table.data(),
                   .k_rows = pk.data(),
                   .v_rows = pv.data()};
  LaunchKvarnWriteRows(dk.data(), dv.data(), view, 0, nullptr, kGroup, kGroup,
                       nullptr);
  LaunchKvarnFlush(view, 1, 1, 1, nullptr);
  const auto got = records.CopyToHost();
  const auto first = 3 * heads * record_bytes;
  Check(std::all_of(got.begin(), got.begin() + first,
                    [](auto b) { return b == 0xCD; }),
        "untouched KV pages");
  double worst = 0;
  constexpr unsigned start = 2 * kGroup, rows = 2,
                     query_width = heads * kKvarnGqa * Width;
  std::vector<float> expected(query_width);
  for (unsigned h = 0; h < heads; ++h) {
    const auto* record = got.data() + first + h * record_bytes;
    for (bool key : {true, false}) {
      const auto& input = key ? k : v;
      std::vector<float> tile(kGroup * Width), row(Width);
      for (unsigned t = 0; t < kGroup; ++t) {
        for (unsigned c = 0; c < Width; ++c)
          row[c] = kvarn::RoundHalf(input[(t * heads + h) * Width + c]);
        kvarn::Hadamard(row);
        for (unsigned c = 0; c < Width; ++c)
          tile[key ? c * kGroup + t : t * Width + c] = kvarn::RoundHalf(row[c]);
      }
      const auto ref = kvarn::QuantizeTileCodes(tile, key ? Width : kGroup,
                                                key ? kGroup : Width,
                                                key ? 4 : ValueBits, true, 8);
      // Zero queries weight every visible value equally. The prefix has a
      // zero sink, one complete record, and two zero tail tokens.
      if (!key) {
        std::fill(row.begin(), row.end(), 0.F);
        for (unsigned t = 0; t < kGroup; ++t)
          for (unsigned c = 0; c < Width; ++c)
            row[c] += gufo::testing::kv::TileValue(ref, t, c);
        kvarn::Hadamard(row);
        for (unsigned q = 0; q < kKvarnGqa; ++q)
          for (unsigned c = 0; c < Width; ++c)
            expected[(h * kKvarnGqa + q) * Width + c] = row[c] / (start + rows);
      }
      Reader reader{};
      worst = std::max(
          worst, gufo::testing::kv::TileError(ref, [&](unsigned r, unsigned c) {
            return key ? reader.template Read<true>(record, c, r)
                       : reader.template Read<false>(record, r, c);
          }));
    }
  }
  Check(worst <= 0.003, "narrow rotate/write/flush D=" + std::to_string(Width) +
                            " F32 relative L2=" + std::to_string(worst));
  HIP_CHECK(hipMemset(pk.data(), 0, pk.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMemset(pv.data(), 0, pv.size() * sizeof(std::uint16_t)));
  DeviceBuffer<float> zeros(std::vector<float>(rows * query_width, 0.F));
  DeviceBuffer<float> output(std::vector<float>(rows * query_width, -17.F));
  DeviceBuffer<float> scratch(KvarnScratchElements(rows, 1, heads, Width));
  LaunchKvarnDecodeAttention(zeros.data(), nullptr, view, output.data(), 0,
                             nullptr, start, rows, 1, 1,
                             {scratch.data(), scratch.size()}, nullptr);
  auto context = output.CopyToHost();
  Check(RelativeError(std::span(context).subspan(query_width), expected) < 3e-3,
        "narrow record decode F32 reference");
  // One KV head per pack exercises nonzero first_head and a final row-only
  // prefill. The leading output row keeps its guard.
  DeviceBuffer<float> packed((start + 16) * Width / 2);
  DeviceBuffer<float> packed_v(packed.size());
  DeviceBuffer<std::uint16_t> staging(2 * KvarnStagingRows(rows) * heads *
                                      Width);
  output.CopyFrom(std::vector<float>(rows * query_width, -17.F));
  const auto plan = PlanKvarnPrefill(KvarnTail{start, start}, start, rows);
  LaunchKvarnPrefillAttention(zeros.data(), zeros.data(), zeros.data(), nullptr,
                              view, output.data(), 0, start, rows, plan,
                              {packed.data(), packed.size()},
                              {packed_v.data(), packed_v.size()},
                              {staging.data(), staging.size()}, 1, nullptr);
  context = output.CopyToHost();
  Check(std::all_of(context.begin(), context.begin() + query_width,
                    [](float x) { return x == -17.F; }) &&
            RelativeError(std::span(context).subspan(query_width), expected) <
                3e-3,
        "narrow packed record prefill F32 reference");
}

// Flush: rounds of two groups through the ring (groups 1-2 ... 7-8), every
// layer, against the K0 reference's codes and FP16 scales within FP16 storage
// precision.
void TestFlush(int bits) {
  constexpr unsigned kRounds = 4;
  Storage storage(bits, kRounds + 1);
  double worst = 0;
  for (unsigned round = 0; round < kRounds; ++round) {
    const unsigned first_group = 1 + 2 * round;
    const unsigned first = first_group * kGroup;
    // Rotated FP16 rows of both groups in every layer, through the kernel.
    std::vector<Rows> layer_rows;
    for (unsigned layer = 0; layer < kLayers; ++layer) {
      layer_rows.push_back(
          RandomRows(2 * kGroup, 1000 * bits + 10 * round + layer));
      DeviceBuffer<float> k(layer_rows.back().k), v(layer_rows.back().v);
      for (unsigned chunk = 0; chunk < 2; ++chunk)
        gufo::hip::LaunchKvarnWriteRows(
            k.data() + chunk * kGroup * kRowWidth,
            v.data() + chunk * kGroup * kRowWidth, storage.View(), layer,
            nullptr, first + chunk * kGroup, kGroup, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
    }
    gufo::hip::LaunchKvarnFlush(storage.View(), kLayers, first_group, 2,
                                nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto records = storage.records.CopyToHost();
    std::vector<double> errors(kLayers * 2 * kKvHeads * 2);
    ParallelFor(errors.size(), [&](std::size_t index) {
      const bool key = index % 2 == 0;
      const unsigned kv = (index / 2) % kKvHeads;
      const unsigned g = (index / 2 / kKvHeads) % 2;
      const unsigned layer = index / 2 / kKvHeads / 2;
      const auto ref =
          ReferenceTile(layer_rows[layer], g * kGroup, kv, key, bits);
      errors[index] = RecordError(
          records.data() + storage.RecordOffset(layer, first_group + g, kv),
          bits, key, ref);
    });
    worst = std::max(worst, *std::ranges::max_element(errors));
  }
  Check(worst <= 0.003, "flush k4v" + std::to_string(bits) +
                            " F32 max relative L2=" + std::to_string(worst));
}

// Attention over random records and FP16 rows: kernel arithmetic against
// F32 attention over the same stored values, rotated frame.
void TestAttention(int bits, unsigned groups, unsigned tail, unsigned rows,
                   unsigned splits, bool device_position) {
  // Without quantized groups `tail` is the whole length.
  const unsigned length = groups == 0 ? tail : kGroup * (1 + groups) + tail;
  if (length < rows)
    throw std::logic_error("attention case shorter than its rows");
  const unsigned logical_blocks = (1 + groups) / 2 + 1;
  Storage storage(bits, logical_blocks);
  const auto layout = KvarnRecord(bits);
  // Random records: codes anywhere, scales so values stay near unit size.
  {
    std::vector<std::uint8_t> records(storage.records.size());
    std::mt19937 rng(groups * 31 + tail + bits);
    for (std::size_t i = 0; i + 4 <= records.size(); i += 4) {
      const std::uint32_t word = rng();
      std::memcpy(records.data() + i, &word, 4);
    }
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    for (unsigned g = 1; g <= groups; ++g)
      for (unsigned kv = 0; kv < kKvHeads; ++kv) {
        std::uint8_t* rec =
            records.data() + storage.RecordOffset(kLayer, g, kv);
        auto put = [&](std::size_t offset, unsigned n, float lo, float hi) {
          for (unsigned i = 0; i < n; ++i) {
            const auto h = kvarn::FloatToHalf(lo + (hi - lo) * uniform(rng));
            std::memcpy(rec + offset + 2 * i, &h, 2);
          }
        };
        put(layout.k_scale, kDim, 0.05F, 0.3F);
        put(layout.k_zero, kDim, -2.0F, -0.5F);
        put(layout.k_column, kGroup, 0.5F, 1.5F);
        const float qmax = static_cast<float>((1 << bits) - 1);
        put(layout.v_scale, kGroup, 0.5F / qmax, 2.0F / qmax);
        put(layout.v_zero, kGroup, -1.2F, -0.3F);
        put(layout.v_column, kDim, 0.5F, 1.5F);
      }
    storage.records.CopyFrom(records);
  }
  // FP16 sink and tail rows, already in the rotated frame.
  std::vector<std::uint16_t> kh(storage.k_rows.size()),
      vh(storage.v_rows.size());
  {
    const auto k = RandomFloats(kh.size(), 5 + tail, 1.0F);
    const auto v = RandomFloats(vh.size(), 6 + tail, 1.0F);
    kh = ToHalf(k);
    vh = ToHalf(v);
    storage.k_rows.CopyFrom(kh);
    storage.v_rows.CopyFrom(vh);
  }
  const auto records = storage.records.CopyToHost();
  // Dequantized rows per group in [token][kv][256].
  std::vector<std::vector<float>> kq(groups), vq(groups);
  for (unsigned g = 0; g < groups; ++g) {
    kq[g].resize(kGroup * kRowWidth);
    vq[g].resize(kGroup * kRowWidth);
  }
  ParallelFor(static_cast<std::size_t>(groups) * kKvHeads * 2,
              [&](std::size_t index) {
                const bool key = index % 2 == 0;
                const unsigned kv = (index / 2) % kKvHeads;
                const unsigned g = index / 2 / kKvHeads;
                const auto rows_kv = DequantRows(
                    records.data() + storage.RecordOffset(kLayer, g + 1, kv),
                    bits, key);
                auto& dst = key ? kq[g] : vq[g];
                for (unsigned t = 0; t < kGroup; ++t)
                  std::copy_n(rows_kv.data() + t * kDim, kDim,
                              dst.data() + (t * kKvHeads + kv) * kDim);
              });
  std::vector<float> kf(kh.size()), vf(vh.size());
  for (std::size_t i = 0; i < kh.size(); ++i) {
    kf[i] = kvarn::HalfToFloat(kh[i]);
    vf[i] = kvarn::HalfToFloat(vh[i]);
  }
  const unsigned flushed_end = kGroup * (1 + groups);
  const auto row_of = [&](const std::vector<float>& fp16,
                          const std::vector<std::vector<float>>& quantized,
                          unsigned t, unsigned kv) -> const float* {
    if (t >= kGroup && t < flushed_end) {
      const unsigned g = t / kGroup - 1;
      return quantized[g].data() + ((t % kGroup) * kKvHeads + kv) * kDim;
    }
    return fp16.data() + kLayer * kFp16LayerElements +
           static_cast<std::size_t>(KvarnFp16Row(t)) * kRowWidth + kv * kDim;
  };
  const auto q =
      RandomFloats(std::size_t{rows} * kHeads * kDim, 9 + rows, 1.0F);
  const auto gate = RandomFloats(q.size(), 10 + rows, 1.0F);
  const auto ref = Attention(
      q, gate, rows, length, true,
      [&](unsigned t, unsigned kv) { return row_of(kf, kq, t, kv); },
      [&](unsigned t, unsigned kv) { return row_of(vf, vq, t, kv); });
  // The same with the query rounded to FP16 as the kernel holds it: how
  // much of the kernel's error that rounding explains.
  const auto ref_q16 = Attention(
      q, gate, rows, length, true,
      [&](unsigned t, unsigned kv) { return row_of(kf, kq, t, kv); },
      [&](unsigned t, unsigned kv) { return row_of(vf, vq, t, kv); }, true);

  const unsigned used_splits =
      splits != 0 ? splits : gufo::hip::SelectKvarnDecodeSplits(groups, bits);
  DeviceBuffer<float> dq(q), dgate(gate), out(q.size());
  DeviceBuffer<float> scratch(
      gufo::hip::KvarnScratchElements(rows, used_splits, kKvHeads));
  // Stale scratch must not leak into the result.
  HIP_CHECK(hipMemset(scratch.data(), 0xff, scratch.size() * sizeof(float)));
  DeviceBuffer<std::uint32_t> pos(std::vector<std::uint32_t>{length - rows});
  gufo::hip::LaunchKvarnDecodeAttention(
      dq.data(), dgate.data(), storage.View(), out.data(), kLayer,
      device_position ? pos.data() : nullptr, length - rows, rows, groups,
      splits, {scratch.data(), scratch.size()}, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto got = out.CopyToHost();
  const double error = RelativeError(got, ref);
  char line[256];
  std::snprintf(line, sizeof(line),
                "attention k4v%d groups=%u tail=%u length=%u rows=%u "
                "splits=%u%s rel=%.3e rel_vs_q16_ref=%.3e",
                bits, groups, tail, length, rows, used_splits,
                device_position ? " device" : "", error,
                RelativeError(got, ref_q16));
  Check(error < 2e-3, line);
}

// One pass as the arena drives it: plan, quantize the groups before it,
// write every layer's rows, quantize a group that ends inside it.
gufo::hip::KvarnPassPlan Pass(Storage& storage, gufo::hip::KvarnTail& tail,
                              const DeviceBuffer<float>& k,
                              const DeviceBuffer<float>& v, unsigned start,
                              unsigned n) {
  const auto plan = gufo::hip::PlanKvarnPass(tail, start, n);
  if (!plan.error.empty())
    throw std::logic_error(std::string(plan.error));
  gufo::hip::LaunchKvarnFlush(storage.View(), kLayers, plan.first_group,
                              plan.groups, nullptr);
  tail.flushed_end = plan.flushed_end;
  tail.written_end = std::max(tail.written_end, start + n);
  for (unsigned layer = 0; layer < kLayers; ++layer)
    gufo::hip::LaunchKvarnWriteRows(k.data() + std::size_t{start} * kRowWidth,
                                    v.data() + std::size_t{start} * kRowWidth,
                                    storage.View(), layer, nullptr, start, n,
                                    nullptr);
  if (plan.boundary != 0)
    gufo::hip::LaunchKvarnFlush(storage.View(), kLayers,
                                plan.boundary / kGroup - 1, 1, nullptr);
  return plan;
}

// Positions [from, to) in passes of up to 100 rows.
void Feed(Storage& storage, gufo::hip::KvarnTail& tail,
          const DeviceBuffer<float>& k, const DeviceBuffer<float>& v,
          unsigned from, unsigned to) {
  for (unsigned start = from; start < to;) {
    const unsigned n = std::min(100U, to - start);
    (void)Pass(storage, tail, k, v, start, n);
    start += n;
  }
}

// The model's original-frame F32 operator, over the K0 quantizer's
// reconstruction.
std::vector<float> ReferenceRows(const Rows& all, int bits, unsigned groups,
                                 unsigned length, std::span<const float> q,
                                 std::span<const float> gate,
                                 bool q16 = false) {
  const unsigned rows = q.size() / (kHeads * kDim);
  const auto config =
      *kvarn::ParseConfig(bits == 2 ? "kvarn_k4v2_g128" : "kvarn_k4v4_g128");
  auto kh = ToHalf(all.k), vh = ToHalf(all.v);
  kvarn::FakeQuantize(kh, kKvHeads, kDim, true, config, 1, groups + 1);
  kvarn::FakeQuantize(vh, kKvHeads, kDim, false, config, 1, groups + 1);
  std::vector<float> kf(kh.size()), vf(vh.size());
  for (std::size_t i = 0; i < kh.size(); ++i) {
    kf[i] = kvarn::HalfToFloat(kh[i]);
    vf[i] = kvarn::HalfToFloat(vh[i]);
  }
  return Attention(
      q, gate, rows, length, false,
      [&](unsigned t, unsigned kv) {
        return kf.data() + (std::size_t{t} * kKvHeads + kv) * kDim;
      },
      [&](unsigned t, unsigned kv) {
        return vf.data() + (std::size_t{t} * kKvHeads + kv) * kDim;
      },
      q16);
}

// Write -> flush -> attend as the arena drives it, against attention over
// the K0 fake-quantized FP16 rows in the original frame.
void TestEndToEnd(int bits, unsigned length, unsigned rows) {
  const unsigned logical_blocks = length / 256 + 1;
  Storage storage(bits, logical_blocks);
  const auto all = RandomRows(length, 77 + length + bits);
  gufo::hip::KvarnTail tail;
  DeviceBuffer<float> k(all.k), v(all.v);
  Feed(storage, tail, k, v, 0, length - rows);
  const auto plan = Pass(storage, tail, k, v, length - rows, rows);
  if (plan.boundary != 0)
    throw std::logic_error("end-to-end case crosses a group end");
  const std::uint32_t groups = plan.read_groups;
  const auto q = RandomFloats(std::size_t{rows} * kHeads * kDim, 3, 1.0F);
  const auto gate = RandomFloats(q.size(), 4, 1.0F);
  const auto ref = ReferenceRows(all, bits, groups, length, q, gate);
  const auto ref_q16 = ReferenceRows(all, bits, groups, length, q, gate, true);
  DeviceBuffer<float> dq(q), dgate(gate), out(q.size());
  DeviceBuffer<float> scratch(gufo::hip::KvarnScratchElements(
      rows, gufo::hip::SelectKvarnDecodeSplits(groups, bits), kKvHeads));
  gufo::hip::LaunchKvarnDecodeAttention(
      dq.data(), dgate.data(), storage.View(), out.data(), kLayer, nullptr,
      length - rows, rows, groups, 0, {scratch.data(), scratch.size()},
      nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto got = out.CopyToHost();
  const double error = RelativeError(got, ref);
  char line[256];
  std::snprintf(line, sizeof(line),
                "end-to-end k4v%d length=%u groups=%u rows=%u "
                "vs_k0_fake_quant_rel=%.3e vs_q16_k0_fake_quant_rel=%.3e",
                bits, length, groups, rows, error, RelativeError(got, ref_q16));
  Check(error < 3e-3, line);
}

// Verification rows and one-step decode against the same F32 reference: one
// pass of `rows` rows after `start` history rows (LaunchKvarnPassAttention,
// which quantizes a group ending inside the pass and attends in launches of at
// most eight rows), against one pass per row.
void TestVerifyMatchesDecode(int bits, unsigned start, unsigned rows) {
  const unsigned length = start + rows;
  const auto all = RandomRows(length, 91 + length + bits);
  DeviceBuffer<float> k(all.k), v(all.v);
  const std::size_t width = std::size_t{kHeads} * kDim;
  const auto q = RandomFloats(rows * width, 13 + start, 1.0F);
  const auto gate = RandomFloats(q.size(), 14 + start, 1.0F);
  DeviceBuffer<float> dq(q), dgate(gate);
  DeviceBuffer<float> scratch(gufo::hip::KvarnScratchElements(
      rows, gufo::hip::kKvarnMaxSplits, kKvHeads));
  const std::span<float> scratch_span{scratch.data(), scratch.size()};

  Storage verify_storage(bits, length / 256 + 1);
  gufo::hip::KvarnTail verify_tail;
  Feed(verify_storage, verify_tail, k, v, 0, start);
  const auto plan = gufo::hip::PlanKvarnPass(verify_tail, start, rows);
  if (!plan.error.empty())
    throw std::logic_error(std::string(plan.error));
  gufo::hip::LaunchKvarnFlush(verify_storage.View(), kLayers, plan.first_group,
                              plan.groups, nullptr);
  DeviceBuffer<float> verify_out(q.size());
  for (unsigned layer = 0; layer < kLayers; ++layer)
    gufo::hip::LaunchKvarnPassAttention(
        dq.data(), k.data() + std::size_t{start} * kRowWidth,
        v.data() + std::size_t{start} * kRowWidth, dgate.data(),
        verify_storage.View(), verify_out.data(), layer, start, rows, plan,
        scratch_span, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto verified = verify_out.CopyToHost();

  Storage decode_storage(bits, length / 256 + 1);
  gufo::hip::KvarnTail decode_tail;
  Feed(decode_storage, decode_tail, k, v, 0, start);
  DeviceBuffer<float> decode_out(q.size());
  for (unsigned r = 0; r < rows; ++r) {
    const auto step = Pass(decode_storage, decode_tail, k, v, start + r, 1);
    gufo::hip::LaunchKvarnDecodeAttention(
        dq.data() + r * width, dgate.data() + r * width, decode_storage.View(),
        decode_out.data() + r * width, kLayer, nullptr, start + r, 1,
        step.read_groups, 0, scratch_span, nullptr);
  }
  HIP_CHECK(hipDeviceSynchronize());
  const auto decoded = decode_out.CopyToHost();
  // A group ending inside this pass is visible in quantized form only to
  // subsequent queries. Compare both schedules on each side of that boundary.
  const unsigned first =
      plan.boundary ? std::min(plan.boundary - start, rows) : rows;
  for (unsigned offset = 0; offset < rows;) {
    const unsigned end = offset < first ? first : rows;
    const unsigned count = end - offset;
    const auto begin = std::size_t{offset} * width,
               size = std::size_t{count} * width;
    const auto ref =
        ReferenceRows(all, bits, plan.read_groups + (offset >= first),
                      start + end, std::span(q).subspan(begin, size),
                      std::span(gate).subspan(begin, size));
    const double pass_error =
        RelativeError(std::span(verified).subspan(begin, size), ref);
    const double decode_error =
        RelativeError(std::span(decoded).subspan(begin, size), ref);
    char line[256];
    std::snprintf(
        line, sizeof(line),
        "KVarN k4v%d start=%u rows=%u verify_rel=%.3e decode_rel=%.3e", bits,
        start + offset, count, pass_error, decode_error);
    Check(pass_error < 3e-3 && decode_error < 3e-3, line);
    offset = end;
  }
}

// Prompt chunk: attention over the history (dequantized, rotated back) and
// the chunk's own rows against F32 attention, and the stored chunk
// (records of the groups it completes, the ring's FP16 rows) bit for bit
// against the same rows written by decode passes.
void TestPrefill(int bits, unsigned start, unsigned rows) {
  const unsigned length = start + rows;
  const auto all = RandomRows(length, 51 + length + bits);
  DeviceBuffer<float> k(all.k), v(all.v);
  const std::size_t width = std::size_t{kHeads} * kDim;
  const auto q = RandomFloats(std::size_t{rows} * width, 17 + start, 1.0F);
  const auto gate = RandomFloats(q.size(), 18 + start, 1.0F);
  DeviceBuffer<float> dq(q), dgate(gate), out(q.size());

  Storage prefill(bits, length / 256 + 1);
  gufo::hip::KvarnTail tail;
  Feed(prefill, tail, k, v, 0, start);
  const auto plan = gufo::hip::PlanKvarnPrefill(tail, start, rows);
  if (!plan.error.empty())
    throw std::logic_error(std::string(plan.error));
  gufo::hip::LaunchKvarnFlush(prefill.View(), kLayers, plan.first_group,
                              plan.groups, nullptr);
  const std::size_t padded = (length + 15U) & ~std::size_t{15};
  DeviceBuffer<float> packed_k(std::size_t{kKvHeads} * length * kDim / 2 + 64);
  DeviceBuffer<float> packed_v(std::size_t{kKvHeads} * padded * kDim / 2 + 64);
  DeviceBuffer<std::uint16_t> staging(2 * gufo::hip::KvarnStagingRows(rows) *
                                      kRowWidth);
  // The history as the chunk reads it, captured before the chunk stores.
  HIP_CHECK(hipDeviceSynchronize());
  const auto records = prefill.records.CopyToHost();
  const auto ring_k = prefill.k_rows.CopyToHost();
  const auto ring_v = prefill.v_rows.CopyToHost();
  for (unsigned layer = 0; layer < kLayers; ++layer)
    gufo::hip::LaunchKvarnPrefillAttention(
        dq.data(), k.data() + std::size_t{start} * kRowWidth,
        v.data() + std::size_t{start} * kRowWidth, dgate.data(), prefill.View(),
        out.data(), layer, start, rows, plan,
        {packed_k.data(), packed_k.size()}, {packed_v.data(), packed_v.size()},
        {staging.data(), staging.size()}, 0, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  tail.flushed_end = plan.flushed_end;
  tail.written_end = length;

  // Reference rows in the original frame.
  std::vector<float> kref(std::size_t{length} * kRowWidth), vref(kref.size());
  const unsigned quantized_end = kGroup * (1 + plan.read_groups);
  ParallelFor(std::size_t{length} * kKvHeads, [&](std::size_t index) {
    const unsigned t = index / kKvHeads, kv = index % kKvHeads;
    for (const bool key : {true, false}) {
      float x[kDim];
      if (t >= start) {
        const auto& src = key ? all.k : all.v;
        for (unsigned d = 0; d < kDim; ++d)
          x[d] = kvarn::RoundHalf(src[index * kDim + d]);
      } else {
        if (t >= kGroup && t < quantized_end) {
          const auto rows_kv = DequantRows(
              records.data() + prefill.RecordOffset(kLayer, t / kGroup, kv),
              bits, key);
          for (unsigned d = 0; d < kDim; ++d)
            x[d] = rows_kv[(t % kGroup) * kDim + d];
        } else {
          const auto& ring = key ? ring_k : ring_v;
          for (unsigned d = 0; d < kDim; ++d)
            x[d] = kvarn::HalfToFloat(
                ring[kLayer * kFp16LayerElements +
                     std::size_t{KvarnFp16Row(t)} * kRowWidth + kv * kDim + d]);
        }
        Hadamard(x);
      }
      auto& dst = key ? kref : vref;
      for (unsigned d = 0; d < kDim; ++d)
        dst[index * kDim + d] = static_cast<float>(x[d]);
    }
  });
  const auto ref = Attention(
      q, gate, rows, length, false,
      [&](unsigned t, unsigned kv) {
        return kref.data() + (std::size_t{t} * kKvHeads + kv) * kDim;
      },
      [&](unsigned t, unsigned kv) {
        return vref.data() + (std::size_t{t} * kKvHeads + kv) * kDim;
      });
  const double error = RelativeError(out.CopyToHost(), ref);

  // The same rows through decode passes, then the groups they complete.
  Storage decode(bits, length / 256 + 1);
  gufo::hip::KvarnTail decode_tail;
  Feed(decode, decode_tail, k, v, 0, length);
  const unsigned complete = length / kGroup * kGroup;
  if (complete > decode_tail.flushed_end)
    gufo::hip::LaunchKvarnFlush(
        decode.View(), kLayers, decode_tail.flushed_end / kGroup,
        (complete - decode_tail.flushed_end) / kGroup, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const double store_error =
      CheckStoredRows(prefill, decode, all, length, tail.flushed_end);
  char line[256];
  std::snprintf(
      line, sizeof(line),
      "prefill k4v%d start=%u rows=%u attention rel=%.3e F32 record rel=%.3e",
      bits, start, rows, error, store_error);
  Check(error < 2e-3 && store_error <= 0.003, line);
}

// How a write stores rows: decode-style row writes and a boundary flush
// (Pass), a multi-row pass (verification, LaunchKvarnPassAttention), or a
// prompt chunk (LaunchKvarnPrefillAttention). The tail follows the arena's
// PrepareKvarnPass / PrepareKvarnPrefill.
enum class StoreKind { kRows, kPass, kPrefill };

void Store(Storage& storage, gufo::hip::KvarnTail& tail,
           const DeviceBuffer<float>& k, const DeviceBuffer<float>& v,
           unsigned start, unsigned n, StoreKind kind) {
  if (kind == StoreKind::kRows) {
    (void)Pass(storage, tail, k, v, start, n);
    HIP_CHECK(hipDeviceSynchronize());
    return;
  }
  const std::size_t width = std::size_t{kHeads} * kDim;
  const auto q = RandomFloats(std::size_t{n} * width, 23 + start, 1.0F);
  const auto gate = RandomFloats(q.size(), 24 + start, 1.0F);
  DeviceBuffer<float> dq(q), dgate(gate), out(q.size());
  const float* kp = k.data() + std::size_t{start} * kRowWidth;
  const float* vp = v.data() + std::size_t{start} * kRowWidth;
  if (kind == StoreKind::kPass) {
    const auto plan = gufo::hip::PlanKvarnPass(tail, start, n);
    if (!plan.error.empty())
      throw std::logic_error(std::string(plan.error));
    gufo::hip::LaunchKvarnFlush(storage.View(), kLayers, plan.first_group,
                                plan.groups, nullptr);
    tail.flushed_end = plan.flushed_end;
    tail.written_end = std::max(tail.written_end, start + n);
    DeviceBuffer<float> scratch(gufo::hip::KvarnScratchElements(
        n, gufo::hip::kKvarnMaxSplits, kKvHeads));
    for (unsigned layer = 0; layer < kLayers; ++layer)
      gufo::hip::LaunchKvarnPassAttention(
          dq.data(), kp, vp, dgate.data(), storage.View(), out.data(), layer,
          start, n, plan, {scratch.data(), scratch.size()}, nullptr);
  } else {
    const auto plan = gufo::hip::PlanKvarnPrefill(tail, start, n);
    if (!plan.error.empty())
      throw std::logic_error(std::string(plan.error));
    gufo::hip::LaunchKvarnFlush(storage.View(), kLayers, plan.first_group,
                                plan.groups, nullptr);
    tail.flushed_end = plan.flushed_end;
    tail.written_end = std::max(tail.written_end, start + n);
    if (plan.flushed_end > plan.target)
      tail.written_end =
          gufo::hip::KvarnRingReach(plan.flushed_end, tail.written_end);
    const unsigned length = start + n;
    const std::size_t padded = (length + 15U) & ~std::size_t{15};
    DeviceBuffer<float> packed_k(std::size_t{kKvHeads} * length * kDim / 2 +
                                 64);
    DeviceBuffer<float> packed_v(std::size_t{kKvHeads} * padded * kDim / 2 +
                                 64);
    DeviceBuffer<std::uint16_t> staging(2 * gufo::hip::KvarnStagingRows(n) *
                                        kRowWidth);
    for (unsigned layer = 0; layer < kLayers; ++layer)
      gufo::hip::LaunchKvarnPrefillAttention(
          dq.data(), kp, vp, dgate.data(), storage.View(), out.data(), layer,
          start, n, plan, {packed_k.data(), packed_k.size()},
          {packed_v.data(), packed_v.size()}, {staging.data(), staging.size()},
          0, nullptr);
  }
  HIP_CHECK(hipDeviceSynchronize());
}

// Requantization after a rollback equals a cold fill byte for byte. After
// history [0, draft_start) (decode passes), a verification pass writes
// `draft_rows` draft rows that cross a group end, so its boundary flush
// quantizes that group from them. Verification accepts only up to `commit`
// (inside that group); nothing is rolled back eagerly. The next write starts
// at `commit` with the accepted continuation (the same rows when `same`,
// else rows that differ from the rejected drafts), reopens the group and
// requantizes it, and decode passes run on to `length`. Every record and
// FP16 ring row must then equal a cold decode fill of the accepted rows.
void TestRewindRequantize(int bits, unsigned draft_start, unsigned draft_rows,
                          unsigned commit, unsigned rewrite_rows,
                          StoreKind rewrite, bool same, unsigned length) {
  const auto truth = RandomRows(length, 301 + draft_start + commit + bits);
  auto drafts = truth;
  if (!same) {
    const auto other = RandomRows(length, 907 + draft_start + bits);
    for (std::size_t i = std::size_t{commit} * kRowWidth;
         i < std::size_t{draft_start + draft_rows} * kRowWidth; ++i) {
      drafts.k[i] = other.k[i];
      drafts.v[i] = other.v[i];
    }
  }
  DeviceBuffer<float> k(truth.k), v(truth.v), dk(drafts.k), dv(drafts.v);
  const unsigned blocks = length / 256 + 1;

  Storage cold(bits, blocks);
  gufo::hip::KvarnTail cold_tail;
  Feed(cold, cold_tail, k, v, 0, length);
  const unsigned complete = length / kGroup * kGroup;
  const auto finish = [&](Storage& storage, gufo::hip::KvarnTail& tail) {
    if (complete > tail.flushed_end)
      gufo::hip::LaunchKvarnFlush(
          storage.View(), kLayers, tail.flushed_end / kGroup,
          (complete - tail.flushed_end) / kGroup, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
  };
  finish(cold, cold_tail);

  Storage rewound(bits, blocks);
  gufo::hip::KvarnTail tail;
  Feed(rewound, tail, k, v, 0, draft_start);
  const auto draft_plan =
      gufo::hip::PlanKvarnPass(tail, draft_start, draft_rows);
  Store(rewound, tail, dk, dv, draft_start, draft_rows, StoreKind::kPass);
  const unsigned crossed = draft_plan.boundary;
  // The drafts' boundary flush really wrote the group the rewind reopens.
  const std::size_t record_bytes = KvarnRecord(bits).bytes;
  const auto group_differs = [&](unsigned group) {
    const auto a = rewound.records.CopyToHost();
    const auto b = cold.records.CopyToHost();
    std::size_t differ = 0;
    for (unsigned layer = 0; layer < kLayers; ++layer)
      for (unsigned kv = 0; kv < kKvHeads; ++kv)
        differ += std::memcmp(a.data() + rewound.RecordOffset(layer, group, kv),
                              b.data() + cold.RecordOffset(layer, group, kv),
                              record_bytes) != 0;
    return differ;
  };
  const unsigned reopened = commit / kGroup;
  const std::size_t stale = crossed != 0 && crossed / kGroup - 1 == reopened
                                ? group_differs(reopened)
                                : 0;
  Store(rewound, tail, k, v, commit, rewrite_rows, rewrite);
  Feed(rewound, tail, k, v, commit + rewrite_rows, length);
  finish(rewound, tail);

  const double store_error =
      CheckStoredRows(rewound, cold, truth, length, complete);
  static constexpr const char* kKinds[] = {"rows", "pass", "prefill"};
  char line[320];
  std::snprintf(line, sizeof(line),
                "rewind requantize k4v%d drafts=%u+%u boundary=%u commit=%u "
                "rewrite=%s %u%s length=%u stale_records=%zu "
                "F32 record rel=%.3e",
                bits, draft_start, draft_rows, crossed, commit,
                kKinds[static_cast<int>(rewrite)], rewrite_rows,
                same ? " same" : "", length, stale, store_error);
  // A rewrite of different rows must have had a stale group to replace.
  const bool meaningful = same || crossed == 0 || stale != 0;
  Check(meaningful && store_error <= 0.003, line);
}

// Rollback then requantization of the group a rejected draft closed.
void TestRewindCases(int bits) {
  using enum StoreKind;
  TestRewindRequantize(bits, 636, 8, 637, 8, kPass, false, 900);
  TestRewindRequantize(bits, 636, 8, 636, 8, kPass, false, 900);
  TestRewindRequantize(bits, 636, 8, 638, 8, kRows, true, 900);
  TestRewindRequantize(bits, 636, 8, 637, 1, kRows, false, 900);
  // A pass ending at a group end leaves the group in the ring (lagging
  // flushed_end); the rejection lands inside it.
  TestRewindRequantize(bits, 500, 12, 505, 8, kPass, false, 700);
  // A long draft pass, then a prompt chunk from inside the group.
  TestRewindRequantize(bits, 600, 100, 610, 300, kPrefill, false, 1000);
  TestRewindRequantize(bits, 16300, 128, 16380, 16, kPass, false, 16500);
}

// `time`: microseconds per attention launch at the production split policy,
// for comparison with the K1b prototype sweep (KVARN.md). Inputs cycle
// through copies of at least 256 MiB, past the 32 MiB MALL, and the timed
// loop alternates formats. Values are random; only the time is reported.
// `time`: microseconds per group flush (one layer of 1, 2, 3, 7 or 15
// groups -- a d0 prompt chunk of 512, 1024 or 2048 rows quantizes 3, 7 or
// 15 per layer -- and all sixteen layers of one group).
void TimeFlush() {
  constexpr unsigned kAll = 16;
  for (const int bits : {2, 4}) {
    const auto random = RandomFloats(kAll * kFp16LayerElements, 7, 1.0F);
    const auto half = ToHalf(random);
    DeviceBuffer<std::uint16_t> rows_k(half), rows_v(half);
    const std::size_t record_row = kKvHeads * KvarnRecord(bits).bytes;
    const unsigned blocks = 2;
    DeviceBuffer<std::uint8_t> records(std::size_t{kAll} * blocks * 2 *
                                       record_row);
    DeviceBuffer<std::uint32_t> table(std::vector<std::uint32_t>{0, 1});
    const KvarnKvView view{
        .value_bits = bits,
        .kv_heads = kKvHeads,
        .records = records.data(),
        .records_layer_pitch = std::size_t{blocks} * 2 * record_row,
        .blocks = table.data(),
        .k_rows = rows_k.data(),
        .v_rows = rows_v.data()};
    for (const auto [layers, groups] :
         {std::pair{1U, 1U}, std::pair{1U, 2U}, std::pair{1U, 3U},
          std::pair{1U, 7U}, std::pair{1U, 15U}, std::pair{kAll, 1U}}) {
      gufo::hip::LaunchKvarnFlush(view, layers, 1, groups, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      hipEvent_t begin, end;
      HIP_CHECK(hipEventCreate(&begin));
      HIP_CHECK(hipEventCreate(&end));
      constexpr unsigned kIterations = 10;
      HIP_CHECK(hipEventRecord(begin, nullptr));
      for (unsigned i = 0; i < kIterations; ++i)
        gufo::hip::LaunchKvarnFlush(view, layers, 1, groups, nullptr);
      HIP_CHECK(hipEventRecord(end, nullptr));
      HIP_CHECK(hipEventSynchronize(end));
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, begin, end));
      HIP_CHECK(hipEventDestroy(begin));
      HIP_CHECK(hipEventDestroy(end));
      std::printf("flush k4v%d layers=%u groups=%u us=%.1f\n", bits, layers,
                  groups, 1000.0 * ms / kIterations);
    }
  }
}

// `sweep`: the shallow depths at every split count from 4 to 24 instead
// of the policy's; `sweep2`: the policy's thresholds and the deep depths at
// counts up to kKvarnMaxSplits (the K4-P2 choice of SelectKvarnDecodeSplits).
void TimeAttention(int sweep) {
  struct Shape {
    unsigned depth, rows;
  };
  constexpr Shape kSweepShapes[] = {
      {2048, 1},  {2048, 8},  {4096, 1},  {4096, 8},  {6144, 1},  {6144, 8},
      {8192, 1},  {8192, 8},  {12288, 1}, {12288, 8}, {16384, 1}, {16384, 8},
      {24576, 1}, {24576, 8}, {32768, 1}, {32768, 8}};
  constexpr Shape kSweep2Shapes[] = {
      {7168, 1},  {7168, 8},   {10240, 1},  {10240, 8},  {65536, 1},
      {65536, 8}, {131072, 1}, {131072, 8}, {262144, 1}, {262144, 8}};
  constexpr Shape kShapes[] = {
      {2048, 1},   {2048, 8},   {4096, 1},  {4096, 8},  {8192, 1},
      {8192, 8},   {16384, 1},  {16384, 8}, {24576, 1}, {24576, 8},
      {32768, 1},  {32768, 8},  {65536, 1}, {65536, 8}, {131072, 1},
      {131072, 8}, {262144, 1}, {262144, 8}};
  for (const auto shape : sweep == 1   ? std::span<const Shape>(kSweepShapes)
                          : sweep == 2 ? std::span<const Shape>(kSweep2Shapes)
                                       : std::span<const Shape>(kShapes)) {
    for (const int bits : {2, 4}) {
      const unsigned groups = shape.depth / kGroup - 2;
      std::vector<unsigned> split_counts{
          gufo::hip::SelectKvarnDecodeSplits(groups, bits)};
      if (sweep == 1)
        split_counts = {4, 6, 8, 10, 12, 14, 16, 18, 20, 24};
      else if (sweep == 2)
        split_counts = {8, 10, 16, 18, 20, 22, 30, 36, 38};
      for (const unsigned splits : split_counts) {
        if (splits > groups || splits > gufo::hip::kKvarnMaxSplits)
          continue;
        const unsigned blocks = shape.depth / 256 + 1;
        const std::size_t record_row = kKvHeads * KvarnRecord(bits).bytes;
        const std::size_t layer_pitch = std::size_t{blocks} * 2 * record_row;
        const std::size_t bytes = groups * record_row;
        const unsigned copies = static_cast<unsigned>(
            std::max<std::size_t>(1, (256ULL << 20) / bytes + 1));
        DeviceBuffer<std::uint8_t> records(copies * layer_pitch);
        HIP_CHECK(hipMemset(records.data(), 0x11, records.size()));
        std::vector<std::uint32_t> table(blocks);
        for (unsigned b = 0; b < blocks; ++b)
          table[b] = b;
        DeviceBuffer<std::uint32_t> dtable(table);
        DeviceBuffer<std::uint16_t> rows_k(copies * kFp16LayerElements),
            rows_v(copies * kFp16LayerElements);
        HIP_CHECK(hipMemset(rows_k.data(), 0, rows_k.size() * 2));
        HIP_CHECK(hipMemset(rows_v.data(), 0, rows_v.size() * 2));
        DeviceBuffer<unsigned> counters(std::vector<unsigned>(kKvHeads, 0));
        const KvarnKvView view{.value_bits = bits,
                               .kv_heads = kKvHeads,
                               .records = records.data(),
                               .records_layer_pitch = layer_pitch,
                               .blocks = dtable.data(),
                               .k_rows = rows_k.data(),
                               .v_rows = rows_v.data(),
                               .counters = counters.data()};
        const auto q =
            RandomFloats(std::size_t{shape.rows} * kHeads * kDim, 1, 1.0F);
        DeviceBuffer<float> dq(q), out(q.size());
        DeviceBuffer<float> scratch(
            gufo::hip::KvarnScratchElements(shape.rows, splits, kKvHeads));
        const unsigned start = shape.depth - shape.rows;
        const auto launch = [&](unsigned copy) {
          gufo::hip::LaunchKvarnDecodeAttention(
              dq.data(), nullptr, view, out.data(), copy, nullptr, start,
              shape.rows, groups, splits, {scratch.data(), scratch.size()},
              nullptr);
        };
        for (unsigned i = 0; i < copies; ++i)
          launch(i);
        HIP_CHECK(hipDeviceSynchronize());
        const unsigned iterations = std::max(copies, 20U);
        hipEvent_t begin, end;
        HIP_CHECK(hipEventCreate(&begin));
        HIP_CHECK(hipEventCreate(&end));
        HIP_CHECK(hipEventRecord(begin, nullptr));
        for (unsigned i = 0; i < iterations; ++i)
          launch(i % copies);
        HIP_CHECK(hipEventRecord(end, nullptr));
        HIP_CHECK(hipEventSynchronize(end));
        float ms = 0;
        HIP_CHECK(hipEventElapsedTime(&ms, begin, end));
        HIP_CHECK(hipEventDestroy(begin));
        HIP_CHECK(hipEventDestroy(end));
        std::printf(
            "time depth=%u rows=%u fmt=k4v%d splits=%u us=%.1f MiB=%.2f "
            "copies=%u\n",
            shape.depth, shape.rows, bits, splits, 1000.0 * ms / iterations,
            static_cast<double>(bytes) / (1 << 20), copies);
      }
    }
  }
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status = gufo::test::GateHipDevice(
      gufo::test::HipDeviceRequirement::kOptional, "Qwen KVarN ops test");
  if (device_status != 0)
    return device_status;
  if (argc > 1 && (std::string_view(argv[1]) == "sweep" ||
                   std::string_view(argv[1]) == "sweep2")) {
    TimeAttention(std::string_view(argv[1]) == "sweep" ? 1 : 2);
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "time") {
    TimeFlush();
    TimeAttention(0);
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "rewind") {
    try {
      for (const int bits : {2, 4})
        TestRewindCases(bits);
    } catch (const std::exception& error) {
      std::cerr << "Qwen KVarN ops test: " << error.what() << '\n';
      return 1;
    }
    return failures == 0 ? 0 : 1;
  }
  if (argc > 1 && std::string_view(argv[1]) == "verify") {
    for (const int bits : {2, 4})
      for (const auto [start, rows] :
           {std::pair{100U, 8U}, std::pair{700U, 8U}, std::pair{636U, 8U},
            std::pair{254U, 3U}, std::pair{0U, 33U}, std::pair{100U, 64U},
            std::pair{479U, 33U}, std::pair{600U, 100U}, std::pair{1000U, 128U},
            std::pair{16300U, 128U}})
        TestVerifyMatchesDecode(bits, start, rows);
    return failures == 0 ? 0 : 1;
  }
  try {
    TestWrite();
    TestNarrowRecord<32, 2>();
    TestNarrowRecord<64, 4>();
    TestNarrowRecord<128, 2>();
    for (const int bits : {2, 4}) {
      TestFlush(bits);
      if (argc > 1 && std::string_view(argv[1]) == "quantize")
        continue;
      struct Case {
        unsigned groups, tail, rows, splits;
        bool device_position;
      };
      for (const Case c : {
               Case{0, 50, 1, 0, true},    // inside the sink
               Case{0, 178, 8, 0, false},  // sink and tail
               Case{0, 128, 3, 0, false},  // the sink exactly
               Case{1, 44, 1, 0, false},   // one group
               Case{1, 44, 5, 1, false},
               Case{30, 100, 1, 0, false},  // 4K
               Case{30, 100, 2, 7, false},
               Case{30, 100, 8, 30, false},
               Case{254, 133, 1, 0, false},  // 32K, a two-chunk tail
               Case{254, 133, 8, 0, false},
               Case{254, 133, 4, 38, false},
               Case{254, 7, 7, 0, true},      // queries start at the tail
               Case{1023, 120, 1, 0, false},  // 128K, the large split
               Case{1023, 120, 8, 0, false},
               Case{2047, 6, 6, 0, false},  // 256K
           })
        TestAttention(bits, c.groups, c.tail, c.rows, c.splits,
                      c.device_position);
      TestEndToEnd(bits, 1000, 1);
      TestEndToEnd(bits, 1000, 8);
      TestPrefill(bits, 0, 300);     // from the sink
      TestPrefill(bits, 300, 400);   // after a quantized group
      TestPrefill(bits, 1000, 600);  // a partial group before the chunk
      TestPrefill(bits, 4096, 1500);
      TestVerifyMatchesDecode(bits, 100, 8);    // the sink
      TestVerifyMatchesDecode(bits, 700, 8);    // inside a group
      TestVerifyMatchesDecode(bits, 636, 8);    // across the end of group 4
      TestVerifyMatchesDecode(bits, 254, 3);    // across the end of group 1
      TestVerifyMatchesDecode(bits, 6268, 8);   // 8 then 10 splits
      TestVerifyMatchesDecode(bits, 16380, 8);  // 20 splits
      // Short prompt chunks run as passes in launches of eight rows.
      TestVerifyMatchesDecode(bits, 0, 33);       // from position 0
      TestVerifyMatchesDecode(bits, 100, 64);     // from the sink past it
      TestVerifyMatchesDecode(bits, 479, 33);     // ending at a group end
      TestVerifyMatchesDecode(bits, 600, 100);    // across the end of group 4
      TestVerifyMatchesDecode(bits, 1000, 128);   // the longest pass
      TestVerifyMatchesDecode(bits, 16300, 128);  // 20 splits, a group end
      TestRewindCases(bits);
    }
  } catch (const std::exception& error) {
    std::cerr << "Qwen KVarN ops test: " << error.what() << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cerr << "Qwen KVarN ops test: " << failures << " checks failed\n";
    return 1;
  }
  std::cout << "Qwen KVarN ops tests passed.\n";
#else
  (void)argc;
  (void)argv;
#endif
  return 0;
}
