// The Inkling KVarN kernels (hip/kvarn.hpp) on random data, against the host
// encoder (tests/kvarn_host.hpp, the CPU oracle's quantizer) and a
// F32 attention reference (GPU, no model file).
//
//   inkling2_kvarn_ops_test [--type kvarn-k4v2|kvarn-k4v4|kvarn-k6v6]
//
// For each KVarN type (or the one given):
// 1. KvarnFlushRows (decode rows ending groups 1 and 2) and
//    KvarnQuantizeGroups (a prompt chunk's groups) write the host encoder's
//    reconstructed K/V values; rows that end no group write nothing.
// 2. KvarnPack copies the sink and the tail bit for bit and unpacks the
//    records as the host decoder does, within one FP16 step or 2^-20 (the
//    device's FMA contraction); KvarnStoreChunk keeps the sink and the last 256
//    positions.
// 3. KvarnAttnDecode + AttnReduce at positions in the sink, the first group,
//    past several groups and past a record page against an F32
//    reference of Inkling's attention over the same stored rows (q/k clip,
//    tau, relative bias, sink, gate): relative error below 2e-3.
// 4. Verification rows (one launch over consecutive positions) equal one
//    decode launch per row against F32.
// Exit 0 on success, 1 on a mismatch, 77 without a GPU.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/tests/kvarn_host.hpp"

namespace {

namespace fs = gufo::models::inkling2::fast;
namespace i2 = gufo::models::inkling2;
namespace oracle = gufo::testing::kvarn;
using gufo::hip::KvarnFp16Row;

int g_failures = 0;
std::mt19937 g_rng(20261129);

#define CHECK(cond, ...)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s -- ", __FILE__, __LINE__, \
                   #cond);                                                    \
      std::fprintf(stderr, __VA_ARGS__);                                      \
      std::fprintf(stderr, "\n");                                             \
      ++g_failures;                                                           \
    }                                                                         \
  } while (false)

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

template<typename T>
struct Dev {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Dev(std::size_t count) : n(count) {
    Hip(hipMalloc(&p, std::max<std::size_t>(1, n) * sizeof(T)), "malloc");
    Hip(hipMemset(p, 0, std::max<std::size_t>(1, n) * sizeof(T)), "memset");
  }
  ~Dev() { (void)hipFree(p); }
  Dev(const Dev&) = delete;
  void Put(const std::vector<T>& h) {
    Hip(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
        "put");
  }
  std::vector<T> Get() const {
    std::vector<T> h(n);
    Hip(hipDeviceSynchronize(), "sync");
    Hip(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "get");
    return h;
  }
};

constexpr unsigned kRow = 1024;

/// FP16 K and V rows as the writers store them: K L2-clipped per head, V
/// RMS-normalised per head, a few outlier channels.
void RandomRows(std::vector<std::uint16_t>& k, std::vector<std::uint16_t>& v,
                std::size_t positions) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  k.assign(positions * kRow, 0);
  v.assign(positions * kRow, 0);
  for (std::size_t t = 0; t < positions; ++t)
    for (unsigned h = 0; h < 8; ++h) {
      float kx[128], vx[128], kn = 0, vn = 0;
      for (unsigned d = 0; d < 128; ++d) {
        kx[d] = normal(g_rng) * (d % 29 == 3 ? 5.0F : 1.0F);
        vx[d] = normal(g_rng);
        kn += kx[d] * kx[d];
        vn += vx[d] * vx[d];
      }
      const float kf = std::min(1.0F, 22.627417F / (std::sqrt(kn) + 1e-6F));
      const float vf = 1.0F / std::sqrt(vn / 128.0F + 1e-6F);
      for (unsigned d = 0; d < 128; ++d) {
        k[t * kRow + h * 128 + d] = oracle::FloatToHalf(kx[d] * kf);
        v[t * kRow + h * 128 + d] = oracle::FloatToHalf(vx[d] * vf);
      }
    }
}

/// A visit's stored K/V after `length` positions, as the engine leaves it:
/// the plane (the sink and the last 256 positions in the ring) and the
/// records of every complete group, from the host encoder.
struct Stored {
  std::vector<std::uint16_t> k, v;  // every position (the FP16 rows)
  std::vector<std::uint16_t> plane_k, plane_v;
  std::vector<std::uint8_t> records;  // the region
};

Stored Store(const i2::KvarnFormat& f, std::size_t length) {
  Stored s;
  RandomRows(s.k, s.v, length);
  s.plane_k.assign(i2::kKvarnPlaneRows * kRow, 0);
  s.plane_v.assign(i2::kKvarnPlaneRows * kRow, 0);
  const std::size_t rows = i2::KvarnRecordRows(length);
  s.records.assign(std::max<std::size_t>(1, i2::KvarnSubRowsFor(f, rows)) *
                       i2::kKvarnSubRowBytes,
                   0);
  for (std::size_t t = 0; t < length; ++t)
    if (t < 128 || t + 256 >= length) {
      const auto row = KvarnFp16Row(static_cast<std::uint32_t>(t));
      std::memcpy(&s.plane_k[row * kRow], &s.k[t * kRow], kRow * 2);
      std::memcpy(&s.plane_v[row * kRow], &s.v[t * kRow], kRow * 2);
    }
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t first = (r + 1) * 128;
    for (unsigned pair = 0; pair < i2::kKvarnPairs; ++pair) {
      const auto record = i2::testing::EncodeRecord(
          f, [&](unsigned t) { return &s.k[(first + t) * kRow]; },
          [&](unsigned t) { return &s.v[(first + t) * kRow]; }, pair);
      std::memcpy(
          &s.records[i2::KvarnRecordOffset(f, r) + pair * f.record_bytes],
          record.data(), record.size());
    }
  }
  return s;
}

std::string Name(i2::KvType type) {
  return std::string(i2::KvTypeName(type));
}

// ---- 1. quantizer ----------------------------------------------------------

void Quantizer(i2::KvType type) {
  const auto f = i2::KvarnFormatOf(type);
  const std::size_t length = 128 * 40;
  std::vector<std::uint16_t> k, v;
  RandomRows(k, v, length);
  const std::size_t region =
      i2::KvarnSubRowsFor(f, i2::KvarnRecordRows(length)) *
      i2::kKvarnSubRowBytes;
  const auto groups = i2::KvarnRecordRows(length);
  std::vector<oracle::QuantizedTile> keys(groups * i2::kKvarnPairs),
      values(keys.size());
  for (std::size_t g = 0; g < groups; ++g)
    for (unsigned pair = 0; pair < i2::kKvarnPairs; ++pair) {
      const auto first = (g + 1) * 128, i = g * i2::kKvarnPairs + pair;
      i2::testing::EncodeRecord(
          f, [&](unsigned t) { return &k[(first + t) * kRow]; },
          [&](unsigned t) { return &v[(first + t) * kRow]; }, pair, &keys[i],
          &values[i]);
    }
  const auto check = [&](std::span<const std::uint8_t> bytes, std::size_t first,
                         std::size_t count) {
    std::size_t previous = 0;
    double worst = 0;
    const auto guard = [&](std::size_t end) {
      CHECK(std::all_of(bytes.begin() + previous, bytes.begin() + end,
                        [](auto b) { return b == 0; }),
            "padding or unrelated record overwritten");
    };
    for (auto g = first; g < first + count; ++g) {
      const auto start = i2::KvarnRecordOffset(f, g);
      guard(start);
      for (unsigned pair = 0; pair < i2::kKvarnPairs; ++pair) {
        const auto index = g * i2::kKvarnPairs + pair;
        for (bool key : {true, false}) {
          const auto* record = bytes.data() + start + pair * f.record_bytes;
          worst = std::max(worst, gufo::testing::kv::TileError(
                                      key ? keys[index] : values[index],
                                      [&](unsigned row, unsigned col) {
                                        return i2::testing::Read(
                                            record, f, key, key ? col : row,
                                            key ? row : col);
                                      }));
        }
      }
      previous = start + f.group_bytes;
    }
    guard(bytes.size());
    CHECK(worst <= 0.003, "%s record max relative L2 %.4e", Name(type).c_str(),
          worst);
  };
  Dev<__half> staging(fs::kKvarnStagingHalves);
  // A prompt chunk's groups from linear rows (groups 1..39 in two launches).
  {
    Dev<std::uint16_t> dk(k.size()), dv(v.size());
    dk.Put(k);
    dv.Put(v);
    Dev<std::uint8_t> rec(region);
    fs::KvarnQuantizeGroups(nullptr, dk.p, dv.p, rec.p, 1, 30, f, staging.p);
    fs::KvarnQuantizeGroups(nullptr, dk.p, dv.p, rec.p, 31, 9, f, staging.p);
    check(rec.Get(), 0, groups);
  }
  // Decode rows: a row ending group 1 (position 255), one ending group 2
  // (383), one ending none (300), in one launch over three sessions.
  {
    const int positions[3] = {255, 383, 300};
    Dev<std::uint16_t> pk0(i2::kKvarnPlaneRows * kRow),
        pv0(i2::kKvarnPlaneRows * kRow), pk1(i2::kKvarnPlaneRows * kRow),
        pv1(i2::kKvarnPlaneRows * kRow), pk2(i2::kKvarnPlaneRows * kRow),
        pv2(i2::kKvarnPlaneRows * kRow);
    Dev<std::uint16_t>* pk[3] = {&pk0, &pk1, &pk2};
    Dev<std::uint16_t>* pv[3] = {&pv0, &pv1, &pv2};
    Dev<std::uint8_t> rec0(region), rec1(region), rec2(region);
    Dev<std::uint8_t>* rec[3] = {&rec0, &rec1, &rec2};
    std::vector<fs::SlotEntry> table(3 * 54);
    for (int r = 0; r < 3; ++r) {
      std::vector<std::uint16_t> hk(i2::kKvarnPlaneRows * kRow, 0),
          hv(i2::kKvarnPlaneRows * kRow, 0);
      for (int t = 0; t <= positions[r]; ++t) {
        const auto row = KvarnFp16Row(static_cast<std::uint32_t>(t));
        std::memcpy(&hk[row * kRow], &k[t * kRow], kRow * 2);
        std::memcpy(&hv[row * kRow], &v[t * kRow], kRow * 2);
      }
      pk[r]->Put(hk);
      pv[r]->Put(hv);
      table[r * 54] = {pk[r]->p, pv[r]->p, nullptr, 384, 1, rec[r]->p};
    }
    Dev<fs::SlotEntry> dtable(table.size());
    dtable.Put(table);
    Dev<int> dpos(3);
    dpos.Put(std::vector<int>(positions, positions + 3));
    fs::KvarnFlushRows(nullptr, dtable.p, dpos.p, 3, 54, f, staging.p);
    for (int r = 0; r < 3; ++r) {
      const unsigned group = (positions[r] + 1) / 128;
      const bool complete = (positions[r] + 1) % 128 == 0 && group > 1;
      check(rec[r]->Get(), complete ? group - 2 : 0, complete ? 1 : 0);
    }
  }
}

// ---- 2. pack and store
// -----------------------------------------------------------

void PackAndStore(i2::KvType type) {
  const auto f = i2::KvarnFormatOf(type);
  for (const std::size_t start : {50U, 128U, 200U, 256U, 1000U, 2600U}) {
    const Stored s = Store(f, start);
    Dev<std::uint16_t> pk(s.plane_k.size()), pv(s.plane_v.size());
    pk.Put(s.plane_k);
    pv.Put(s.plane_v);
    Dev<std::uint8_t> rec(s.records.size());
    rec.Put(s.records);
    Dev<std::uint16_t> wk(start * kRow), wv(start * kRow);
    fs::KvarnPack(nullptr, pk.p, pv.p, rec.p, wk.p, wv.p,
                  static_cast<unsigned>(start), f);
    const auto gk = wk.Get(), gv = wv.Get();
    // Rows the plane keeps are copies: bit for bit. Dequantized rows may sit
    // one FP16 step from the host decoder: the device compiler contracts the
    // readers' code * scale + zero and the column product into the first
    // butterfly (v_fma_mix_f32), which depends on its scheduling. The record
    // reconstructions are checked against F32 in section 1 and attention
    // against an F32 reference in section 3. Near zero the FP16 step (at least
    // 2^-24) is below the float rounding of the order-one terms, so a result
    // within 2^-20 of the host's also passes.
    std::size_t copy_diff = 0, diff = 0, off_by_one = 0;
    unsigned worst = 0;
    double worst_abs = 0;
    const auto steps = [](std::uint16_t a, std::uint16_t b) {
      const auto ordered = [](std::uint16_t h) {
        return (h & 0x8000U) != 0 ? -static_cast<int>(h & 0x7FFFU)
                                  : static_cast<int>(h);
      };
      return static_cast<unsigned>(std::abs(ordered(a) - ordered(b)));
    };
    const std::size_t qend = start >= 256 ? start / 128 * 128 : 128;
    for (std::size_t t = 0; t < start; ++t)
      for (unsigned pair = 0; pair < i2::kKvarnPairs; ++pair)
        for (const bool key : {true, false}) {
          const auto& got = key ? gk : gv;
          if (t < 128 || t >= qend) {
            const auto& rows = key ? s.k : s.v;
            for (unsigned c = 0; c < 256; ++c)
              copy_diff += got[t * kRow + pair * 256 + c] !=
                           rows[t * kRow + pair * 256 + c];
            continue;
          }
          const std::uint8_t* record = s.records.data() +
                                       i2::KvarnRecordOffset(f, t / 128 - 1) +
                                       pair * f.record_bytes;
          const auto want = i2::testing::DecodeToken(
              record, f, static_cast<unsigned>(t % 128), key);
          for (unsigned c = 0; c < 256; ++c) {
            const std::uint16_t g = got[t * kRow + pair * 256 + c];
            const unsigned d = steps(g, want[c]);
            const double a = std::abs(double(oracle::HalfToFloat(g)) -
                                      oracle::HalfToFloat(want[c]));
            worst = std::max(worst, d);
            worst_abs = std::max(worst_abs, a);
            off_by_one += d == 1;
            diff += d > 1 && a > 0x1p-20;
          }
        }
    CHECK(copy_diff == 0, "%s pack at %zu: %zu copied halves differ",
          Name(type).c_str(), start, copy_diff);
    CHECK(diff == 0,
          "%s pack at %zu: %zu halves differ by more than one FP16 step "
          "and 2^-20",
          Name(type).c_str(), start, diff);
    std::printf(
        "%s pack at %zu: %zu halves one FP16 step from the host "
        "decoder (max %u steps, %.3e)\n",
        Name(type).c_str(), start, off_by_one, worst, worst_abs);
  }
  // Store: a chunk [100, 700) keeps the sink rows 100..127 and the last 256
  // positions; others are left alone.
  {
    std::vector<std::uint16_t> k, v;
    RandomRows(k, v, 700);
    Dev<std::uint16_t> wk(k.size()), wv(v.size());
    wk.Put(k);
    wv.Put(v);
    std::vector<std::uint16_t> before(i2::kKvarnPlaneRows * kRow, 7);
    Dev<std::uint16_t> pk(before.size()), pv(before.size());
    pk.Put(before);
    pv.Put(before);
    fs::KvarnStoreChunk(nullptr, wk.p, wv.p, pk.p, pv.p, 100, 700);
    std::size_t diff = 0;
    for (const bool key : {true, false}) {
      const auto got = (key ? pk : pv).Get();
      const auto& rows = key ? k : v;
      for (std::size_t row = 0; row < i2::kKvarnPlaneRows; ++row) {
        std::size_t source = SIZE_MAX;
        if (row >= 100 && row < 128)
          source = row;
        for (std::size_t t = 444; t < 700; ++t)
          if (KvarnFp16Row(static_cast<std::uint32_t>(t)) == row)
            source = t;
        for (unsigned c = 0; c < kRow; ++c)
          diff += got[row * kRow + c] !=
                  (source == SIZE_MAX ? 7 : rows[source * kRow + c]);
      }
    }
    CHECK(diff == 0, "%s store: %zu halves differ", Name(type).c_str(), diff);
  }
}

// ---- 3. and 4. attention
// --------------------------------------------------------

float Half(std::uint16_t h) {
  return oracle::HalfToFloat(h);
}
float RoundHalf(float x) {
  return oracle::RoundHalf(x);
}

struct AttnInputs {
  std::vector<float> q, r, gate, qscale, rclip, sink;  // per row: [3072], [384]
  std::vector<std::uint16_t> bt;                       // [1024][16]
};

AttnInputs RandomInputs(int rows) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  AttnInputs in;
  constexpr int kSProj = 8576;  // engine.cpp's decode row stride
  in.q.assign(static_cast<std::size_t>(rows) * kSProj, 0);
  in.r.assign(static_cast<std::size_t>(rows) * kSProj, 0);
  in.gate.assign(static_cast<std::size_t>(rows) * kSProj, 0);
  for (int b = 0; b < rows; ++b)
    for (int i = 0; i < 3072; ++i) {
      in.q[b * kSProj + i] = normal(g_rng) * 2.0F;
      in.gate[b * kSProj + i] = normal(g_rng);
      if (i < 384)
        in.r[b * kSProj + i] = normal(g_rng);
    }
  in.qscale.resize(3072);
  for (auto& x : in.qscale)
    x = 1.0F + 0.1F * normal(g_rng);
  in.rclip.resize(384);
  for (auto& x : in.rclip)
    x = 0.5F + 0.1F * normal(g_rng);
  in.sink.resize(static_cast<std::size_t>(rows) * 24);
  for (auto& x : in.sink)
    x = normal(g_rng);
  in.bt.resize(1024 * 16);
  for (auto& x : in.bt)
    x = oracle::FloatToHalf(0.3F * normal(g_rng));
  return in;
}

int BucketCtx(int pos) {
  int c = 2048;
  while (c < pos + 1)
    c *= 2;
  return c;
}

/// The stored key/value row of position t (original frame, float) for KV
/// head h: FP16 rows for the sink and the tail, records rotated back in
/// F32 otherwise.
std::vector<float> StoredRow(const Stored& s, const i2::KvarnFormat& f, int p0,
                             int t, unsigned kvh, bool key) {
  std::vector<float> out(128);
  const int qend = p0 >= 256 ? p0 / 128 * 128 : 128;
  if (t < 128 || t >= qend) {
    const auto& rows = key ? s.k : s.v;
    for (unsigned d = 0; d < 128; ++d)
      out[d] = Half(rows[static_cast<std::size_t>(t) * kRow + kvh * 128 + d]);
    return out;
  }
  const unsigned pair = kvh / 2, half = kvh % 2;
  const std::uint8_t* record = s.records.data() +
                               i2::KvarnRecordOffset(f, t / 128 - 1) +
                               pair * f.record_bytes;
  std::vector<float> y(256);
  for (unsigned c = 0; c < 256; ++c)
    y[c] = i2::testing::Read(record, f, key, t % 128, c);
  for (std::size_t len = 1; len < 256; len <<= 1)
    for (std::size_t i = 0; i < 256; i += 2 * len)
      for (std::size_t j = i; j < i + len; ++j) {
        const float a = y[j], b = y[j + len];
        y[j] = a + b;
        y[j + len] = a - b;
      }
  for (unsigned d = 0; d < 128; ++d)
    out[d] = y[half * 128 + d] / 16.0F;
  return out;
}

/// Inkling attention of one row at p0 over the stored rows, in F32.
std::vector<float> Reference(const Stored& s, const i2::KvarnFormat& f,
                             const AttnInputs& in, int row, int p0) {
  constexpr int kSProj = 8576;
  std::vector<float> out(3072);
  const float tau = 1.0F + 0.1F * std::log(std::max(1.0F, (p0 + 1) / 8192.0F));
  for (int h = 0; h < 24; ++h) {
    const unsigned kvh = static_cast<unsigned>(h / 3);
    float x[128];
    float ss = 0;
    for (int d = 0; d < 128; ++d) {
      x[d] = in.q[row * kSProj + h * 128 + d] * in.qscale[h * 128 + d];
      ss += float(x[d]) * x[d];
    }
    const float sc = std::min(1.0F, 22.627417F / (std::sqrt(ss) + 1e-6F)) *
                     tau * 0.08838834764831845F;
    float q[128];
    for (int d = 0; d < 128; ++d)
      q[d] = RoundHalf(static_cast<float>(x[d] * sc));
    float rv[16];
    float rs = 0;
    for (int i = 0; i < 16; ++i) {
      rv[i] = in.r[row * kSProj + h * 16 + i] * in.rclip[h * 16 + i];
      rs += float(rv[i]) * rv[i];
    }
    const float rf = std::min(1.0F, 8.0F / (std::sqrt(rs) + 1e-6F)) * tau;
    float rq[16];
    for (int i = 0; i < 16; ++i)
      rq[i] = RoundHalf(static_cast<float>(rv[i] * rf));
    std::vector<float> scores(p0 + 1);
    float m = in.sink[row * 24 + h];
    for (int t = 0; t <= p0; ++t) {
      const auto kr = StoredRow(s, f, p0, t, kvh, true);
      float sc2 = 0;
      for (int d = 0; d < 128; ++d)
        sc2 += q[d] * kr[d];
      if (p0 - t < 1024)
        for (int i = 0; i < 16; ++i)
          sc2 += rq[i] * Half(in.bt[(p0 - t) * 16 + i]);
      scores[t] = sc2;
      m = std::max(m, sc2);
    }
    float z = std::exp(in.sink[row * 24 + h] - m);
    std::vector<float> o(128, 0.0);
    for (int t = 0; t <= p0; ++t) {
      const float e = std::exp(scores[t] - m);
      z += e;
      const auto vr = StoredRow(s, f, p0, t, kvh, false);
      for (int d = 0; d < 128; ++d)
        o[d] += e * vr[d];
    }
    for (int d = 0; d < 128; ++d) {
      const float g = in.gate[row * kSProj + h * 128 + d];
      out[h * 128 + d] = o[d] / z / (1.0F + std::exp(-g));
    }
  }
  return out;
}

/// Runs KvarnAttnDecode for rows at `positions` (one session's consecutive
/// positions or several sessions) over the stored rows of `s`.
std::vector<float> RunAttention(const Stored& s, const i2::KvarnFormat& f,
                                const AttnInputs& in,
                                const std::vector<int>& positions) {
  constexpr int kSProj = 8576, kMaxSplit = 256;
  const int nb = static_cast<int>(positions.size());
  Dev<std::uint16_t> pk(s.plane_k.size()), pv(s.plane_v.size());
  pk.Put(s.plane_k);
  pv.Put(s.plane_v);
  Dev<std::uint8_t> rec(s.records.size());
  rec.Put(s.records);
  std::vector<fs::SlotEntry> table(static_cast<std::size_t>(nb) * 54);
  for (int b = 0; b < nb; ++b)
    table[b * 54] = {pk.p, pv.p, nullptr, 384, 1, rec.p};
  Dev<fs::SlotEntry> dtable(table.size());
  dtable.Put(table);
  Dev<int> dpos(positions.size());
  dpos.Put(positions);
  Dev<float> q(in.q.size()), r(in.r.size()), gate(in.gate.size()),
      qscale(in.qscale.size()), rclip(in.rclip.size()), sink(in.sink.size());
  q.Put(in.q);
  r.Put(in.r);
  gate.Put(in.gate);
  qscale.Put(in.qscale);
  rclip.Put(in.rclip);
  sink.Put(in.sink);
  Dev<std::uint16_t> bt(in.bt.size());
  bt.Put(in.bt);
  Dev<float> out(static_cast<std::size_t>(nb) * 3072);
  const std::size_t ws_tok = std::size_t{kMaxSplit} * 8 * 12;
  Dev<float> ws_o(nb * ws_tok * 128), ws_m(nb * ws_tok), ws_l(nb * ws_tok);
  fs::AttnArgs a{};
  a.slot = dtable.p;
  a.slot_stride = 54;
  a.pos = dpos.p;
  a.q = q.p;
  a.r = r.p;
  a.qscale = qscale.p;
  a.rclip = rclip.p;
  a.bt = bt.p;
  a.sink = sink.p;
  a.gate = gate.p;
  a.out = out.p;
  a.ws_o = ws_o.p;
  a.ws_m = ws_m.p;
  a.ws_l = ws_l.p;
  a.swa = 0;
  const int bucket =
      BucketCtx(*std::max_element(positions.begin(), positions.end()));
  int chunk = std::clamp(bucket / 32, 128, 2048);
  chunk = std::max(chunk, (bucket / 256 + 63) / 64 * 64);
  a.chunk = chunk;
  a.nsplit = (bucket + chunk - 1) / chunk;
  a.qk_thr = 22.627417F;
  a.r_thr = 8.0F;
  a.tau_floor = 8192.0F;
  a.tau_alpha = 0.1F;
  a.ldp = kSProj;
  a.ws_tok = static_cast<int>(ws_tok);
  fs::KvarnAttnDecode(nullptr, a, f, nb);
  return out.Get();
}

void CompareAttention(std::span<const float> observed,
                      std::span<const float> expected, i2::KvType type,
                      int pos) {
  float maximum = 0, error = 0;
  CHECK(observed.size() == expected.size(), "attention output shape");
  for (size_t i = 0; i < expected.size(); ++i) {
    CHECK(std::isfinite(observed[i]) && std::isfinite(expected[i]),
          "nonfinite attention");
    maximum = std::max(maximum, std::abs(expected[i]));
    error = std::max(error, std::abs(observed[i] - expected[i]));
  }
  CHECK(error <= 2e-3F * maximum, "%s attention at %d: max error %.3e of %.3e",
        Name(type).c_str(), pos, error, maximum);
}

void Attention(i2::KvType type) {
  const auto f = i2::KvarnFormatOf(type);
  // 2,800: 20 records, past a record page of every type.
  for (const int p0 : {60, 127, 128, 200, 255, 256, 700, 2500, 2800}) {
    const Stored s = Store(f, static_cast<std::size_t>(p0) + 1);
    const auto in = RandomInputs(1);
    const auto got = RunAttention(s, f, in, {p0});
    const auto want = Reference(s, f, in, 0, p0);
    CompareAttention(got, want, type, p0);
  }
  // Check verification and decode separately against the F32 definition.
  for (const int p0 : {250, 380, 2400}) {
    const Stored s = Store(f, static_cast<std::size_t>(p0) + 8);
    const auto in = RandomInputs(8);
    std::vector<int> positions(8);
    for (int b = 0; b < 8; ++b)
      positions[b] = p0 + b;
    const auto together = RunAttention(s, f, in, positions);
    for (int b = 0; b < 8; ++b) {
      AttnInputs one = in;
      constexpr int kSProj = 8576;
      std::copy_n(in.q.begin() + b * kSProj, kSProj, one.q.begin());
      std::copy_n(in.r.begin() + b * kSProj, kSProj, one.r.begin());
      std::copy_n(in.gate.begin() + b * kSProj, kSProj, one.gate.begin());
      std::copy_n(in.sink.begin() + b * 24, 24, one.sink.begin());
      const auto alone = RunAttention(s, f, one, {positions[b]});
      const auto reference = Reference(s, f, in, b, positions[b]);
      CompareAttention(alone, reference, type, positions[b]);
      CompareAttention(std::span(together).subspan(b * 3072, 3072), reference,
                       type, positions[b]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("no GPU: skipped");
    return 77;
  }
  std::vector<i2::KvType> types = {
      i2::KvType::kKvarnK4V2, i2::KvType::kKvarnK4V4, i2::KvType::kKvarnK6V6};
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--type" && i + 1 < argc) {
      const auto t = i2::ParseKvType(argv[++i]);
      if (!t || !i2::IsKvarn(*t)) {
        std::fprintf(stderr, "unknown --type\n");
        return 2;
      }
      types = {*t};
    }
  for (const auto type : types) {
    Quantizer(type);
    PackAndStore(type);
    Attention(type);
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "inkling2 kvarn ops test: %d failures\n", g_failures);
    return 1;
  }
  std::puts("inkling2 kvarn ops test: OK");
  return 0;
}
