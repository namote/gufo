// Inkling 2 Mini KVarN host checks: record
// geometry on demand-mapped pages, the record rows and tails of passes, the
// plane rows a checkpoint holds, the component layout, the --kv-cache-type
// names, and encode/decode of a group against the CPU oracle
// (tests/support/kvarn_fake_quant.hpp): a host encoder from the oracle's
// quantizer, packed as kvarn_detail::KvarnQuantizeTile packs (the layout
// qwen_attention_kvarn_ops_test unpacks), decoded by the element decoders the
// kernels use (kvarn_record.hpp).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "src/cli/kv_cache_type.hpp"
#include "src/models/inkling2/descriptor.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/kvarn_record.hpp"
#include "src/models/inkling2/state_layout.hpp"
#include "src/models/inkling2/tests/kvarn_host.hpp"
#include "tests/support/kvarn_fake_quant.hpp"

namespace {

using namespace gufo::models::inkling2;
namespace hipk = gufo::hip;
namespace oracle = gufo::testing::kvarn;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

constexpr std::array<KvType, 3> kKvarnTypes = {
    KvType::kKvarnK4V2, KvType::kKvarnK4V4, KvType::kKvarnK6V6};

// ---- geometry
// ----------------------------------------------------------------

void Geometry() {
  for (const auto type : kKvarnTypes) {
    const auto f = KvarnFormatOf(type);
    CHECK(f.group_bytes == kKvarnPairs * f.record_bytes);
    CHECK(f.group_sub_rows * kKvarnSubRowBytes == f.group_bytes);
    CHECK(f.groups_per_page * f.group_sub_rows <= kKvarnPageSubRows);
    CHECK((f.groups_per_page + 1) * f.group_sub_rows > kKvarnPageSubRows);
    // Records never cross a page and never overlap.
    std::size_t previous_end = 0;
    for (std::size_t r = 0; r < 200; ++r) {
      const auto first = KvarnRecordSubRow(f, r);
      const auto end = first + f.group_sub_rows;
      CHECK(first / kKvarnPageSubRows == (end - 1) / kKvarnPageSubRows);
      CHECK(first >= previous_end);
      CHECK(KvarnSubRowsFor(f, r + 1) == end);
      CHECK(KvarnRecordOffset(f, r) == first * kKvarnSubRowBytes);
      previous_end = end;
    }
    CHECK(KvarnSubRowsFor(f, 0) == 0);
    CHECK(KvarnRecordPages(f, 0) == 0);
    CHECK(KvarnRecordPages(f, f.groups_per_page) == 1);
    CHECK(KvarnRecordPages(f, f.groups_per_page + 1) == 2);
    // A region for a context holds every record of a full session.
    for (const std::uint32_t context : {1U, 255U, 256U, 4096U, 1048576U}) {
      const auto rows = KvarnRecordRows(context);
      CHECK(KvarnRegionSubRows(f, context) >= KvarnSubRowsFor(f, rows));
      CHECK(KvarnRegionSubRows(f, context) % kKvarnPageSubRows == 0);
    }
    // Bytes per token of the 8 global visits, page tails included.
    std::printf(
        "%s: record %zu B, group %zu B (%zu sub-rows), %zu groups = %zu "
        "tokens per page, %zu B per token for 8 visits\n",
        std::string(KvTypeName(type)).c_str(), f.record_bytes, f.group_bytes,
        f.group_sub_rows, f.groups_per_page, f.tokens_per_page,
        KvarnBytesPerToken(f, 8));
  }
  CHECK(KvarnBytesPerToken(KvarnFormatOf(KvType::kKvarnK4V2), 8) == 6899);
  CHECK(KvarnBytesPerToken(KvarnFormatOf(KvType::kKvarnK4V4), 8) == 9363);
  CHECK(KvarnBytesPerToken(KvarnFormatOf(KvType::kKvarnK6V6), 8) == 13108);
  CHECK(KvarnFormatOf(KvType::kKvarnK4V2).tokens_per_page == 2432);
  CHECK(KvarnFormatOf(KvType::kKvarnK4V4).tokens_per_page == 1792);
  CHECK(KvarnFormatOf(KvType::kKvarnK6V6).tokens_per_page == 1280);
  CHECK(KvarnRecordRows(0) == 0 && KvarnRecordRows(255) == 0 &&
        KvarnRecordRows(256) == 1 && KvarnRecordRows(383) == 1 &&
        KvarnRecordRows(384) == 2);
}

// ---- passes and tails
// ----------------------------------------------------------

void Passes() {
  hipk::KvarnTail tail = KvarnResetTail();
  // A 4,096-token prompt chunk: groups 1..31 quantized, the tail empty.
  auto w = PlanKvarnWrites(tail, 0, 4096, true);
  CHECK(w.error.empty());
  CHECK(w.first_record == 0 && w.end_record == 31);
  CHECK(w.tail.flushed_end == 4096 && w.tail.written_end == 4096);
  tail = w.tail;
  // Decode at 4,096 writes no record; at 4,223 it completes group 32.
  w = PlanKvarnWrites(tail, 4096, 4097, false);
  CHECK(w.error.empty() && w.end_record == w.first_record);
  tail = w.tail;
  for (std::uint32_t p = 4097; p < 4223; ++p) {
    w = PlanKvarnWrites(tail, p, p + 1, false);
    CHECK(w.error.empty() && w.end_record == w.first_record);
    tail = w.tail;
  }
  w = PlanKvarnWrites(tail, 4223, 4224, false);
  CHECK(w.error.empty() && w.first_record == 31 && w.end_record == 32);
  CHECK(w.tail.flushed_end == 4224);
  tail = w.tail;
  // Verification rows across a group end: the group is quantized in the
  // pass; a rejection keeps the tail past the frontier and the next pass
  // reopens it from the ring.
  for (std::uint32_t p = 4224; p < 4340; ++p)
    tail = PlanKvarnWrites(tail, p, p + 1, false).tail;
  w = PlanKvarnWrites(tail, 4340, 4360, false);
  CHECK(w.error.empty() && w.first_record == 32 && w.end_record == 33);
  CHECK(w.tail.flushed_end == 4352 && w.tail.written_end == 4360);
  tail = w.tail;
  w = PlanKvarnWrites(tail, 4345, 4346, false);  // kept 5 rows
  CHECK(w.error.empty() && w.end_record == w.first_record);
  CHECK(w.tail.flushed_end == 4224 && w.tail.written_end == 4360);
  // The written record rows bound every requantization: a pass reopening a
  // group writes it again only when it completes inside the pass.
  const auto again = KvarnWrittenRecords(w.tail, 4346, 4352);
  CHECK(again.first_record == 32 && again.end_record == 33);
  // A lagging group (the 27B rule would leave one) is refused.
  w = PlanKvarnWrites({.flushed_end = 128, .written_end = 300}, 300, 301,
                      false);
  CHECK(!w.error.empty());
  // A rewind into a group the ring no longer holds is refused.
  w = PlanKvarnWrites({.flushed_end = 4352, .written_end = 4400}, 4000, 4001,
                      false);
  CHECK(!w.error.empty());
  w = PlanKvarnWrites({.flushed_end = 4352, .written_end = 4400}, 4000, 4300,
                      true);
  CHECK(!w.error.empty());
  // Decode and verification passes hold at most one group.
  w = PlanKvarnWrites(KvarnResetTail(), 0, 200, false);
  CHECK(!w.error.empty());
  w = PlanKvarnWrites(KvarnResetTail(), 0, 0, true);
  CHECK(!w.error.empty());
  // The sink is never a record.
  w = PlanKvarnWrites(KvarnResetTail(), 0, 128, true);
  CHECK(w.error.empty() && w.end_record == w.first_record &&
        w.tail.flushed_end == 128);
  w = PlanKvarnWrites(KvarnResetTail(), 0, 256, true);
  CHECK(w.error.empty() && w.first_record == 0 && w.end_record == 1);

  // Restored tails: every complete group a record, the ring from the last
  // group end; a rewind before it is refused.
  auto restored = KvarnRestoredTailAt(100);
  CHECK(restored.flushed_end == 128 && restored.written_end == 100);
  restored = KvarnRestoredTailAt(300);
  CHECK(restored.flushed_end == 256 && restored.written_end == 385);
  CHECK(PlanKvarnWrites(restored, 300, 301, false).error.empty());
  CHECK(!PlanKvarnWrites(restored, 250, 251, false).error.empty());
  restored = KvarnRestoredTailAt(256);
  CHECK(restored.flushed_end == 256);
  CHECK(PlanKvarnWrites(restored, 256, 257, false).error.empty());
}

void PlaneRows() {
  for (const std::uint64_t position :
       {0ULL, 1ULL, 50ULL, 127ULL, 128ULL, 129ULL, 255ULL, 256ULL, 300ULL,
        383ULL, 384ULL, 1000ULL, 4095ULL, 4096ULL, 100000ULL}) {
    std::set<std::size_t> valid;
    for (std::uint64_t p = 0; p < std::min<std::uint64_t>(position, 128); ++p)
      valid.insert(p);
    if (position > 128) {
      const std::uint64_t base =
          std::max<std::uint64_t>(128, position / 128 * 128);
      for (std::uint64_t p = base; p < position; ++p)
        valid.insert(hipk::KvarnFp16Row(static_cast<std::uint32_t>(p)));
    }
    for (std::size_t row = 0; row < kKvarnPlaneRows; ++row)
      CHECK(KvarnPlaneRowValid(position, row) == (valid.count(row) == 1));
    // The mask zeroes exactly the other rows, in both planes and pieces.
    std::vector<std::byte> state(kKvarnPlaneStateBytes, std::byte{0xA5});
    const std::size_t cut = 3 * kKvarnPlaneRowBytes + 17;
    MaskKvarnPlane(position, 0, std::span(state).first(cut));
    MaskKvarnPlane(position, cut, std::span(state).subspan(cut));
    for (std::size_t plane = 0; plane < 2; ++plane)
      for (std::size_t row = 0; row < kKvarnPlaneRows; ++row) {
        const auto* bytes =
            state.data() + plane * kKvarnPlaneBytes + row * kKvarnPlaneRowBytes;
        const bool kept =
            std::all_of(bytes, bytes + kKvarnPlaneRowBytes,
                        [](std::byte b) { return b == std::byte{0xA5}; });
        const bool zero =
            std::all_of(bytes, bytes + kKvarnPlaneRowBytes,
                        [](std::byte b) { return b == std::byte{0}; });
        CHECK(valid.count(row) == 1 ? kept : zero);
      }
  }
}

// ---- layout, identity, options ---------------------------------------------

void Layout() {
  Inkling2Config config;
  for (const std::uint32_t il : {5U, 11U, 17U, 23U})
    config.global_layer[il] = true;
  const StateLayout fp16(config, 1024 + 4096, false);
  for (const auto type : kKvarnTypes) {
    const StateLayout layout(config, 1024 + 4096, false, type);
    CHECK(layout.kv_type() == type);
    CHECK(layout.components().size() == fp16.components().size());
    std::size_t records = 0;
    for (const auto& c : layout.components())
      if (IsKvarnRecords(c)) {
        ++records;
        CHECK(c.global &&
              c.descriptor.kind == gufo::cache::ComponentKind::kAppendRows);
        CHECK(c.descriptor.row_bytes == KvarnFormatOf(type).group_bytes);
        CHECK(c.descriptor.layout_version ==
              static_cast<std::uint32_t>(type) + 1);
      }
    CHECK(records == 8);
    for (const std::size_t position : {0U, 255U, 256U, 3000U}) {
      const auto positions = layout.Positions(position);
      for (std::size_t i = 0; i < positions.size(); ++i)
        CHECK(positions[i].valid_rows == (IsKvarnRecords(layout.components()[i])
                                              ? KvarnRecordRows(position)
                                              : position));
    }
    // Growing bytes: 8 record regions in whole pages.
    CHECK(layout.GrowingBytesPerToken() ==
          8 * KvarnBytesPerToken(KvarnFormatOf(type), 1));
    CHECK(layout.SessionBytes(0) ==
          fp16.SessionBytes(0) + 8 * kKvarnPlaneStateBytes);
    // The drafter's global layer stays FP16.
    const StateLayout drafter(config, 1024 + 4096, true, type);
    std::size_t fp16_rows = 0;
    for (const auto& c : drafter.components())
      if (c.part == Part::kKey && c.global)
        ++fp16_rows;
    CHECK(fp16_rows == 1);
  }
  CHECK(fp16.GrowingBytesPerToken() == 32768);
  // Identity and ABI name the type; fp16 keeps its old spelling.
  const auto fp16_fields = Inkling2KvFields(KvType::kFp16);
  CHECK(fp16_fields.size() == 1 && fp16_fields.front().name == "kv_dtype" &&
        fp16_fields.front().value == "f16");
  CHECK(Inkling2StateAbi(KvType::kFp16) == std::string(kStateAbi));
  std::set<std::string> ids, abis;
  for (const auto type : {KvType::kFp16, KvType::kKvarnK4V2, KvType::kKvarnK4V4,
                          KvType::kKvarnK6V6}) {
    ids.insert(Inkling2KvFields(type).front().value);
    abis.insert(Inkling2StateAbi(type));
    const auto d = Inkling2Descriptor(4096, true, 8, {1, 2, 3}, type);
    CHECK(d.kv_cache_type == KvTypeName(type));
    CHECK(d.state_abi == Inkling2StateAbi(type));
    CHECK(d.kv_layout_version == (IsKvarn(type) ? 2U : 1U));
  }
  CHECK(ids.size() == 4 && abis.size() == 4);
}

void Options() {
  using gufo::cli::KvCacheType;
  for (const auto type : {KvCacheType::kFp16, KvCacheType::kKvarnK4V2,
                          KvCacheType::kKvarnK4V4, KvCacheType::kKvarnK6V6}) {
    const auto name = gufo::cli::KvCacheTypeName(type);
    const auto ours = ParseKvType(name);
    CHECK(ours.has_value());
    if (ours)
      CHECK(KvTypeName(*ours) == name);
    std::optional<KvCacheType> resolved;
    std::string error;
    CHECK(gufo::cli::ResolveKvCacheType("inkling2_loop", type, &resolved,
                                        &error) &&
          resolved == type);
  }
  std::optional<KvCacheType> resolved;
  std::string error;
  CHECK(gufo::cli::ResolveKvCacheType("inkling2_loop", std::nullopt, &resolved,
                                      &error) &&
        resolved == KvCacheType::kKvarnK6V6);  // the default since I9
  CHECK(!ParseKvType("kvarn") && !ParseKvType("f16"));
}

// ---- encode/decode against the oracle
// -------------------------------------------

void RoundTrip() {
  std::mt19937 rng(20261129);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (const auto type : kKvarnTypes) {
    const auto f = KvarnFormatOf(type);
    const auto r = hipk::KvarnRecord(f.value_bits, f.order, f.key_bits);
    // One group of K and V rows of the 8 heads, as the writers store them:
    // K L2-clipped to 22.6, V with RMS 1 per head; a few outliers.
    std::vector<std::uint16_t> k(128 * 1024), v(128 * 1024);
    for (unsigned t = 0; t < 128; ++t)
      for (unsigned h = 0; h < 8; ++h) {
        float kn = 0, vn = 0;
        std::array<float, 128> kx{}, vx{};
        for (unsigned d = 0; d < 128; ++d) {
          kx[d] = normal(rng) * (d % 37 == 0 ? 6.0F : 1.0F);
          vx[d] = normal(rng) * (1.0F + 0.5F * (h % 3));
          kn += kx[d] * kx[d];
          vn += vx[d] * vx[d];
        }
        const float kf = std::min(1.0F, 22.627417F / (std::sqrt(kn) + 1e-6F));
        const float vf = 1.0F / std::sqrt(vn / 128.0F + 1e-6F);
        for (unsigned d = 0; d < 128; ++d) {
          k[(t * 8 + h) * 128 + d] = oracle::FloatToHalf(kx[d] * kf);
          v[(t * 8 + h) * 128 + d] = oracle::FloatToHalf(vx[d] * vf);
        }
      }
    double err_k = 0, ref_k = 0, err_v = 0, ref_v = 0;
    for (unsigned pair = 0; pair < kKvarnPairs; ++pair) {
      std::vector<std::uint8_t> record(r.bytes, 0);
      // Rotated tiles: x H / 16 rounded to FP16, the store's numerics.
      std::vector<float> ktile(256 * 128), vtile(128 * 256);
      for (unsigned t = 0; t < 128; ++t)
        for (const bool key : {true, false}) {
          std::vector<float> y(256);
          const auto& rows = key ? k : v;
          for (unsigned c = 0; c < 256; ++c)
            y[c] = oracle::HalfToFloat(rows[t * 1024 + pair * 256 + c]);
          oracle::Hadamard(y);
          for (unsigned c = 0; c < 256; ++c) {
            const float h = oracle::RoundHalf(y[c]);
            if (key)
              ktile[c * 128 + t] = h;
            else
              vtile[t * 256 + c] = h;
          }
        }
      auto kq = oracle::QuantizeTileCodes(ktile, 256, 128, f.key_bits, true, 8);
      auto vq =
          oracle::QuantizeTileCodes(vtile, 128, 256, f.value_bits, true, 8);
      testing::PackKey(kq, f.key_bits, r, record.data());
      testing::PackValue(vq, f.value_bits, f.order, r, record.data());
      // The element decoders read back the oracle's values bit for bit.
      bool exact = true;
      for (unsigned t = 0; t < 128; ++t)
        for (unsigned c = 0; c < 256; ++c) {
          const float kd = (static_cast<float>(kq.codes[c * 128 + t]) *
                                oracle::HalfToFloat(kq.scale[c]) +
                            oracle::HalfToFloat(kq.zero[c])) *
                           oracle::HalfToFloat(kq.column[t]);
          const float vd = (static_cast<float>(vq.codes[t * 256 + c]) *
                                oracle::HalfToFloat(vq.scale[t]) +
                            oracle::HalfToFloat(vq.zero[t])) *
                           oracle::HalfToFloat(vq.column[c]);
          exact &= kvarn::KeyCode(record.data(), r, t, c, f.key_bits) ==
                   kq.codes[c * 128 + t];
          exact &= kvarn::ValueCode(record.data(), r, t, c, f.value_bits,
                                    f.order) == vq.codes[t * 256 + c];
          exact &= std::bit_cast<std::uint32_t>(
                       kvarn::KeyValue(record.data(), r, t, c, f.key_bits)) ==
                   std::bit_cast<std::uint32_t>(kd);
          exact &= std::bit_cast<std::uint32_t>(kvarn::ValueValue(
                       record.data(), r, t, c, f.value_bits, f.order)) ==
                   std::bit_cast<std::uint32_t>(vd);
        }
      CHECK(exact);
      // The shared encoder (kvarn_host.hpp, the GPU test's reference) packs
      // the same bytes.
      CHECK(testing::EncodeRecord(
                f, [&](unsigned t) { return k.data() + std::size_t{t} * 1024; },
                [&](unsigned t) { return v.data() + std::size_t{t} * 1024; },
                pair) == record);
      // The per-lane and per-channel readers the kernels use agree.
      bool readers = true;
      for (unsigned t = 0; t < 128; ++t)
        for (unsigned l = 0; l < 32; ++l) {
          unsigned codes[8];
          kvarn::TokenMajorCodes8(record.data() + r.k_codes, t, l, f.key_bits,
                                  codes);
          for (unsigned j = 0; j < 8; ++j)
            readers &= codes[j] == kvarn::KeyCode(record.data(), r, t,
                                                  8 * l + j, f.key_bits);
        }
      for (unsigned c = 0; c < 256; ++c)
        for (unsigned i = 0; i < 8; ++i) {
          unsigned codes[16];
          kvarn::ValueCodes16(record.data(), r, c, i, f.value_bits, f.order,
                              codes);
          for (unsigned k = 0; k < 16; ++k)
            readers &=
                codes[k] == kvarn::ValueCode(record.data(), r, 16 * i + k, c,
                                             f.value_bits, f.order);
        }
      CHECK(readers);
      // Back to the original frame as the prefill pack does (float dequant,
      // inverse rotation, one FP16 rounding), against the oracle's
      // FakeQuantize of the same pair (heads = 1, dim = 256), which rounds
      // the dequantized value to FP16 before the rotation: within an FP16
      // step of it, and both close to the input.
      std::vector<std::uint16_t> kpair(128 * 256), vpair(128 * 256);
      for (unsigned t = 0; t < 128; ++t)
        for (unsigned c = 0; c < 256; ++c) {
          kpair[t * 256 + c] = k[t * 1024 + pair * 256 + c];
          vpair[t * 256 + c] = v[t * 1024 + pair * 256 + c];
        }
      std::vector<std::uint16_t> kfake(128 * 256 * 2, 0),
          vfake(128 * 256 * 2, 0);
      // The oracle skips group 0 (the sink): put the group at group 1.
      std::copy(kpair.begin(), kpair.end(), kfake.begin() + 128 * 256);
      std::copy(vpair.begin(), vpair.end(), vfake.begin() + 128 * 256);
      const auto config =
          *oracle::ParseConfig("kvarn_k" + std::to_string(f.key_bits) + "v" +
                               std::to_string(f.value_bits) + "_g128");
      (void)oracle::FakeQuantize(kfake, 1, 256, true, config, 1, 2);
      (void)oracle::FakeQuantize(vfake, 1, 256, false, config, 1, 2);
      double max_step = 0;
      for (unsigned t = 0; t < 128; ++t)
        for (const bool key : {true, false}) {
          std::vector<float> y(256);
          for (unsigned c = 0; c < 256; ++c)
            y[c] = key ? kvarn::KeyValue(record.data(), r, t, c, f.key_bits)
                       : kvarn::ValueValue(record.data(), r, t, c, f.value_bits,
                                           f.order);
          float largest = 0;
          for (const float x : y)
            largest = std::max(largest, std::abs(x));
          oracle::Hadamard(y);
          for (unsigned c = 0; c < 256; ++c) {
            const float ours = oracle::RoundHalf(y[c]);
            const float fake = oracle::HalfToFloat(
                (key ? kfake : vfake)[128 * 256 + t * 256 + c]);
            const float in =
                oracle::HalfToFloat((key ? kpair : vpair)[t * 256 + c]);
            // In FP16 steps of the row's largest rotated value.
            max_step = std::max<double>(
                max_step,
                std::abs(ours - fake) / std::max(largest * 0x1p-10F, 0x1p-24F));
            const double e = static_cast<double>(ours) - in;
            (key ? err_k : err_v) += e * e;
            (key ? ref_k : ref_v) += static_cast<double>(in) * in;
          }
        }
      // Rounding the rotated values to FP16 first (the oracle) moves the
      // result by about one FP16 step of the row's largest rotated value.
      CHECK(max_step < 4.0);
    }
    const double rel_k = std::sqrt(err_k / ref_k),
                 rel_v = std::sqrt(err_v / ref_v);
    std::printf("%s round trip: relative RMS error K %.4f, V %.4f\n",
                std::string(KvTypeName(type)).c_str(), rel_k, rel_v);
    // Random Gaussian rows (no structure to balance away): 6-bit codes keep
    // about 2 %, 4-bit about 10 %, 2-bit values about half (asymmetric RTN
    // over 4 levels: step / sqrt(12) of a 2-sigma step).
    CHECK(rel_k < (f.key_bits == 6 ? 0.03 : 0.12));
    CHECK(rel_v < (f.value_bits == 2 ? 0.6 : f.value_bits == 4 ? 0.12 : 0.03));
  }
}

}  // namespace

int main() {
  Geometry();
  Passes();
  PlaneRows();
  Layout();
  Options();
  RoundTrip();
  if (g_failures != 0) {
    std::fprintf(stderr, "inkling2 kvarn test: %d failures\n", g_failures);
    return 1;
  }
  std::puts("inkling2 kvarn test: OK");
  return 0;
}
