// Host KVarN encoder of one Inkling record (a KV-head pair of one group) for
// the tests: the rotation as the store does it (FP16 rows, normalised
// 256-point Hadamard, one FP16 rounding), the CPU oracle's quantizer
// (tests/support/kvarn_fake_quant.hpp) and the packing of
// kvarn_detail::KvarnQuantizeTile (the layout qwen_attention_kvarn_ops_test
// unpacks). kvarn_test.cpp checks it against the element readers;
// kvarn_ops_test.cpp checks the GPU quantizer against it.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "tests/support/kv_record.hpp"
#include "tests/support/kvarn_fake_quant.hpp"

namespace gufo::models::inkling2::testing {

namespace oracle = ::gufo::testing::kvarn;

// Use the public record reader for operator results. The CPU oracle stores
// unpacked per-axis codes and reconstructs the reference independently.
inline float Read(const std::uint8_t* record, const KvarnFormat& f, bool key,
                  unsigned t, unsigned c) {
  using enum hip::KvarnValueOrder;
  const auto read = [&]<int K, int V, hip::KvarnValueOrder Order>() {
    hip::attention::PagedPairRecords<K, V, Order> reader{};
    return key ? reader.template Read<true>(record, t, c)
               : reader.template Read<false>(record, t, c);
  };
  if (f.order == kTokenMajor)
    return read.template operator()<6, 6, kTokenMajor>();
  if (f.value_bits == 2)
    return read.template operator()<4, 2, kChannelMajor>();
  return read.template operator()<4, 4, kChannelMajor>();
}
/// The rotated FP16 tile of one pair: token t's channels 256 pair .. of the
/// FP16 rows `rows(t)` (1,024 f16), times H / 16, rounded to FP16. Key tiles
/// are [channel][token], value tiles [token][channel].
template<typename Rows>
std::vector<float> RotatedTile(const Rows& rows, unsigned pair, bool key) {
  std::vector<float> tile(256 * 128);
  std::vector<float> y(256);
  for (unsigned t = 0; t < 128; ++t) {
    const std::uint16_t* row = rows(t);
    for (unsigned c = 0; c < 256; ++c)
      y[c] = oracle::HalfToFloat(row[pair * 256 + c]);
    oracle::Hadamard(y);
    for (unsigned c = 0; c < 256; ++c) {
      const float h = oracle::RoundHalf(y[c]);
      if (key)
        tile[c * 128 + t] = h;
      else
        tile[t * 256 + c] = h;
    }
  }
  return tile;
}

/// One record (pair `pair`) of a group whose token t's K and V rows are
/// `k(t)` and `v(t)`; the oracle tiles too when asked.
template<typename KeyRows, typename ValueRows>
std::vector<std::uint8_t> EncodeRecord(
    const KvarnFormat& f, const KeyRows& k, const ValueRows& v, unsigned pair,
    oracle::QuantizedTile* key_tile = nullptr,
    oracle::QuantizedTile* value_tile = nullptr) {
  const auto r = hip::KvarnRecord(f.value_bits, f.order, f.key_bits);
  std::vector<std::uint8_t> record(r.bytes, 0);
  auto kt = RotatedTile(k, pair, true);
  auto vt = RotatedTile(v, pair, false);
  const auto kq = oracle::QuantizeTileCodes(kt, 256, 128, f.key_bits, true, 8);
  const auto vq =
      oracle::QuantizeTileCodes(vt, 128, 256, f.value_bits, true, 8);
  ::gufo::testing::kv::PackTile(kq, true, f.key_bits, f.order, r,
                                record.data());
  ::gufo::testing::kv::PackTile(vq, false, f.value_bits, f.order, r,
                                record.data());
  if (key_tile != nullptr)
    *key_tile = kq;
  if (value_tile != nullptr)
    *value_tile = vq;
  return record;
}

/// Token t of a record back in the pair's original frame as the prefill pack
/// does it: float dequantization, H / 16, one FP16 rounding; 256 values.
inline std::vector<std::uint16_t> DecodeToken(const std::uint8_t* record,
                                              const KvarnFormat& f, unsigned t,
                                              bool key) {
  std::vector<float> y(256);
  for (unsigned c = 0; c < 256; ++c)
    y[c] = Read(record, f, key, t, c);
  oracle::Hadamard(y);
  std::vector<std::uint16_t> out(256);
  for (unsigned c = 0; c < 256; ++c)
    out[c] = oracle::FloatToHalf(y[c]);
  return out;
}

}  // namespace gufo::models::inkling2::testing
