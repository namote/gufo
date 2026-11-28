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

#include "src/core/hip/kvarn_layout.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/kvarn_record.hpp"
#include "tests/support/kvarn_fake_quant.hpp"

namespace gufo::models::inkling2::testing {

namespace oracle = ::gufo::testing::kvarn;

/// Packs an oracle key tile ([256 channels][128 tokens]) into a record.
inline void PackKey(const oracle::QuantizedTile& q, int bits,
                    const hip::KvarnRecordLayout& r, std::uint8_t* record) {
  for (unsigned t = 0; t < 128; ++t) {
    std::uint8_t* row = record + r.k_codes + std::size_t{t} * 256 * bits / 8;
    for (unsigned l = 0; l < 32; ++l) {
      std::uint32_t word = 0;
      std::uint16_t high = 0;
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned code = q.codes[(8 * l + j) * 128 + t];
        word |= (code & 15U) << (4 * kvarn::NibbleOf(j));
        high |= static_cast<std::uint16_t>((code >> 4) << (2 * j));
      }
      std::memcpy(row + 4 * l, &word, 4);
      if (bits == 6)
        std::memcpy(row + 128 + 2 * l, &high, 2);
    }
  }
  std::memcpy(record + r.k_scale, q.scale.data(), 512);
  std::memcpy(record + r.k_zero, q.zero.data(), 512);
  std::memcpy(record + r.k_column, q.column.data(), 256);
}

/// Packs an oracle value tile ([128 tokens][256 channels]) into a record.
inline void PackValue(const oracle::QuantizedTile& q, int bits,
                      hip::KvarnValueOrder order,
                      const hip::KvarnRecordLayout& r, std::uint8_t* record) {
  std::uint8_t* codes = record + r.v_codes;
  if (order == hip::KvarnValueOrder::kTokenMajor) {
    for (unsigned t = 0; t < 128; ++t) {
      std::uint8_t* row = codes + std::size_t{t} * 256 * bits / 8;
      for (unsigned l = 0; l < 32; ++l) {
        std::uint32_t word = 0;
        std::uint16_t high = 0;
        for (unsigned j = 0; j < 8; ++j) {
          const unsigned code = q.codes[t * 256 + 8 * l + j];
          word |= (code & 15U) << (4 * kvarn::NibbleOf(j));
          high |= static_cast<std::uint16_t>((code >> 4) << (2 * j));
        }
        std::memcpy(row + 4 * l, &word, 4);
        if (bits == 6)
          std::memcpy(row + 128 + 2 * l, &high, 2);
      }
    }
  } else {
    std::vector<std::uint32_t> words(256 * 128 * bits / 32, 0);
    for (unsigned t = 0; t < 128; ++t)
      for (unsigned c = 0; c < 256; ++c) {
        const unsigned code = q.codes[t * 256 + c];
        if (bits == 2) {
          const unsigned u = t % 16, crumb = (u % 2 == 0) ? u / 2 : 8 + u / 2;
          words[c * 8 + t / 16] |= code << (2 * crumb);
        } else {
          words[c * 16 + t / 8] |= code << (4 * kvarn::NibbleOf(t % 8));
        }
      }
    std::memcpy(codes, words.data(), words.size() * 4);
  }
  std::memcpy(record + r.v_scale, q.scale.data(), 256);
  std::memcpy(record + r.v_zero, q.zero.data(), 256);
  std::memcpy(record + r.v_column, q.column.data(), 512);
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
  PackKey(kq, f.key_bits, r, record.data());
  PackValue(vq, f.value_bits, f.order, r, record.data());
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
  const auto r = hip::KvarnRecord(f.value_bits, f.order, f.key_bits);
  std::vector<float> y(256);
  for (unsigned c = 0; c < 256; ++c)
    y[c] = key ? kvarn::KeyValue(record, r, t, c, f.key_bits)
               : kvarn::ValueValue(record, r, t, c, f.value_bits, f.order);
  oracle::Hadamard(y);
  std::vector<std::uint16_t> out(256);
  for (unsigned c = 0; c < 256; ++c)
    out[c] = oracle::FloatToHalf(y[c]);
  return out;
}

}  // namespace gufo::models::inkling2::testing
