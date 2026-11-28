// Element access to one KVarN record (src/core/hip/kvarn_layout.hpp), as
// kvarn_detail::KvarnQuantizeTile packs it, for the Inkling KVarN kernels
// (hip/kvarn.hip) and their CPU tests: the same functions on both sides.
//
//   K codes  token-major: token t, channel c in 32-bit word
//            t * (256 * kbits / 32) + c / 8, nibble j / 2 (j = c % 8 even) or
//            4 + j / 2 (odd); 6-bit keys add a 16-bit plane after the 128
//            nibble bytes of the token, 2 bits per channel 8l + j at bit 2j.
//   V codes  channel-major (2 or 4 bits): channel c, token t in word
//            c * (128 * vbits / 32) + t / (32 / vbits), crumb or nibble of
//            u = t % (32 / vbits) as for K; token-major: the K packing.
//   value    K: (code * kscale[c] + kzero[c]) * kcolumn[t];
//            V: (code * vscale[t] + vzero[t]) * vcolumn[c], FP16 scales,
//            float arithmetic in this order (the rotated frame).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "src/core/hip/kvarn_layout.hpp"

#if defined(__HIPCC__) || defined(__HIP__)
#define INKLING2_KVARN_HD __host__ __device__
#else
#define INKLING2_KVARN_HD
#endif

namespace gufo::models::inkling2::kvarn {

INKLING2_KVARN_HD inline float Half(const std::uint8_t* at) {
  std::uint16_t bits;
  std::memcpy(&bits, at, sizeof bits);
  _Float16 h;
  std::memcpy(&h, &bits, sizeof h);
  return static_cast<float>(h);
}

INKLING2_KVARN_HD inline std::uint32_t Word(const std::uint8_t* at) {
  std::uint32_t w;
  std::memcpy(&w, at, sizeof w);
  return w;
}

/// Nibble index of element j (0..7) of a word: c + 2i in nibble i, c + 2i + 1
/// in nibble i + 4.
INKLING2_KVARN_HD constexpr unsigned NibbleOf(unsigned j) {
  return (j % 2 == 0) ? j / 2 : 4 + j / 2;
}

/// A code of the K packing (token-major, 4 or 6 bits): token t, channel c of
/// codes starting at `codes`.
INKLING2_KVARN_HD inline unsigned TokenMajorCode(const std::uint8_t* codes,
                                                 unsigned t, unsigned c,
                                                 int bits) {
  const std::size_t row = std::size_t{t} * hip::kKvarnHeadDim * bits / 8;
  const unsigned word = Word(codes + row + (c / 8) * 4);
  unsigned code = (word >> (4 * NibbleOf(c % 8))) & 15U;
  if (bits == 6) {
    std::uint16_t high;
    std::memcpy(&high, codes + row + hip::kKvarnHeadDim / 2 + (c / 8) * 2,
                sizeof high);
    code |= ((high >> (2 * (c % 8))) & 3U) << 4;
  }
  return code;
}

/// The codes of channels 8l..8l+7 of token t in the K packing (one word and,
/// for 6 bits, one half-word): what a kernel reads per lane.
INKLING2_KVARN_HD inline void TokenMajorCodes8(const std::uint8_t* codes,
                                               unsigned t, unsigned l, int bits,
                                               unsigned (&out)[8]) {
  const std::size_t row = std::size_t{t} * hip::kKvarnHeadDim * bits / 8;
  const unsigned word = Word(codes + row + l * 4);
  unsigned high = 0;
  if (bits == 6) {
    std::uint16_t h;
    std::memcpy(&h, codes + row + hip::kKvarnHeadDim / 2 + l * 2, sizeof h);
    high = h;
  }
  for (unsigned j = 0; j < 8; ++j)
    out[j] = ((word >> (4 * NibbleOf(j))) & 15U) |
             (bits == 6 ? ((high >> (2 * j)) & 3U) << 4 : 0U);
}

/// The value codes of tokens 16i..16i+15 of channel c.
INKLING2_KVARN_HD inline void ValueCodes16(const std::uint8_t* record,
                                           const hip::KvarnRecordLayout& r,
                                           unsigned c, unsigned i,
                                           int value_bits,
                                           hip::KvarnValueOrder order,
                                           unsigned (&out)[16]) {
  if (order == hip::KvarnValueOrder::kTokenMajor) {
    for (unsigned k = 0; k < 16; ++k)
      out[k] = TokenMajorCode(record + r.v_codes, 16 * i + k, c, value_bits);
    return;
  }
  const std::uint8_t* codes = record + r.v_codes;
  if (value_bits == 2) {
    // One word holds 16 tokens: token 2u in crumb u, 2u + 1 in crumb u + 8.
    const unsigned word = Word(codes + (std::size_t{c} * 8 + i) * 4);
    for (unsigned k = 0; k < 16; ++k) {
      const unsigned crumb = (k % 2 == 0) ? k / 2 : 8 + k / 2;
      out[k] = (word >> (2 * crumb)) & 3U;
    }
    return;
  }
  for (unsigned half = 0; half < 2; ++half) {
    const unsigned word =
        Word(codes + (std::size_t{c} * 16 + 2 * i + half) * 4);
    for (unsigned k = 0; k < 8; ++k)
      out[8 * half + k] = (word >> (4 * NibbleOf(k))) & 15U;
  }
}

INKLING2_KVARN_HD inline unsigned KeyCode(const std::uint8_t* record,
                                          const hip::KvarnRecordLayout& r,
                                          unsigned t, unsigned c,
                                          int key_bits) {
  return TokenMajorCode(record + r.k_codes, t, c, key_bits);
}

INKLING2_KVARN_HD inline unsigned ValueCode(const std::uint8_t* record,
                                            const hip::KvarnRecordLayout& r,
                                            unsigned t, unsigned c,
                                            int value_bits,
                                            hip::KvarnValueOrder order) {
  if (order == hip::KvarnValueOrder::kTokenMajor)
    return TokenMajorCode(record + r.v_codes, t, c, value_bits);
  const std::uint8_t* codes = record + r.v_codes;
  if (value_bits == 2) {
    const unsigned u = t % 16;
    const unsigned crumb = (u % 2 == 0) ? u / 2 : 8 + u / 2;
    return (Word(codes + (std::size_t{c} * 8 + t / 16) * 4) >> (2 * crumb)) &
           3U;
  }
  const unsigned u = t % 8;
  return (Word(codes + (std::size_t{c} * 16 + t / 8) * 4) >>
          (4 * NibbleOf(u))) &
         15U;
}

/// Dequantized K at token t (0..127), channel c (0..255), rotated frame.
INKLING2_KVARN_HD inline float KeyValue(const std::uint8_t* record,
                                        const hip::KvarnRecordLayout& r,
                                        unsigned t, unsigned c, int key_bits) {
  const float code = static_cast<float>(KeyCode(record, r, t, c, key_bits));
  return (code * Half(record + r.k_scale + 2 * c) +
          Half(record + r.k_zero + 2 * c)) *
         Half(record + r.k_column + 2 * t);
}

/// Dequantized V at token t, channel c, rotated frame.
INKLING2_KVARN_HD inline float ValueValue(const std::uint8_t* record,
                                          const hip::KvarnRecordLayout& r,
                                          unsigned t, unsigned c,
                                          int value_bits,
                                          hip::KvarnValueOrder order) {
  const float code =
      static_cast<float>(ValueCode(record, r, t, c, value_bits, order));
  return (code * Half(record + r.v_scale + 2 * t) +
          Half(record + r.v_zero + 2 * t)) *
         Half(record + r.v_column + 2 * c);
}

}  // namespace gufo::models::inkling2::kvarn
