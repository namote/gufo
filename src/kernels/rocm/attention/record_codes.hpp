#pragma once

#include <cstdint>

#include "src/core/hip/kvarn_layout.hpp"
#include "src/kernels/rocm/attention/kv_value.hpp"

namespace gufo::hip::attention {

template<int Bits>
__device__ float TokenCode(unsigned i, std::uint64_t bytes, std::uint32_t low,
                           std::uint32_t high) {
  if constexpr (Bits == 8)
    return (bytes >> (8 * i)) & 255U;
  const unsigned nibble = (i % 2) * 4 + i / 2;
  return ((low >> (4 * nibble)) & 15U) | (((high >> (2 * i)) & 3U) << 4);
}

template<int KeyBits, int ValueBits, KvarnValueOrder Order>
struct PagedPairRecords {
  static_assert(KeyBits == 4 || KeyBits == 6 || KeyBits == 8);
  static_assert(Order == KvarnValueOrder::kChannelMajor
                    ? (ValueBits == 2 || ValueBits == 4)
                    : (ValueBits == 4 || ValueBits == 6 || ValueBits == 8));
  size_t groups_per_page, group_stride, page_stride;
  static constexpr auto layout = KvarnRecord(ValueBits, Order, KeyBits);
  __device__ const std::uint8_t* At(const std::uint8_t* base, unsigned group,
                                    unsigned pair) const {
    return base + (group / groups_per_page) * page_stride +
           (group % groups_per_page) * group_stride + pair * layout.bytes;
  }
  template<bool Key>
  __device__ float Read(const std::uint8_t* record, unsigned token,
                        unsigned channel) const {
    constexpr int bits = Key ? KeyBits : ValueBits;
    const auto* codes = record + (Key ? layout.k_codes : layout.v_codes);
    float code;
    if constexpr (Key || Order == KvarnValueOrder::kTokenMajor) {
      const auto* row = codes + token * (kKvarnHeadDim * bits / 8);
      if constexpr (bits == 8) {
        code = row[channel];
      } else {
        const unsigned index = channel / 8;
        const unsigned low = reinterpret_cast<const unsigned*>(row)[index];
        unsigned high = 0;
        if constexpr (bits == 6)
          high = reinterpret_cast<const std::uint16_t*>(row + kKvarnHeadDim /
                                                                  2)[index];
        code = TokenCode<bits>(channel % 8, 0, low, high);
      }
    } else {
      constexpr unsigned per = 32 / bits;
      const unsigned slot = token % per;
      const unsigned shift = (slot % 2) * (per / 2) + slot / 2;
      const unsigned word = reinterpret_cast<const unsigned*>(
          codes + size_t(channel) * layout.v_row_bytes)[token / per];
      code = (word >> (bits * shift)) & ((1U << bits) - 1);
    }
    const unsigned scale_index = Key ? channel : token,
                   column_index = Key ? token : channel;
    const float scale = float(reinterpret_cast<const _Float16*>(
        record + (Key ? layout.k_scale : layout.v_scale))[scale_index]);
    const float zero = float(reinterpret_cast<const _Float16*>(
        record + (Key ? layout.k_zero : layout.v_zero))[scale_index]);
    const float column = float(reinterpret_cast<const _Float16*>(
        record + (Key ? layout.k_column : layout.v_column))[column_index]);
    return ReadKv<KvFormat::kKvarn>(code, scale, zero, column);
  }
};
}  // namespace gufo::hip::attention
