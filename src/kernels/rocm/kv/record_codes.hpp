#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#define GUFO_KV_INLINE __host__ __device__ __forceinline__
#else
#define GUFO_KV_INLINE inline
#endif

#include "src/kernels/rocm/kv/kv_value.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"

namespace gufo::hip::attention {

template<int Bits>
GUFO_KV_INLINE float TokenCode(unsigned i, std::uint64_t bytes,
                               std::uint32_t low, std::uint32_t high) {
  if constexpr (Bits == 8)
    return (bytes >> (8 * i)) & 255U;
  const unsigned nibble = (i % 2) * 4 + i / 2;
  return ((low >> (4 * nibble)) & 15U) | (((high >> (2 * i)) & 3U) << 4);
}

template<int KeyBits, int ValueBits, KvarnValueOrder Order,
         unsigned Width = KvarnTileWidth(8)>
struct PagedPairRecords {
  static_assert(KvarnSupportsHeadDim(Width));
  static_assert(KeyBits == 4 || KeyBits == 6 || KeyBits == 8);
  static_assert(Order == KvarnValueOrder::kChannelMajor
                    ? (ValueBits == 2 || ValueBits == 4)
                    : (ValueBits == 4 || ValueBits == 6 || ValueBits == 8));
  std::size_t groups_per_page, group_stride, page_stride;
  static constexpr auto layout = KvarnRecord(ValueBits, Order, KeyBits, Width);
  template<class Byte>
  GUFO_KV_INLINE Byte* At(Byte* base, unsigned group, unsigned pair) const {
    return base + (group / groups_per_page) * page_stride +
           (group % groups_per_page) * group_stride + pair * layout.bytes;
  }
  template<class T>
  GUFO_KV_INLINE static T Load(const std::uint8_t* base, unsigned index) {
    T value;
    __builtin_memcpy(&value, base + index * sizeof(T), sizeof(T));
    return value;
  }
  template<bool Key>
  GUFO_KV_INLINE float Read(const std::uint8_t* record, unsigned token,
                            unsigned channel) const {
    constexpr int bits = Key ? KeyBits : ValueBits;
    const auto* codes = record + (Key ? layout.k_codes : layout.v_codes);
    float code;
    if constexpr (Key || Order == KvarnValueOrder::kTokenMajor) {
      const auto* row = codes + token * (Width * bits / 8);
      if constexpr (bits == 8) {
        code = row[channel];
      } else {
        const unsigned index = channel / 8;
        const unsigned low = Load<unsigned>(row, index);
        unsigned high = 0;
        if constexpr (bits == 6)
          high = Load<std::uint16_t>(row + Width / 2, index);
        code = TokenCode<bits>(channel % 8, 0, low, high);
      }
    } else {
      constexpr unsigned per = 32 / bits;
      const unsigned slot = token % per;
      const unsigned shift = (slot % 2) * (per / 2) + slot / 2;
      const unsigned word = Load<unsigned>(
          codes + std::size_t(channel) * layout.v_row_bytes, token / per);
      code = (word >> (bits * shift)) & ((1U << bits) - 1);
    }
    const unsigned scale_index = Key ? channel : token,
                   column_index = Key ? token : channel;
    const float scale = float(Load<_Float16>(
        record + (Key ? layout.k_scale : layout.v_scale), scale_index));
    const float zero = float(Load<_Float16>(
        record + (Key ? layout.k_zero : layout.v_zero), scale_index));
    const float column = float(Load<_Float16>(
        record + (Key ? layout.k_column : layout.v_column), column_index));
    return ReadKv<KvFormat::kKvarn>(code, scale, zero, column);
  }
};
}  // namespace gufo::hip::attention

#undef GUFO_KV_INLINE
