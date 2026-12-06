#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "src/kernels/rocm/kv/record_codes.hpp"
#include "tests/support/kv_reference.hpp"

namespace gufo::testing::kv {

// Independent bitstream encoder for a CPU oracle tile. Keys are [channel,
// token], values [token, channel]. Six-bit rows have a separate high plane.
inline void PackTile(const kvarn::QuantizedTile& q, bool key, unsigned bits,
                     hip::KvarnValueOrder order,
                     const hip::KvarnRecordLayout& layout,
                     std::uint8_t* record) {
  const unsigned width = key ? q.scale.size() : q.column.size();
  const unsigned tokens = key ? q.column.size() : q.scale.size();
  const bool token_major = key || order == hip::KvarnValueOrder::kTokenMajor;
  const unsigned row_length = token_major ? width : tokens;
  auto* data = record + (key ? layout.k_codes : layout.v_codes);
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned c = 0; c < width; ++c) {
      const unsigned code = q.codes[key ? c * tokens + t : t * width + c];
      auto* row = data + (token_major ? t : c) * row_length * bits / 8;
      const unsigned col = token_major ? c : t;
      if (bits == 8) {
        row[col] = code;
        continue;
      }
      const unsigned low = bits == 2 ? 2 : 4, per = 32 / low;
      const unsigned slot = col % per;
      const unsigned bit =
          (col / per) * 32 + low * ((slot % 2) * (per / 2) + slot / 2);
      row[bit / 8] |= (code & ((1U << low) - 1U)) << (bit % 8);
      if (bits == 6)
        row[row_length / 2 + col / 4] |= (code >> 4) << ((col % 4) * 2);
    }
  const auto copy = [&](std::size_t offset, const auto& values) {
    std::memcpy(record + offset, values.data(), 2 * values.size());
  };
  copy(key ? layout.k_scale : layout.v_scale, q.scale);
  copy(key ? layout.k_zero : layout.v_zero, q.zero);
  copy(key ? layout.k_column : layout.v_column, q.column);
}
}  // namespace gufo::testing::kv
