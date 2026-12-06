#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace gufo::families::decoder {
template<class T>
constexpr T* RowOffset(T* base, std::size_t first, std::size_t stride) {
  return base ? base + first * stride : nullptr;
}

struct ExpertOperands {
  const float* input;
  const std::int32_t* ids;
  const float* weights;
  float* combined;
  float* routed;
  ExpertOperands Rows(std::size_t first, unsigned width, unsigned used) const {
    const auto pair = first * used;
    return {RowOffset(input, first, width), RowOffset(ids, first, used),
            RowOffset(weights, first, used), RowOffset(combined, first, width),
            RowOffset(routed, pair, width)};
  }
};

// A packed gate can have a different row stride from Q. KV cache addresses
// belong to the session and do not advance with this activation slice.
struct AttentionOperands {
  float *q{}, *k{}, *v{}, *gate{}, *out{};
  AttentionOperands Rows(std::size_t first, std::size_t q_width,
                         std::size_t kv_width, std::size_t gate_stride) const {
    return {RowOffset(q, first, q_width), RowOffset(k, first, kv_width),
            RowOffset(v, first, kv_width), RowOffset(gate, first, gate_stride),
            RowOffset(out, first, q_width)};
  }
};

struct ColumnPair {
  unsigned first_stride, second_stride, second_offset;
  static ColumnPair Packed(unsigned stride, unsigned first_width) {
    return {stride, stride, first_width};
  }
  static ColumnPair Separate(unsigned first_width, unsigned second_width) {
    return {first_width, second_width, 0};
  }
  float* Second(float* base) const { return RowOffset(base, 1, second_offset); }
};

// The two resident slots can alias in a packed projection. Bind their
// offsets and row strides once for both serial and multi-session recurrence.
template<class Storage>
struct RecurrentInputs {
  float* Storage::* first{};
  float* Storage::* second{};
  ColumnPair columns{};
  static RecurrentInputs Select(bool stacked, float* Storage::* packed,
                                float* Storage::* qkv, float* Storage::* gate,
                                unsigned stride, unsigned channels,
                                unsigned values) {
    if (stacked)
      return {packed, packed, ColumnPair::Packed(stride, channels)};
    return {qkv, gate, ColumnPair::Separate(channels, values)};
  }
  auto Bind(const Storage& s) const {
    return std::pair{s.*first, columns.Second(s.*second)};
  }
};

struct HeadOperands {
  float* values;
  const float* scale;
  unsigned heads;
};
struct QkOperands {
  HeadOperands query, key;
  template<bool Key>
  HeadOperands Head() const {
    return Key ? key : query;
  }
};

// The projection and its add-term consume the same resident output view.
// Independent K/V and control widths must survive grouped and split kernels.
struct ProjectionColumn {
  float* y;
  std::size_t stride;
};
enum class ColumnGroup { Qkv, Recurrent, GateUp };
struct MixerOperands {
  float *qkv, *k, *v, *z, *alpha, *beta, *gate, *up;
  unsigned query, kv, channels, value, rank, intermediate;

  template<ColumnGroup group, class Apply>
  void Visit(Apply apply) const {
    if constexpr (group == ColumnGroup::Qkv) {
      const ProjectionColumn cols[]{{qkv, 2 * query}, {k, kv}, {v, kv}};
      apply(cols);
    } else if constexpr (group == ColumnGroup::Recurrent) {
      const ProjectionColumn cols[]{
          {qkv, channels}, {z, value}, {alpha, rank}, {beta, rank}};
      apply(cols);
    } else {
      const ProjectionColumn cols[]{{gate, intermediate}, {up, intermediate}};
      apply(cols);
    }
  }
};
}  // namespace gufo::families::decoder
