#pragma once
#include "src/kernels/rocm/kv/block_address.hpp"
#include "src/kernels/rocm/kv/group_writer.hpp"

namespace gufo::hip::kv {

struct BlockGroups {
  static constexpr bool rotate = false;
  const __half *k, *v;
  std::uint8_t* records;
  const std::uint32_t* blocks;
  std::size_t layer_elements, layer_bytes, record_bytes;
  unsigned heads, width, first_group, staging_first, ring;
  // Boundary graph nodes read the pass start at replay. Ordinary flush
  // launches supply first_group and a null start.
  const unsigned* start{};
  unsigned tokens{};

  __device__ QuantizeSource operator()(unsigned head, unsigned job,
                                       unsigned layer, bool key) const {
    unsigned group = first_group + job;
    if (start) {
      const unsigned pos = *start;
      const unsigned end =
          (pos + tokens - 1) / kKvarnGroupTokens * kKvarnGroupTokens;
      if (end <= pos || end <= kKvarnSinkTokens)
        return {};
      group = end / kKvarnGroupTokens - 1;
    }
    const unsigned pos = group * kKvarnGroupTokens;
    const std::size_t row =
        staging_first != ~0U ? pos - staging_first : KvarnFp16Row(pos, ring);
    const auto page_row = RecordRow(blocks, group);
    const std::size_t stride = std::size_t{heads} * width;
    return {
        (key ? k : v) + layer * layer_elements + row * stride + head * width,
        stride,
        records + layer * layer_bytes +
            (page_row * heads + head) * record_bytes,
        nullptr};
  }
};
}  // namespace gufo::hip::kv
