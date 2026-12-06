#pragma once
#include <hip/hip_fp16.h>

#include <span>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"
namespace gufo::hip {
/// Device view of one sequence's KVarN attention KV (kvarn_layout.hpp). The
/// FP16 plane holds K and V rows, already rotated, as
/// [layer][kKvarnFp16Tokens][kv head][head_dim] (KvarnFp16Row); the record
/// plane is the pool's, its groups found through the block table.
struct KvarnKvView {
  int value_bits{0};
  unsigned kv_heads{};
  unsigned head_dim{KvarnTileWidth(8)};
  std::uint8_t* records{nullptr};
  std::size_t records_layer_pitch{0};
  const std::uint32_t* blocks{nullptr};
  void* k_rows{nullptr};
  void* v_rows{nullptr};
  /// One zeroed arrival counter per KV head: a decode step's last block
  /// combines its splits (and leaves the counter zeroed).
  unsigned* counters{nullptr};
};

/// Rotates the K and V rows of `rows` consecutive positions ([row][kv
/// head][head_dim] floats; K already normed and roped) by the normalized
/// Hadamard and stores them as FP16 in the sink or tail ring of `layer`.
/// Positions start at `*d_pos` when it is given (graph capture), else at
/// `start_pos`. Each row is rounded to FP16 before the rotation, as the
/// FP16 cache stores it, and the rotated row once more.
void LaunchKvarnWriteRows(const float* k, const float* v, const KvarnKvView& kv,
                          std::uint32_t layer, const std::uint32_t* d_pos,
                          std::uint32_t start_pos, std::uint32_t rows,
                          hipStream_t stream);

/// Quantizes groups [first_group, first_group + groups) of layers
/// [first_layer, first_layer + layers) from the FP16 tail ring into the
/// record plane. first_group >= 1 (group 0 is the sink) and the ring must
/// still hold every row of those groups.
void LaunchKvarnFlush(const KvarnKvView& kv, std::uint32_t layers,
                      std::uint32_t first_group, std::uint32_t groups,
                      hipStream_t stream, std::uint32_t first_layer = 0);

}  // namespace gufo::hip
namespace gufo::hip::kv {
struct PackArgs {
  unsigned kv_heads;
  const std::uint8_t* records;  // this layer's record plane
  const std::uint32_t* blocks;
  const __half* k_rows;  // this layer's FP16 plane, rotated
  const __half* v_rows;
  const float* k{};  // the chunk's rows [row][kv][head_dim]
  const float* v{};
  __half* packed_k{};
  __half* packed_v{};
  unsigned start{}, length{}, groups{}, first_head{};
};

void PackRecords(PackArgs args, unsigned heads, unsigned width, int bits,
                 hipStream_t stream);
void StoreChunk(const float* k, const float* v, const KvarnKvView& view,
                unsigned layer, unsigned start, unsigned rows,
                const KvarnPrefillPlan& plan, std::span<std::uint16_t> staging,
                hipStream_t stream);
}  // namespace gufo::hip::kv
