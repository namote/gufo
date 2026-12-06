#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/kv/kvarn_shape.hpp"
namespace gufo::hip::kv {
// Entries for the resident KV precision. Both accept nonempty row/group
// ranges; group zero belongs to the unquantized sink.
struct KvarnQuantizers {
  void (*boundary)(const __half*, const __half*, std::uint8_t*,
                   const std::uint32_t*, std::uint32_t, const std::uint32_t*,
                   std::uint32_t, hipStream_t);
  void (*groups)(const __half*, const __half*, std::size_t, std::uint8_t*,
                 std::size_t, const std::uint32_t*, std::uint32_t,
                 std::uint32_t, std::uint32_t, std::uint32_t, hipStream_t,
                 std::uint32_t);
};

KvarnQuantizers ResolveKvarnQuantizers(int bits, unsigned width);

/// The in-pass group flush of one layer: when the pass of `n_tokens` rows at
/// *start_pos ends a group (hip::PlanKvarnPass boundary), quantizes it from
/// the ring into its record; otherwise does nothing. Reads the position on
/// the device, so a captured decode graph replays it at any position.
void KvarnQuantizePassBoundary(
    const __half* k_fp16, const __half* v_fp16, std::uint8_t* records,
    const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
    const std::uint32_t* start_pos, std::uint32_t n_tokens, hipStream_t stream,
    int bits = 4, unsigned width = KvarnTileWidth(8));

/// Quantizes groups [first_group, first_group + groups) of `layers` layers
/// from the rotated FP16 tail ring (`fp16_layer_elements` halves per layer
/// and K or V) into KVarN k4v4 records with token-major values
/// (hip::KvarnRecord(4, kTokenMajor)), plane row kv_blocks[g / 2] * 2 + g % 2
/// of `records` (`records_layer_pitch` bytes per layer; group g itself when
/// kv_blocks is null). first_group >= 1; the ring must hold every row.
void KvarnQuantizeGroups(const __half* k_rows, const __half* v_rows,
                         std::size_t fp16_layer_elements, std::uint8_t* records,
                         std::size_t records_layer_pitch,
                         const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
                         std::uint32_t layers, std::uint32_t first_group,
                         std::uint32_t groups, hipStream_t stream,
                         std::uint32_t staging_first = ~0U, int bits = 4,
                         unsigned width = KvarnTileWidth(8));

hipError_t PrepareQuantizer();
}  // namespace gufo::hip::kv
