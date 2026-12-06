#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/kernels/rocm/moe/group_types.hpp"
namespace gufo::hip::moe {
struct BucketOutput {
  Bucket* tiles{};
  int *expert{}, *first{}, *count{};
  unsigned* size{};
  unsigned capacity{};
};
/// Without a chunk workspace the slots are stable unless cursors[experts]
/// is supplied for a linear-time unordered scatter.
hipError_t BuildBuckets(const int* ids, unsigned assignments, unsigned experts,
                        unsigned tile_rows, unsigned* offsets, int* slots,
                        BucketOutput tiles, hipStream_t stream,
                        int* inverse = nullptr, void* workspace = nullptr,
                        std::size_t bytes = 0, bool hot_tiles = false,
                        unsigned used = 1, int* tokens = nullptr,
                        const float* weights = nullptr,
                        float* packed_weights = nullptr,
                        int* cursors = nullptr);
std::size_t BucketChunkBytes(unsigned assignments, unsigned experts);
hipError_t GroupCompact(const int* ids, unsigned pairs, unsigned experts,
                        int* slots, BucketOutput tiles, hipStream_t stream);
hipError_t CountRows(const int* ids, unsigned* counts, unsigned tokens,
                     unsigned experts, unsigned used, hipStream_t stream,
                     unsigned stride = 0);
hipError_t GroupRows(const int* ids, int* source, int* destination,
                     int* offsets, unsigned tokens, unsigned experts,
                     unsigned used, unsigned ids_stride, unsigned source_stride,
                     unsigned alignment, hipStream_t stream);
hipError_t GroupCountedRows(const int* ids, const unsigned* counts,
                            int* cursors, int* source, int* destination,
                            int* offsets, unsigned tokens, unsigned experts,
                            unsigned used, unsigned alignment,
                            hipStream_t stream);
hipError_t BuildRouteTiles(const int* ids, unsigned assignments,
                           RouteTile* tiles, unsigned* count, unsigned experts,
                           unsigned tile_rows, hipStream_t stream);
hipError_t PrepareGrouping();
}  // namespace gufo::hip::moe
