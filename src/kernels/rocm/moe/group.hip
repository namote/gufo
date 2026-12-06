#include <algorithm>
#include <iterator>
#include <limits>

#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/route_tiles.hpp"
namespace gufo::hip::moe {
namespace {
__global__ void BuildTiles(const std::int32_t* ids, unsigned assignments,
                           RouteTile* tiles, unsigned* count, unsigned experts,
                           unsigned tile_rows) {
  if (assignments <= kWaveTileAssignments) {
    GroupRouteWave(ids, assignments, tiles, count, tile_rows, experts);
    return;
  }
  const unsigned expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= experts)
    return;
  RouteTile tile{};
  tile.expert = expert;
  for (unsigned i = 0; i < assignments; ++i) {
    if (ids[i] != static_cast<int>(expert))
      continue;
    tile.slots[tile.count++] = i;
    if (tile.count == tile_rows) {
      tiles[atomicAdd(count, 1U)] = tile;
      tile.count = 0;
    }
  }
  if (tile.count != 0)
    tiles[atomicAdd(count, 1U)] = tile;
}

// Offsets and destinations are nonnegative int32 indices.
bool BucketsFit(unsigned tokens, unsigned experts, unsigned used,
                unsigned alignment) {
  constexpr uint64_t limit = std::numeric_limits<int>::max();
  const uint64_t pairs = uint64_t(tokens) * used;
  return tokens && experts && used && alignment && pairs <= limit &&
         uint64_t(experts) * (alignment - 1) <= limit - pairs;
}
__global__ void CountAssignments(const int* ids, int* counts, unsigned pairs,
                                 unsigned experts, unsigned used,
                                 unsigned stride) {
  const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < pairs) {
    const unsigned e =
        ids[stride == used ? p : size_t(p / used) * stride + p % used];
    if (e < experts)
      atomicAdd(counts + e, 1);
  }
}
__device__ void WriteBucket(BucketOutput out, unsigned i, Bucket value) {
  if (out.tiles)
    out.tiles[i] = value;
  else {
    out.expert[i] = value.expert;
    out.first[i] = value.first;
    out.count[i] = value.count;
  }
}
__global__ __launch_bounds__(1024) void DescribeBuckets(
    unsigned* offsets, unsigned experts, unsigned tile_rows, unsigned alignment,
    const unsigned* counts, int* cursors, BucketOutput out, bool hot_tiles) {
  // Exclusive scans of rows and buckets per expert, 1024 experts at a time.
  __shared__ unsigned rows_scan[1024], tiles_scan[1024];
  __shared__ unsigned carry_rows, carry_tiles;
  const unsigned tid = threadIdx.x;
  if (tid == 0) {
    carry_rows = 0;
    carry_tiles = 0;
  }
  __syncthreads();
  for (unsigned base = 0; base < experts; base += 1024) {
    const unsigned expert = base + tid;
    const unsigned rows =
        expert < experts ? (counts ? counts[expert] : offsets[expert + 1]) : 0;
    const unsigned size =
        hot_tiles && tile_rows == 64 && rows > 64 ? 128 : tile_rows;
    const unsigned tiles = out.size ? (rows ? 1 + (rows - 1) / size : 0) : 0;
    const unsigned padded = rows ? (1 + (rows - 1) / alignment) * alignment : 0;
    rows_scan[tid] = padded;
    tiles_scan[tid] = tiles;
    __syncthreads();
    // Hillis-Steele inclusive scan (exact integer sums).
    for (unsigned step = 1; step < 1024; step <<= 1) {
      const unsigned r = tid >= step ? rows_scan[tid - step] : 0;
      const unsigned t = tid >= step ? tiles_scan[tid - step] : 0;
      __syncthreads();
      rows_scan[tid] += r;
      tiles_scan[tid] += t;
      __syncthreads();
    }
    const unsigned first = carry_rows + rows_scan[tid] - padded;
    unsigned bucket = carry_tiles + tiles_scan[tid] - tiles;
    if (expert < experts) {
      offsets[expert + 1] = first + padded;
      if (cursors)
        cursors[expert] = 0;
      if (out.size && size == tile_rows)
        for (unsigned row = 0; row < rows; row += tile_rows)
          WriteBucket(out, bucket++,
                      {expert, min(tile_rows, rows - row), first + row});
      else
        for (unsigned t = 0, row = 0; t < tiles; ++t) {
          const unsigned count = (rows - row) / (tiles - t);
          WriteBucket(out, bucket++, {expert, count, first + row});
          row += count;
        }
    }
    __syncthreads();
    if (tid == 1023) {
      carry_rows += rows_scan[1023];
      carry_tiles += tiles_scan[1023];
    }
    __syncthreads();
  }
  if (tid == 0) {
    offsets[0] = 0;
    if (out.size)
      *out.size = carry_tiles;
  }
  for (unsigned i = carry_tiles + tid; i < out.capacity; i += 1024)
    WriteBucket(out, i, {});
}

struct SlotMap {
  int *slots, *inverse, *tokens;
  const float* weights;
  float* packed_weights;
  unsigned used, source_stride;
  __device__ void Store(unsigned packed, unsigned slot) const {
    slots[packed] = slot;
    if (inverse)
      inverse[slot] = packed;
    if (tokens)
      tokens[packed] = slot / used * source_stride;
    if (packed_weights)
      packed_weights[packed] = weights[slot];
  }
};
__global__ void GatherAssignments(const int* ids, const unsigned* offsets,
                                  SlotMap map, unsigned pairs, unsigned used,
                                  unsigned stride) {
  const unsigned e = blockIdx.x, lane = threadIdx.x % 32,
                 wave = threadIdx.x / 32;
  unsigned first = offsets[e];
  const unsigned end = offsets[e + 1];
  if (first == end)
    return;
  __shared__ unsigned counts[8];
  for (unsigned base = 0; base < pairs; base += blockDim.x) {
    const unsigned p = base + threadIdx.x;
    const bool selected =
        p < pairs &&
        ids[stride == used ? p : size_t(p / used) * stride + p % used] ==
            int(e);
    const unsigned mask = __ballot(selected);
    if (lane == 0)
      counts[wave] = __popc(mask);
    __syncthreads();
    unsigned pos = first + __popc(mask & ((1U << lane) - 1));
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        pos += counts[w];
      first += counts[w];
    }
    if (selected) {
      map.Store(pos, p);
    }
    __syncthreads();
  }
  for (unsigned p = first + threadIdx.x; p < end; p += blockDim.x) {
    map.slots[p] = -1;
    if (map.tokens)
      map.tokens[p] = -1;
  }
}
__global__ void ScatterAssignments(const int* ids, const unsigned* counts,
                                   int* cursors, const unsigned* offsets,
                                   SlotMap map, unsigned pairs,
                                   unsigned experts) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (counts && i < experts) {
    for (unsigned pos = offsets[i] + counts[i]; pos < offsets[i + 1]; ++pos)
      map.tokens[pos] = map.slots[pos] = -1;
  }
  if (i >= pairs)
    return;
  const unsigned e = ids[i];
  if (e >= experts)
    return;
  const int pos = offsets[e] + atomicAdd(cursors + e, 1);
  map.Store(pos, i);
}
// The same buckets and slots in O(assignments) work (counting sort), for a
// caller-supplied scratch of kBucketChunkSlots-slot chunk histograms. Every
// kernel is atomic-free in its results: LDS atomics only count, and each
// slot's place is its expert's offset, the expert's rows in earlier chunks
// and its rank among the chunk's earlier slots, which is the per-expert
// assignment order GatherAssignments emits. The per-expert-scan kernels above
// reread all IDs once per expert (0.08 + 0.26 ms per layer at pp2048).
constexpr unsigned kBucketChunkSlots = 256;
// A 4 KiB histogram preserves residency for the measured 256-slot chunks.
constexpr unsigned kHistogramBytes = 4096;

__global__ __launch_bounds__(256) void CountBucketChunks(
    const std::int32_t* ids, unsigned assignments, unsigned experts,
    unsigned* chunk_counts) {
  extern __shared__ unsigned histogram[];
  for (unsigned e = threadIdx.x; e < experts; e += 256)
    histogram[e] = 0;
  __syncthreads();
  const unsigned slot = blockIdx.x * kBucketChunkSlots + threadIdx.x;
  if (slot < assignments) {
    const int expert = ids[slot];
    if (expert >= 0 && static_cast<unsigned>(expert) < experts)
      atomicAdd(&histogram[expert], 1U);
  }
  __syncthreads();
  for (unsigned e = threadIdx.x; e < experts; e += 256)
    chunk_counts[std::size_t{blockIdx.x} * experts + e] = histogram[e];
}

// Thread per expert: chunk counts become the expert's rows in earlier
// chunks (exclusive), and offsets[expert + 1] its total, as CountBuckets
// leaves it for DescribeBuckets.
__global__ __launch_bounds__(256) void ScanBucketChunks(unsigned* chunk_counts,
                                                        unsigned chunks,
                                                        unsigned experts,
                                                        unsigned* offsets) {
  const unsigned expert = blockIdx.x * 256 + threadIdx.x;
  if (expert >= experts)
    return;
  unsigned total = 0;
  for (unsigned c = 0; c < chunks; ++c) {
    unsigned* count = chunk_counts + std::size_t{c} * experts + expert;
    const unsigned rows = *count;
    *count = total;
    total += rows;
  }
  offsets[expert + 1] = total;
}

__global__ __launch_bounds__(256) void FillBucketChunks(
    const std::int32_t* ids, unsigned assignments, unsigned experts,
    const unsigned* offsets, const unsigned* chunk_counts, SlotMap map) {
  __shared__ int chunk_ids[kBucketChunkSlots];
  const unsigned first = blockIdx.x * kBucketChunkSlots;
  const unsigned slot = first + threadIdx.x;
  chunk_ids[threadIdx.x] = slot < assignments ? ids[slot] : -1;
  __syncthreads();
  const int expert = chunk_ids[threadIdx.x];
  if (slot >= assignments || expert < 0 ||
      static_cast<unsigned>(expert) >= experts)
    return;
  unsigned rank = 0;
  for (unsigned j = 0; j < threadIdx.x; ++j)
    rank += chunk_ids[j] == expert;
  const unsigned packed =
      offsets[expert] +
      chunk_counts[std::size_t{blockIdx.x} * experts + expert] + rank;
  map.Store(packed, slot);
}

__global__ void Compact(const int* ids, unsigned pairs, unsigned experts,
                        int* slots, BucketOutput tiles) {
  extern __shared__ unsigned counts[];
  for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
    counts[e] = 0;
  __syncthreads();
  for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
    const unsigned e = ids[p];
    if (e < experts)
      atomicAdd(counts + e, 1U);
  }
  __syncthreads();
  if (!threadIdx.x) {
    unsigned first = 0, n = 0;
    for (unsigned e = 0; e < experts; ++e) {
      const unsigned rows = counts[e];
      counts[e] = first;
      if (rows)
        WriteBucket(tiles, n++, {e, rows, first});
      first += rows;
    }
    *tiles.size = n;
  }
  __syncthreads();
  for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
    const unsigned e = ids[p];
    if (e < experts)
      slots[atomicAdd(counts + e, 1U)] = p;
  }
}
}  // namespace
hipError_t GroupCompact(const int* ids, unsigned pairs, unsigned experts,
                        int* slots, BucketOutput tiles, hipStream_t stream) {
  if (!experts || !ids || !slots || !tiles.size ||
      (!tiles.tiles && (!tiles.expert || !tiles.first || !tiles.count)) ||
      tiles.capacity < std::min(pairs, experts))
    return hipErrorInvalidValue;
  Compact<<<1, 256, std::size_t{experts} * sizeof(unsigned), stream>>>(
      ids, pairs, experts, slots, tiles);
  return hipGetLastError();
}
hipError_t BuildRouteTiles(const int* ids, unsigned assignments,
                           RouteTile* tiles, unsigned* count, unsigned experts,
                           unsigned tile_rows, hipStream_t stream) {
  if (!experts || !count || (assignments && (!tiles || !ids)) || !tile_rows ||
      tile_rows > std::size(RouteTile{}.slots))
    return hipErrorInvalidValue;
  if (assignments <= kWaveTileAssignments)
    BuildTiles<<<1, 32, 0, stream>>>(ids, assignments, tiles, count, experts,
                                     tile_rows);
  else {
    if (auto status = hipMemsetAsync(count, 0, sizeof(*count), stream);
        status != hipSuccess)
      return status;
    BuildTiles<<<1 + (experts - 1) / 64, 64, 0, stream>>>(
        ids, assignments, tiles, count, experts, tile_rows);
  }
  return hipGetLastError();
}
std::size_t BucketChunkBytes(unsigned assignments, unsigned experts) {
  return ((std::size_t{assignments} + 255) / 256) * experts * sizeof(unsigned);
}
hipError_t BuildBuckets(const int* ids, unsigned assignments, unsigned experts,
                        unsigned tile_rows, unsigned* offsets, int* slots,
                        BucketOutput out, hipStream_t stream, int* inverse,
                        void* workspace, std::size_t bytes, bool hot_tiles,
                        unsigned used, int* tokens, const float* weights,
                        float* packed_weights, int* cursors) {
  if (!experts || !tile_rows || !used || !offsets ||
      (assignments && (!ids || !slots)) || (packed_weights && !weights) ||
      (!out.size && out.capacity))
    return hipErrorInvalidValue;
  if (out.size &&
      ((!out.tiles && (!out.expert || !out.first || !out.count)) ||
       out.capacity < BucketCapacity(assignments, experts, tile_rows)))
    return hipErrorInvalidValue;
  const SlotMap map{slots, inverse, tokens, weights, packed_weights, used, 1};
  const unsigned chunks = assignments ? 1 + (assignments - 1) / 256 : 0;
  auto* hist = static_cast<unsigned*>(workspace);
  const auto histogram_bytes = std::size_t{experts} * sizeof(unsigned);
  const bool chunked = chunks && histogram_bytes <= kHistogramBytes && hist &&
                       bytes >= BucketChunkBytes(assignments, experts);
  if (chunked) {
    CountBucketChunks<<<chunks, 256, histogram_bytes, stream>>>(
        ids, assignments, experts, hist);
    if (auto status = hipGetLastError(); status != hipSuccess)
      return status;
    ScanBucketChunks<<<(experts + 255) / 256, 256, 0, stream>>>(
        hist, chunks, experts, offsets);
  } else {
    if (auto status =
            CountRows(ids, offsets + 1, assignments, experts, 1, stream);
        status != hipSuccess)
      return status;
  }
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  DescribeBuckets<<<1, 1024, 0, stream>>>(offsets, experts, tile_rows, 1,
                                          nullptr, cursors, out, hot_tiles);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  if (chunked)
    FillBucketChunks<<<chunks, 256, 0, stream>>>(ids, assignments, experts,
                                                 offsets, hist, map);
  else if (assignments && cursors)
    ScatterAssignments<<<chunks, 256, 0, stream>>>(
        ids, nullptr, cursors, offsets, map, assignments, experts);
  else if (assignments)
    GatherAssignments<<<experts, 256, 0, stream>>>(ids, offsets, map,
                                                   assignments, 1, 1);
  return hipGetLastError();
}
hipError_t CountRows(const int* ids, unsigned* counts, unsigned tokens,
                     unsigned experts, unsigned used, hipStream_t stream,
                     unsigned stride) {
  if (!counts || !experts || !used || (tokens && !ids) ||
      (stride && stride < used) ||
      std::uint64_t{tokens} * used > std::numeric_limits<int>::max())
    return hipErrorInvalidValue;
  const auto status =
      hipMemsetAsync(counts, 0, std::size_t{experts} * sizeof(*counts), stream);
  if (status != hipSuccess || !tokens)
    return status;
  const unsigned pairs = tokens * used;
  CountAssignments<<<1 + (pairs - 1) / 256, 256, 0, stream>>>(
      ids, reinterpret_cast<int*>(counts), pairs, experts, used,
      stride ? stride : used);
  return hipGetLastError();
}
hipError_t GroupRows(const int* ids, int* source, int* destination,
                     int* offsets, unsigned tokens, unsigned experts,
                     unsigned used, unsigned ids_stride, unsigned source_stride,
                     unsigned alignment, hipStream_t stream) {
  if (!ids || !source || !destination || !offsets ||
      !BucketsFit(tokens, experts, used, alignment) || ids_stride < used ||
      !source_stride ||
      uint64_t(tokens - 1) * source_stride > std::numeric_limits<int>::max())
    return hipErrorInvalidValue;
  const unsigned pairs = tokens * used;
  if (auto status = CountRows(ids, reinterpret_cast<unsigned*>(offsets + 1),
                              tokens, experts, used, stream, ids_stride);
      status != hipSuccess)
    return status;
  DescribeBuckets<<<1, 1024, 0, stream>>>(reinterpret_cast<unsigned*>(offsets),
                                          experts, 1, alignment, nullptr,
                                          nullptr, {}, false);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  GatherAssignments<<<experts, 256, 0, stream>>>(
      ids, reinterpret_cast<unsigned*>(offsets),
      SlotMap{destination, nullptr, source, nullptr, nullptr, used,
              source_stride},
      pairs, used, ids_stride);
  return hipGetLastError();
}

hipError_t GroupCountedRows(const int* ids, const unsigned* counts,
                            int* cursors, int* source, int* destination,
                            int* offsets, unsigned tokens, unsigned experts,
                            unsigned used, unsigned alignment,
                            hipStream_t stream) {
  if (!ids || !counts || !cursors || !source || !destination || !offsets ||
      !BucketsFit(tokens, experts, used, alignment))
    return hipErrorInvalidValue;
  const unsigned pairs = tokens * used, work = std::max(experts, pairs);
  DescribeBuckets<<<1, 1024, 0, stream>>>(reinterpret_cast<unsigned*>(offsets),
                                          experts, 1, alignment, counts,
                                          cursors, {}, false);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  ScatterAssignments<<<1 + (work - 1) / 256, 256, 0, stream>>>(
      ids, counts, cursors, reinterpret_cast<unsigned*>(offsets),
      SlotMap{destination, nullptr, source, nullptr, nullptr, used, 1}, pairs,
      experts);
  return hipGetLastError();
}

hipError_t PrepareGrouping() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(GatherAssignments));
}
}  // namespace gufo::hip::moe
