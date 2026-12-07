#include <optional>
#include <stdexcept>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/moe/combine.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/moe/route_tiles.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::hip::moe {
namespace {
using namespace gufo::hip::attention;

// Bias affects ranking, never the selected expert's contribution. Softmax
// probabilities are normalized across all experts before breaking rounded ties.
template<bool Sigmoid, unsigned Capacity>
__device__ void Select(const float* logits, unsigned stride, int* ids,
                       float* weights, unsigned experts, unsigned used,
                       unsigned token, const float* bias, float scale) {
  __shared__ float scratch[32];
  __shared__ float scores[Capacity];
  const float* row = logits + std::size_t(token) * stride;
  if constexpr (Sigmoid) {
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      scores[e] = SigmoidF(row[e]);
  } else {
    float mx = -INFINITY;
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      mx = fmaxf(mx, row[e]);
    mx = BlockMax(mx, scratch);
    __syncthreads();
    float sum = 0;
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
      scores[e] = __expf(row[e] - mx);
      sum += scores[e];
    }
    const float total = BlockSum(sum, scratch);
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      scores[e] /= total;
  }
  __syncthreads();
  if (threadIdx.x >= 32)
    return;
  const unsigned lane = threadIdx.x;
  float rank[Capacity / 32];
#pragma unroll
  for (unsigned j = 0; j < Capacity / 32; ++j) {
    unsigned e = lane + 32 * j;
    rank[j] =
        e < experts ? scores[e] + (Sigmoid && bias ? bias[e] : 0.f) : -INFINITY;
  }
  const auto base = std::size_t(token) * used;
  float sum = 0.f;
  unsigned selected = 0;
  for (unsigned s = 0; s < used; ++s) {
    float best = -INFINITY;
    unsigned id = ~0u;
#pragma unroll
    for (unsigned j = 0; j < Capacity / 32; ++j) {
      unsigned e = lane + 32 * j;
      float r = rank[j];
      if (e < experts && r > best) {
        best = r;
        id = e;
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float v = XorLane(best, d);
      unsigned i = XorLane(id, d);
      if (v > best || (v == best && i < id)) {
        best = v;
        id = i;
      }
    }
    float weight = 0;
    if (id == ~0u) {
      // An undefined score cannot select an out-of-range ID. Marked slots
      // are excluded even when all probabilities are nonfinite.
#pragma unroll
      for (unsigned j = 0; j < Capacity / 32; ++j) {
        unsigned e = lane + 32 * j;
        if (e < experts && !(selected & (1u << j)))
          id = min(id, e);
      }
#pragma unroll
      for (int d = 16; d; d >>= 1)
        id = min(id, XorLane(id, d));
    } else
      weight = scores[id];
    if (!lane)
      ids[base + s] = int(id);
    if (lane == s % 32)
      weights[base + s] = weight;
    if (lane == id % 32) {
      rank[id / 32] = -INFINITY;
      selected |= 1u << (id / 32);
    }
    sum += weight;
  }
  const float denom = Sigmoid ? sum + 1e-20f : fmaxf(sum, 6.103515625e-5f);
  for (unsigned s = lane; s < used; s += 32)
    weights[base + s] = (weights[base + s] / denom) * scale;
}
template<bool Sigmoid, unsigned Capacity>
__global__ void RouterTopKKernel(const float* logits, unsigned stride, int* ids,
                                 float* weights, unsigned experts,
                                 unsigned used, const float* bias,
                                 float scale) {
  if constexpr (Capacity)
    Select<Sigmoid, Capacity>(logits, stride, ids, weights, experts, used,
                              blockIdx.x, bias, scale);
  else {
    const unsigned lane = threadIdx.x;
    const float* row = logits + size_t(blockIdx.x) * stride;
    ids += size_t(blockIdx.x) * used;
    weights += size_t(blockIdx.x) * used;
    float sum = 0;
    for (unsigned slot = 0; slot < used; ++slot) {
      unsigned id = ~0u;
      float best = -INFINITY;
      for (unsigned e = lane; e < experts; e += 32) {
        bool chosen = false;
        for (unsigned s = 0; s < slot; ++s)
          chosen |= ids[s] == int(e);
        if (chosen)
          continue;
        float r = SigmoidF(row[e]) + (bias ? bias[e] : 0.f);
        if (isnan(r))
          r = -INFINITY;
        if (r > best || (r == best && e < id)) {
          id = e;
          best = r;
        }
      }
      for (int d = 16; d; d >>= 1) {
        const float v = XorLane(best, d);
        const unsigned i = XorLane(id, d);
        if (v > best || (v == best && i < id)) {
          best = v;
          id = i;
        }
      }
      const float value = best == -INFINITY ? 0.f : SigmoidF(row[id]);
      if (lane == slot % 32) {
        ids[slot] = id;
        weights[slot] = value;
      }
      sum += value;
      __syncthreads();
    }
    for (unsigned s = lane; s < used; s += 32)
      weights[s] = scale * weights[s] / (sum + 1e-20f);
  }
}

/// Counters of RouterFusedKernel, zero between launches.
struct RouterFusedState {
  unsigned done;    ///< projection blocks finished
  unsigned exited;  ///< selection blocks finished
};

// For an independent token row, the last projection block selects experts.
template<WeightType type, unsigned tokens, unsigned MaxExperts,
         bool Sigmoid = false>
__launch_bounds__(kThreads) __global__
    void RouterFusedKernel(const void* w, const float* x, float* logits,
                           unsigned m, unsigned k, int* ids, float* weights,
                           unsigned experts, unsigned used, void* state,
                           const float* bias, float scale) {
  constexpr unsigned rows_per_block = kThreads / 32;
  const unsigned blocks = (m + rows_per_block - 1) / rows_per_block;
  const unsigned token = Sigmoid ? blockIdx.y : 0;
  const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / 32;
  if (row < m)
    ProjectRow<type, tokens, Sigmoid ? 2 : 4, Sigmoid ? 8 : 4>(
        w, x + size_t(token) * k, logits + size_t(token) * m, m, k, row,
        threadIdx.x % 32);
  if constexpr (Sigmoid || tokens == 1) {
    __shared__ bool last;
    auto* counter = Sigmoid ? static_cast<unsigned*>(state) + token
                            : &static_cast<RouterFusedState*>(state)->done;
    __threadfence();
    __syncthreads();
    if (!threadIdx.x)
      last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL,
                                    __HIP_MEMORY_SCOPE_AGENT) +
                 1 ==
             blocks;
    __syncthreads();
    if (!last)
      return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    Select<Sigmoid, MaxExperts>(logits, m, ids, weights, experts, used, token,
                                bias, Sigmoid ? scale : 1.f);
    __syncthreads();
    if (!threadIdx.x)
      FusedClear(counter);
  } else {
    auto* st = static_cast<RouterFusedState*>(state);
    if (blockIdx.x < blocks) {
      FusedDone(&st->done);
      return;
    }
    FusedWait(&st->done, blocks);
    Select<false, MaxExperts>(logits, m, ids, weights, experts, used,
                              blockIdx.x - blocks, nullptr, 1.f);
    __syncthreads();
    if (!threadIdx.x &&
        __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_AGENT) +
                1 ==
            tokens) {
      FusedClear(&st->done);
      FusedClear(&st->exited);
    }
  }
}
template<WeightType type, unsigned tokens>
void LaunchRouterFused(const void* w, const float* x, float* logits,
                       std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                       float* weights, std::uint32_t n_experts,
                       std::uint32_t top_k, void* state, hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const unsigned blocks = (m + kRows - 1) / kRows + (tokens == 1 ? 0 : tokens);
  hipLaunchKernelGGL((RouterFusedKernel<type, tokens, 512>), dim3(blocks),
                     dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                     weights, n_experts, top_k, state, nullptr, 1.f);
}

template<WeightType type>
void RouterFusedForType(const void* w, const float* x, float* logits,
                        std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                        std::int32_t* ids, float* weights,
                        std::uint32_t n_experts, std::uint32_t top_k,
                        void* state, hipStream_t stream) {
  switch (tokens) {
#define GUFO_ROUTER_FUSED(n)                                            \
  case n:                                                               \
    return LaunchRouterFused<type, n>(w, x, logits, m, k, ids, weights, \
                                      n_experts, top_k, state, stream)
    GUFO_ROUTER_FUSED(1);
    GUFO_ROUTER_FUSED(2);
    GUFO_ROUTER_FUSED(3);
    GUFO_ROUTER_FUSED(4);
    GUFO_ROUTER_FUSED(5);
    GUFO_ROUTER_FUSED(6);
    GUFO_ROUTER_FUSED(7);
    GUFO_ROUTER_FUSED(8);
#undef GUFO_ROUTER_FUSED
    default:
      throw std::logic_error("fused router requires 1-8 token rows");
  }
}

/// RouterTopKKernel, then the last block to finish groups all of the grid's
/// IDs into BuildTiles' tiles with its first wave: per expert in assignment
/// order, a new tile every tile_rows assignments. Tile positions follow the
/// leading assignment's order instead of BuildTiles' atomic order; every
/// tile still covers the same rows and writes disjoint outputs.
template<unsigned MaxExperts>
__global__ void RouterTopKTilesKernel(const float* logits, std::uint32_t stride,
                                      std::int32_t* ids, float* weights,
                                      std::uint32_t n_experts, std::uint32_t k,
                                      RouteTile* tiles,
                                      std::uint32_t* tile_count,
                                      std::uint32_t* arrivals,
                                      std::uint32_t tile_rows) {
  Select<false, MaxExperts>(logits, stride, ids, weights, n_experts, k,
                            blockIdx.x, nullptr, 1.0f);
  if (threadIdx.x >= 32)
    return;
  // Thread 0 wrote this block's IDs; publish them before arriving. The
  // counter wraps to zero on the last arrival, ready for the next launch.
  unsigned last = 0;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicInc(arrivals, gridDim.x - 1) == gridDim.x - 1;
  }
  if (__shfl(last, 0, 32) == 0)
    return;
  __threadfence();
  GroupRouteWave(ids, gridDim.x * k, tiles, tile_count, tile_rows, n_experts);
}

template<class T, unsigned Width>
__global__ void CombineKernel(const T* experts, const float* weights,
                              const float* shared, const float* gate,
                              unsigned gate_stride, float* out, unsigned used,
                              unsigned dim) {
  const unsigned token = blockIdx.x,
                 c = Width * (blockDim.x * blockIdx.y + threadIdx.x);
  if (c >= dim)
    return;
  const std::size_t row = std::size_t(token) * used;
  float sum[Width];
  CombineRow<Width>(experts + row * dim + c, weights ? weights + row : nullptr,
                    used, dim, sum);
  const std::size_t dst = std::size_t(token) * dim + c;
  if (shared)
    AddShared(sum, shared + dst,
              SigmoidF(gate[std::size_t(token) * gate_stride]));
  __builtin_memcpy(out + dst, sum, sizeof(sum));
}
}  // namespace

namespace {
/// RouterTopKBody holds at most 1024 expert probabilities and 32 choices.
void CheckRouterTopK(std::uint32_t n_experts, std::uint32_t k) {
  if (!RouterTopKShape(n_experts, k))
    throw std::invalid_argument(
        "router top-k takes at most 1024 experts and 32 choices");
}
}  // namespace

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream) {
  CheckRouterTopK(n_experts, k);
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<false, 512>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, logits, stride, ids, weights,
                       n_experts, k, nullptr, 1.f);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<false, 1024>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, logits, stride, ids, weights,
                       n_experts, k, nullptr, 1.f);
  }
}

void RouterTopKTiles(const float* logits, std::uint32_t stride,
                     std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                     std::uint32_t n_experts, std::uint32_t k, RouteTile* tiles,
                     std::uint32_t* tile_count, std::uint32_t* arrivals,
                     std::uint32_t tile_rows, hipStream_t stream) {
  if (n_tokens == 0 || std::uint64_t{n_tokens} * k > kWaveTileAssignments ||
      tile_rows == 0 || tile_rows > 8 || arrivals == nullptr)
    throw std::invalid_argument("fused router tiles: unsupported call");
  CheckRouterTopK(n_experts, k);
  const auto kernel = n_experts <= 512 ? RouterTopKTilesKernel<512>
                                       : RouterTopKTilesKernel<1024>;
  hipLaunchKernelGGL(kernel, dim3(n_tokens), dim3(kThreads), 0, stream, logits,
                     stride, ids, weights, n_experts, k, tiles, tile_count,
                     arrivals, tile_rows);
}

std::size_t RouterFusedStateBytes() {
  return sizeof(RouterFusedState);
}

RouterFusedLaunch ResolveFusedRouter(core::GgmlType type) {
  using Registry = core::weights::KernelRegistry<bool, RouterFusedLaunch>;
  using T = core::GgmlType;
  constexpr auto accepts = +[](bool shape) { return shape; };
  static constexpr Registry::Entry entries[]{
      {{"router", T::kF32, "fused"},
       accepts,
       RouterFusedForType<WeightType::kF32>},
      {{"router", T::kBF16, "fused"},
       accepts,
       RouterFusedForType<WeightType::kBF16>},
      {{"router", T::kF16, "fused"},
       accepts,
       RouterFusedForType<WeightType::kF16>}};
  static constexpr Registry registry(entries);
  return registry.Resolve("router", type, true);
}

bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream) {
  if (!RouterFusedShape(w, x, n_tokens, m, k, n_experts, top_k, state))
    return false;
  using T = core::GgmlType;
  const std::optional<T> stored =
      type == WeightType::kF32    ? std::optional{T::kF32}
      : type == WeightType::kBF16 ? std::optional{T::kBF16}
      : type == WeightType::kF16  ? std::optional{T::kF16}
                                  : std::nullopt;
  const auto launch = stored ? ResolveFusedRouter(*stored) : nullptr;
  if (!launch)
    return false;
  launch(w, x, logits, n_tokens, m, k, ids, weights, n_experts, top_k, state,
         stream);
  return true;
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  const auto status = CountRows(ids, counts, n_tokens, n_experts, k, stream);
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

void ProjectSigmoidTopK(WeightType type, const void* w, const float* x,
                        float* logits, const float* bias, int* ids,
                        float* weights, unsigned rows, unsigned experts,
                        unsigned k, unsigned used, float scale,
                        unsigned* counters, hipStream_t stream) {
  if (!rows)
    return;
  if (!experts || experts > 1024 || !used || used > experts || !k)
    throw std::invalid_argument("invalid fused sigmoid router shape");
  auto run = [&]<WeightType T>() {
    auto launch = [&]<unsigned Max>() {
      RouterFusedKernel<T, 1, Max, true>
          <<<dim3((experts + 7) / 8, rows), kThreads, 0, stream>>>(
              w, x, logits, experts, k, ids, weights, experts, used, counters,
              bias, scale);
    };
    if (experts <= 128)
      launch.template operator()<128>();
    else
      launch.template operator()<1024>();
  };
  if (type == WeightType::kBF16)
    run.template operator()<WeightType::kBF16>();
  else if (type == WeightType::kF32)
    run.template operator()<WeightType::kF32>();
  else
    throw std::invalid_argument("unsupported sigmoid router bank");
}
void SigmoidTopK(const float* logits, const float* bias, int* ids,
                 float* weights, unsigned rows, unsigned experts, unsigned used,
                 float scale, hipStream_t stream) {
  if (!rows)
    return;
  if (!experts || !used || used > experts)
    throw std::invalid_argument("invalid sigmoid expert router shape");
  if (experts <= 128)
    RouterTopKKernel<true, 128><<<rows, kThreads, 0, stream>>>(
        logits, experts, ids, weights, experts, used, bias, scale);
  else if (experts <= 1024)
    RouterTopKKernel<true, 1024><<<rows, kThreads, 0, stream>>>(
        logits, experts, ids, weights, experts, used, bias, scale);
  else
    RouterTopKKernel<true, 0><<<rows, 32, 0, stream>>>(
        logits, experts, ids, weights, experts, used, bias, scale);
}

void MoeEpilogue(const float* x, const float* weights, const float* shared,
                 const float* gate, unsigned pitch, float* out, unsigned rows,
                 unsigned used, unsigned dim, hipStream_t stream) {
  if (!rows || !dim)
    return;
  if (dim % 4 == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(shared)) %
       16) == 0)
    CombineKernel<float, 4>
        <<<dim3(rows, Blocks(dim / 4)), kThreads, 0, stream>>>(
            x, weights, shared, gate, pitch, out, used, dim);
  else
    CombineKernel<float, 1><<<dim3(rows, Blocks(dim)), kThreads, 0, stream>>>(
        x, weights, shared, gate, pitch, out, used, dim);
}
void MoeEpilogueVec4(const float* x, const float* weights, const float* shared,
                     const float* gate, unsigned pitch, float* out,
                     unsigned rows, unsigned used, unsigned dim,
                     hipStream_t stream) {
  MoeEpilogue(x, weights, shared, gate, pitch, out, rows, used, dim, stream);
}
void MoeEpilogueVec4F16(const __half* x, const float* weights,
                        const float* shared, const float* gate, unsigned pitch,
                        float* out, unsigned rows, unsigned used, unsigned dim,
                        hipStream_t stream) {
  if (dim % 4 || reinterpret_cast<uintptr_t>(x) % 8 ||
      ((reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(shared)) %
       16))
    throw std::invalid_argument("unaligned F16 expert output rows");
  if (rows && dim)
    CombineKernel<__half, 4>
        <<<dim3(rows, Blocks(dim / 4)), kThreads, 0, stream>>>(
            x, weights, shared, gate, pitch, out, used, dim);
}
hipError_t PrepareRouterModule() {
  hipFuncAttributes a{};
  return hipFuncGetAttributes(
      &a, reinterpret_cast<const void*>(RouterTopKKernel<false, 512>));
}
}  // namespace gufo::hip::moe
