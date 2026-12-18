#include <stdexcept>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/moe/combine.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/moe/route_tiles.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::hip::moe {
namespace {
using namespace gufo::hip::attention;

// Score all experts (softmax: normalized before breaking rounded ties),
// rank p + bias, and weight the chosen p (RouterRule).
template<unsigned Capacity>
__device__ __forceinline__ void Select(const float* logits, unsigned stride,
                                       int* ids, float* weights,
                                       unsigned experts, unsigned used,
                                       unsigned token, RouterRule rule) {
  // RouterFused's staging budget (kRouterSelectBytes) counts these.
  static_assert(Capacity != kRouterFusedExperts ||
                (Capacity + 32) * sizeof(float) == kRouterSelectBytes);
  __shared__ float scratch[32];
  __shared__ float scores[Capacity];
  const float* row = logits + std::size_t(token) * stride;
  const bool softmax = rule.score == RouterScore::kSoftmax;
  if (softmax) {
    float mx = -INFINITY;
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      mx = fmaxf(mx, row[e]);
    mx = BlockMax(mx, scratch);
    float exp_sum = 0;
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
      scores[e] = __expf(row[e] - mx);
      exp_sum += scores[e];
    }
    const float total = BlockSum(exp_sum, scratch);
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      scores[e] /= total;
  } else {
    // The gate's full exponential and division (GatedValue), not the fast
    // reciprocal: near-tied sigmoid keys decide experts.
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x)
      scores[e] = activation::GatedValue<false>(1.F, row[e]);
  }
  __syncthreads();
  if (threadIdx.x >= 32)
    return;
  const unsigned lane = threadIdx.x;
  float rank[Capacity / 32];
#pragma unroll
  for (unsigned j = 0; j < Capacity / 32; ++j) {
    const unsigned e = lane + 32 * j;
    rank[j] = e >= experts ? -INFINITY
              : rule.bias  ? scores[e] + rule.bias[e]
                           : scores[e];
  }
  const auto base = std::size_t(token) * used;
  float sum = 0.f, choice = 0.f;
  unsigned selected = 0;
  for (unsigned s = 0; s < used; ++s) {
    float best = -INFINITY;
    unsigned id = ~0u;
#pragma unroll
    for (unsigned j = 0; j < Capacity / 32; ++j) {
      unsigned e = lane + 32 * j;
      float r = rank[j];
      if (!(selected & (1u << j)) && r > best) {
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
    const bool undefined = id == ~0u;
    if (undefined) {
      // An undefined rank cannot select an out-of-range ID. Marked slots
      // are excluded even when all ranks are nonfinite.
#pragma unroll
      for (unsigned j = 0; j < Capacity / 32; ++j) {
        unsigned e = lane + 32 * j;
        if (e < experts && !(selected & (1u << j)))
          id = min(id, e);
      }
#pragma unroll
      for (int d = 16; d; d >>= 1)
        id = min(id, XorLane(id, d));
    }
    const float p = undefined ? 0.f : scores[id];
    if (!lane)
      ids[base + s] = int(id);
    if (lane == s)
      choice = p;
    if (lane == id % 32)
      selected |= 1u << (id / 32);
    sum += p;
  }
  if (lane < used) {
#pragma clang fp reassociate(off) contract(off)
    // The softmax floor is the F16 normal minimum; a sigmoid sum is only
    // kept from dividing by zero.
    const float floor = softmax ? 6.103515625e-5f : 1.17549435e-38f;
    float w = rule.renormalize ? choice / fmaxf(sum, floor) : choice;
    if (rule.scale != 1.F)
      w *= rule.scale;
    weights[base + lane] = w;
  }
}
template<unsigned Capacity>
__global__ void RouterTopKKernel(const float* logits, unsigned stride, int* ids,
                                 float* weights, unsigned experts,
                                 unsigned used, RouterRule rule) {
  Select<Capacity>(logits, stride, ids, weights, experts, used, blockIdx.x,
                   rule);
}

/// Counters of RouterFusedKernel, zero between launches.
struct RouterFusedState {
  unsigned done;    ///< projection blocks finished
  unsigned exited;  ///< selection blocks finished
};

/// Staged (RouterStagedRows): each projection block first copies the token
/// rows to LDS once, so its eight waves read them there instead of each
/// re-reading tokens * k floats from L2 per weight row. The dots read the
/// same values in the same order.
template<WeightType type, unsigned tokens, bool Staged>
__launch_bounds__(kThreads) __global__
    void RouterFusedKernel(const void* w, const float* x, float* logits,
                           unsigned m, unsigned k, int* ids, float* weights,
                           unsigned experts, unsigned used, void* state,
                           RouterRule rule) {
  constexpr unsigned rows_per_block = kThreads / 32;
  const unsigned blocks = (m + rows_per_block - 1) / rows_per_block;
  const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / 32;
  auto* st = static_cast<RouterFusedState*>(state);
  if (blockIdx.x < blocks) {
    const float* input = x;
    if constexpr (Staged) {
      extern __shared__ float4 staged_rows[];
      const auto* source = reinterpret_cast<const float4*>(x);
      for (unsigned i = threadIdx.x; i < tokens * k / 4; i += kThreads)
        staged_rows[i] = source[i];
      __syncthreads();
      input = reinterpret_cast<const float*>(staged_rows);
    }
    // Inlined: the staged and direct kernels share this instance, and a
    // shared out-of-line call keeps sums[] in scratch (148 B at 8 rows).
    if (row < m) {
      [[clang::always_inline]] ProjectRow<type, tokens, 4, 4, true>(
          w, input, logits, m, k, row, threadIdx.x % 32);
    }
    FusedDone(&st->done);
    return;
  }
  FusedWait(&st->done, blocks);
  Select<kRouterFusedExperts>(logits, m, ids, weights, experts, used,
                              blockIdx.x - blocks, rule);
  __syncthreads();
  if (!threadIdx.x &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == tokens - 1) {
    FusedClear(&st->done);
    FusedClear(&st->exited);
  }
}
template<WeightType type>
void RouterFusedForType(const void* w, const float* x, float* logits,
                        std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                        std::int32_t* ids, float* weights,
                        std::uint32_t n_experts, std::uint32_t top_k,
                        void* state, RouterRule rule, hipStream_t stream) {
  constexpr unsigned rows = kThreads / 32;
  const dim3 grid((m + rows - 1) / rows + tokens);
  const bool staged = RouterStagedRows(tokens, k) &&
                      reinterpret_cast<std::uintptr_t>(x) % 16 == 0;
  const auto launch = [&]<unsigned N>() {
    if constexpr (N > 1) {
      if (staged) {
        hipLaunchKernelGGL((RouterFusedKernel<type, N, true>), grid,
                           dim3(kThreads), std::size_t{N} * k * sizeof(float),
                           stream, w, x, logits, m, k, ids, weights, n_experts,
                           top_k, state, rule);
        return;
      }
    }
    hipLaunchKernelGGL((RouterFusedKernel<type, N, false>), grid,
                       dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                       weights, n_experts, top_k, state, rule);
  };
  switch (tokens) {
#define GUFO_ROUTER_FUSED(n) \
  case n:                    \
    return launch.template operator()<n>()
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
                                      std::uint32_t tile_rows,
                                      RouterRule rule) {
  Select<MaxExperts>(logits, stride, ids, weights, n_experts, k, blockIdx.x,
                     rule);
  if (threadIdx.x >= 32)
    return;
  // Publish the IDs before arrival. The last block resets the counter.
  unsigned last = 0;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicInc(arrivals, gridDim.x - 1) == gridDim.x - 1;
  }
  if (__shfl(last, 0, 32) == 0)
    return;
  __threadfence();
  [[clang::always_inline]] GroupRouteWave(ids, gridDim.x * k, tiles, tile_count,
                                          tile_rows, n_experts);
}

template<class T, unsigned Width, SlotSum Order = SlotSum::kContracted>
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
  CombineRow<Width, Order>(experts + row * dim + c,
                           weights ? weights + row : nullptr, used, dim, sum);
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
                std::uint32_t k, hipStream_t stream, RouterRule rule) {
  CheckRouterTopK(n_experts, k);
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k,
                       rule);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k,
                       rule);
  }
}

void RouterTopKTiles(const float* logits, std::uint32_t stride,
                     std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                     std::uint32_t n_experts, std::uint32_t k, RouteTile* tiles,
                     std::uint32_t* tile_count, std::uint32_t* arrivals,
                     std::uint32_t tile_rows, hipStream_t stream,
                     RouterRule rule) {
  if (n_tokens == 0 || std::uint64_t{n_tokens} * k > kWaveTileAssignments ||
      tile_rows == 0 || tile_rows > 8 || arrivals == nullptr)
    throw std::invalid_argument("fused router tiles: unsupported call");
  CheckRouterTopK(n_experts, k);
  const auto kernel = n_experts <= 512 ? RouterTopKTilesKernel<512>
                                       : RouterTopKTilesKernel<1024>;
  hipLaunchKernelGGL(kernel, dim3(n_tokens), dim3(kThreads), 0, stream, logits,
                     stride, ids, weights, n_experts, k, tiles, tile_count,
                     arrivals, tile_rows, rule);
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
                 std::uint32_t top_k, void* state, hipStream_t stream,
                 RouterRule rule) {
  if (!RouterFusedShape(w, x, n_tokens, m, k, n_experts, top_k, state))
    return false;
  const auto stored = static_cast<core::GgmlType>(type);
  const auto launch = static_cast<WeightType>(stored) == type
                          ? ResolveFusedRouter(stored)
                          : nullptr;
  if (!launch)
    return false;
  launch(w, x, logits, n_tokens, m, k, ids, weights, n_experts, top_k, state,
         rule, stream);
  return true;
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  const auto status = CountRows(ids, counts, n_tokens, n_experts, k, stream);
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

namespace {
template<SlotSum Order>
void LaunchEpilogue(const float* x, const float* weights, const float* shared,
                    const float* gate, unsigned pitch, float* out,
                    unsigned rows, unsigned used, unsigned dim,
                    hipStream_t stream) {
  if (!rows || !dim)
    return;
  if (dim % 4 == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(shared)) %
       16) == 0)
    CombineKernel<float, 4, Order>
        <<<dim3(rows, Blocks(dim / 4)), kThreads, 0, stream>>>(
            x, weights, shared, gate, pitch, out, used, dim);
  else
    CombineKernel<float, 1, Order>
        <<<dim3(rows, Blocks(dim)), kThreads, 0, stream>>>(
            x, weights, shared, gate, pitch, out, used, dim);
}
}  // namespace

void MoeEpilogue(const float* x, const float* weights, const float* shared,
                 const float* gate, unsigned pitch, float* out, unsigned rows,
                 unsigned used, unsigned dim, hipStream_t stream) {
  LaunchEpilogue<SlotSum::kContracted>(x, weights, shared, gate, pitch, out,
                                       rows, used, dim, stream);
}
void MoeEpilogueRounded(const float* x, const float* weights,
                        const float* shared, const float* gate, unsigned pitch,
                        float* out, unsigned rows, unsigned used, unsigned dim,
                        hipStream_t stream) {
  LaunchEpilogue<SlotSum::kRoundedProducts>(x, weights, shared, gate, pitch,
                                            out, rows, used, dim, stream);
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
      &a, reinterpret_cast<const void*>(RouterTopKKernel<512>));
}
}  // namespace gufo::hip::moe
