#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"

namespace gufo::hip::moe {

using gemm::WeightType;
hipError_t PrepareRouterModule();

/// How a router scores its logits.
enum class RouterScore : std::uint8_t { kSoftmax, kSigmoid };
/// The router's scoring rule, data of the model's config. Probabilities p
/// are softmax over all experts or a per-expert sigmoid (F32). Selection
/// ranks p + bias[e] (a score-space selection bias, optional); the weight of
/// a chosen expert is p / (sum of the chosen p) when `renormalize`, else p,
/// times `scale`. The default is the softmax router, renormalized.
struct RouterRule {
  RouterScore score = RouterScore::kSoftmax;
  const float* bias{};  ///< [experts] F32 device vector or null.
  bool renormalize = true;
  float scale = 1.F;
};

using RouterFusedLaunch = void (*)(const void*, const float*, float*,
                                   std::uint32_t, std::uint32_t, std::uint32_t,
                                   std::int32_t*, float*, std::uint32_t,
                                   std::uint32_t, void*, RouterRule,
                                   hipStream_t);
RouterFusedLaunch ResolveFusedRouter(core::GgmlType type);
/// Experts one fused router launch selects among (its Select capacity).
inline constexpr unsigned kRouterFusedExperts = 512;
inline bool RouterFusedShape(const void* w, const void* x, unsigned rows,
                             unsigned m, unsigned k, unsigned experts,
                             unsigned used, const void* state) {
  return w && x && state && rows && rows <= 8 && k && experts &&
         experts <= kRouterFusedExperts && experts <= m && used &&
         used <= experts && used <= 32;
}
/// LDS of a RouterFused block's selection (Select<kRouterFusedExperts>: its
/// expert scores and 32 reduction slots), allocated statically per launch.
inline constexpr std::size_t kRouterSelectBytes =
    (kRouterFusedExperts + 32) * sizeof(float);
/// LDS a RouterFused block may stage its token rows in: the 64 KiB of a
/// workgroup less the selection's own, so a larger selection shrinks the
/// staged shapes (they fall back) instead of failing at launch.
inline constexpr std::size_t kRouterStagedBytes =
    64 * 1024 - kRouterSelectBytes;
/// RouterFused stages its F32 token rows in LDS once per block when several
/// rows share each weight row (every wave would otherwise re-read all of
/// them, tokens * k * 4 bytes per weight row: 4 rows of k 2048 read 8x the
/// BF16 weights from L2) and they fit kRouterStagedBytes in float4 steps.
constexpr bool RouterStagedRows(unsigned rows, unsigned k) {
  return rows > 1 && k % 4 == 0 &&
         std::size_t{rows} * k * sizeof(float) <= kRouterStagedBytes;
}
/// counts[e] = number of (token, slot) pairs routed to expert e.
void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream);

/// `rule` over `n_experts` logits per token (rows `stride` apart), top-k
/// selection by rank (ties to the lower ID) and weights. ids [t][k] int32,
/// weights [t][k] f32. A slot whose rank is undefined (NaN probability or
/// bias, e.g. a softmax row with a NaN or +Inf logit, or all -Inf) takes the
/// lowest unused expert at weight 0, so every ID is below n_experts when
/// k <= n_experts. Throws std::invalid_argument unless
/// 1 <= k <= min(n_experts, 32) and n_experts <= 1024 (also RouterTopKTiles).
void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream, RouterRule rule = {});
/// RouterTopK, then the routed decode's expert tiles for all n_tokens * k
/// IDs (Exl3RoutedMlp's BuildTiles grouping: assignment order per expert,
/// tile_rows per tile) by the last block to finish, with the tile count
/// stored rather than accumulated. `arrivals` is zero-initialized and
/// returns to zero. Requires n_tokens * k <= kWaveTileAssignments.
void RouterTopKTiles(const float* logits, std::uint32_t stride,
                     std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                     std::uint32_t n_experts, std::uint32_t k, RouteTile* tiles,
                     std::uint32_t* tile_count, std::uint32_t* arrivals,
                     std::uint32_t tile_rows, hipStream_t stream,
                     RouterRule rule = {});
/// Bytes of the zeroed device state RouterFused takes.
std::size_t RouterFusedStateBytes();
/// SmallGemm of the router rows (logits [t][m], rows `m` apart) and RouterTopK
/// over their first `n_experts` columns in one launch, with the same values.
/// Returns false without launching for a shape it does not cover.
bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream,
                 RouterRule rule = {});

/// out[t][i] = sum_s weights[t][s] * expert_out[t*k + s][i]
///           + sigmoid(gate[t * gate_stride]) * shared[t][i].
/// `dim` is the routed row width (the hidden size, or a latent width); a
/// null `shared` drops the shared term and `gate` is then not read.
void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream);
/// MoeEpilogue in the fused decode mixer's arithmetic (HcMixQ8Fused with
/// `moe_out`, SlotSum::kRoundedProducts): its rows equal that launch's.
void MoeEpilogueRounded(const float* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream);
/// Same contract, four adjacent lanes per thread (`dim % 4 == 0`, else the
/// scalar kernel runs).
void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream);
/// MoeEpilogueVec4 over F16 expert rows. Throws std::invalid_argument unless
/// dim % 4 == 0, expert_out is 8-byte and shared/out 16-byte aligned.
void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream);

}  // namespace gufo::hip::moe
