// Route decisions of the shape-specialized kernels (route_policy.hpp): every
// decision equals the condition the code applied before the header existed
// for Flash-Next, and the Qwen4-35B-A3B profile takes the generic routes or
// the imported Qwen4 kernels (kernels/rocm/qwen4/).

#include "src/models/qwen4exp/route_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/models/qwen4exp/host_reencode.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace route = qfn::route;
using route::DenseF16Tile;

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::Config FlashNext() {
  qfn::Config c;
  c.profile = qfn::Profile::kFlashNext;
  c.num_layers = 48;
  c.num_layers_all = 49;
  c.hidden_size = 2560;
  c.vocab_size = 248320;
  c.context_length = 262144;
  c.hc_count = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_heads = 24;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  c.num_experts = 512;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;
  c.ple_head_dim = 160;
  return c;
}

qfn::Config Qwen4() {
  qfn::Config c = FlashNext();
  c.profile = qfn::Profile::kQwen4_35bA3b;
  c.num_layers = 40;
  c.num_layers_all = 40;
  c.hidden_size = 2048;
  c.context_length = 1048576;
  c.hc_low_rank = 256;
  c.num_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = 4096;
  c.num_experts = 256;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_head_dim = 128;
  return c;
}

// The conditions as they were written before route_policy.hpp, quoted from
// dense_gemm.hip.cpp DenseF16Gemm / HcUpF16Gemm. `batch >= 96` and m > 512
// already hold where the chain runs.
DenseF16Tile LegacyDenseF16Tile(std::uint64_t m, std::uint64_t k,
                                std::uint64_t batch) {
  if (m == 10240 && k == 320 && batch >= 1024)
    return DenseF16Tile::kHcUpGrouped8;
  if (batch >= 1024 && m == 2560 && k == 6144)
    return DenseF16Tile::kOutProjGrouped5;
  if (batch >= 1024 && (m == 16384 || m == 13312) && k == 2560)
    return DenseF16Tile::kSsmQkvTile;
  if (batch >= 1024 && m == 2560)
    return DenseF16Tile::kSharedDownGrouped2;
  return DenseF16Tile::kGeneric;
}

// executor_batch.cpp DenseBatch, before WideBatchChunk.
std::uint32_t LegacyChunk(std::uint32_t cols, std::uint32_t rows,
                          std::uint32_t batch, std::uint32_t decode_rows) {
  return ((cols == 2560 && rows >= 1024) || (cols == 320 && rows == 10240))
             ? (cols == 2560 && rows >= 8192 && batch > 32 && batch <= 48 ? 48U
                                                                          : 32U)
             : decode_rows;
}

void CheckLegacyEquivalence() {
  const std::uint64_t ms[] = {0,     8,     64,    256,   320,  512,  640,
                              2048,  2560,  4096,  5120,  6144, 8192, 9216,
                              10240, 12288, 13312, 16384, 20480};
  const std::uint64_t ks[] = {0,    32,   256,  320,  512,  640,  2048,
                              2560, 4096, 5120, 6144, 8192, 10240};
  const std::uint64_t batches[] = {0, 1, 95, 96, 512, 1023, 1024, 4096};
  for (auto m : ms)
    for (auto k : ks)
      for (auto b : batches)
        Require(route::DenseF16WideTile(m, k, b) == LegacyDenseF16Tile(m, k, b),
                "DenseF16WideTile differs from the legacy chain");
  const std::uint32_t dims[] = {0,    128,  256,  320,   640,   1024, 2048,
                                2560, 8192, 8193, 10240, 13312, 16384};
  const std::uint32_t rows[] = {0, 1, 8, 32, 33, 47, 48, 49, 64, 96};
  for (auto w_rows : dims)
    for (auto w_cols : dims)
      for (auto r : rows)
        Require(route::WideBatchChunk(route::WideBatch::kFlashNextShapes, 2560,
                                      w_rows, w_cols, r,
                                      8) == LegacyChunk(w_cols, w_rows, r, 8),
                "WideBatchChunk differs from the legacy expression");
  // The exact-shape launcher gates, as the old literals.
  for (std::uint32_t h : {0U, 2048U, 2560U, 3072U})
    for (std::uint32_t r : {0U, 256U, 320U, 384U})
      for (std::uint32_t hc : {0U, 1U, 4U}) {
        const bool legacy = hc == 4 && h == 2560 && r == 320;
        const bool qwen4 = hc == 4 && h == 2048 && r == 256;
        Require(route::FusedHcMixer(hc, h, r) ==
                    (legacy  ? route::FusedHcMixerKernel::kHidden2560Rank320
                     : qwen4 ? route::FusedHcMixerKernel::kHidden2048Rank256
                             : route::FusedHcMixerKernel::kNone),
                "fused mixer gate");
        Require(route::HcFusedProjection(hc, h, r) == legacy,
                "fused projection gate");
        Require(route::HcFusedProjectionKernel(hc, h, r) ==
                    (legacy  ? route::HcProjection::kRowGroup8
                     : qwen4 ? route::HcProjection::kRowGroup32
                             : route::HcProjection::kNone),
                "fused projection kernel");
        Require(route::HcMixRowGroup32(h, r) == (h == 2048 && r == 256),
                "HC mix 32-tile gate");
      }
  for (std::uint32_t r : {0U, 256U, 320U, 10240U})
    for (std::uint32_t c : {0U, 8192U, 10240U, 2560U}) {
      Require(route::HcDownTiles(r, c) == (r == 320 && c == 10240),
              "HC down tiles gate");
      Require(route::HcDownF16Tiles(r, c) ==
                  ((r == 320 && c == 10240) || (r == 256 && c == 8192)),
              "HcDownF16Gemm shapes");
      Require(route::HcDownMmqSpecial(r, c) == (r == 320 && c == 10240),
              "HC down mmq gate");
      Require(route::HcDownDeepF16(4, 320, r, c) == (r == 320 && c == 10240),
              "HC down deep gate");
      Require(!route::HcDownDeepF16(4, 256, r, c) &&
                  !route::HcDownSiluQ8(2, 320, r, c),
              "HC down deep gate needs rank 320 and four streams");
    }
  for (std::uint32_t rows : {9216U, 13312U})
    for (std::uint32_t cols : {2048U, 2560U})
      for (std::uint32_t heads : {16U, 24U})
        Require(route::AttentionQkvEpilogue(rows, cols, heads, 2, 256, 64) ==
                    (rows == 13312 && cols == 2560 && heads == 24),
                "attention epilogue gate");
  Require(!route::AttentionQkvEpilogue(13312, 2560, 24, 4, 256, 64) &&
              !route::AttentionQkvEpilogue(13312, 2560, 24, 2, 128, 64) &&
              !route::AttentionQkvEpilogue(13312, 2560, 24, 2, 256, 32),
          "attention epilogue gate checks kv heads, head dim and rotary");
  for (std::uint32_t rows : {9216U, 13312U})
    for (std::uint32_t cols : {2048U, 2560U})
      for (std::uint32_t heads : {16U, 24U}) {
        const auto kernel =
            route::AttentionQkvEpilogueKernel(rows, cols, heads, 2, 256, 64);
        Require(kernel == (rows == 13312 && cols == 2560 && heads == 24
                               ? route::QkvEpilogue::kHeads24
                           : rows == 9216 && cols == 2048 && heads == 16
                               ? route::QkvEpilogue::kHeads16
                               : route::QkvEpilogue::kNone),
                "attention epilogue kernel");
      }
  Require(route::AttentionQkvEpilogueKernel(9216, 2048, 16, 4, 256, 64) ==
                  route::QkvEpilogue::kNone &&
              route::AttentionQkvEpilogueKernel(9216, 2048, 16, 2, 128, 64) ==
                  route::QkvEpilogue::kNone &&
              route::AttentionQkvEpilogueKernel(9216, 2048, 16, 2, 256, 32) ==
                  route::QkvEpilogue::kNone,
          "16-head epilogue checks kv heads, head dim and rotary");
  for (std::uint64_t m : {12288ULL, 16384ULL})
    for (std::uint64_t k : {2048ULL, 2560ULL})
      for (std::uint64_t ch : {8192ULL, 10240ULL})
        Require(route::SsmFusedConv(m, k, ch) ==
                    (m == 16384 && k == 2560 && ch == 10240),
                "ssm conv gate");
  for (std::uint64_t m : {12288ULL, 16384ULL})
    for (std::uint64_t k : {2048ULL, 2560ULL})
      for (std::uint64_t ch : {8192ULL, 10240ULL})
        Require(
            route::SsmFusedConvKernel(m, k, ch) ==
                (m == 16384 && k == 2560 && ch == 10240 ? route::SsmConv::kFlash
                 : m == 12288 && k == 2048 && ch == 8192
                     ? route::SsmConv::kQwen4
                     : route::SsmConv::kNone),
            "ssm conv kernel");
  Require(route::SsmOutHalf(2560, 6144) && !route::SsmOutHalf(2048, 4096) &&
              !route::SsmOutHalf(2560, 4096) && !route::SsmOutHalf(2048, 6144),
          "ssm out gate");
  Require(
      route::SsmOutF16Kernel(2560, 6144) == route::SsmOutF16::kRowGroup5 &&
          route::SsmOutF16Kernel(2048, 4096) == route::SsmOutF16::kRowGroup4 &&
          route::SsmOutF16Kernel(2560, 4096) == route::SsmOutF16::kNone &&
          route::SsmOutF16Kernel(2048, 6144) == route::SsmOutF16::kNone,
      "ssm out kernel");
  Require(route::RoutedWmmaDown(gufo::core::GgmlType::kQ8_0) ==
                  route::RoutedDown::kShared &&
              route::RoutedWmmaDown(gufo::core::GgmlType::kQ5_1) ==
                  route::RoutedDown::kShared &&
              route::RoutedWmmaDown(gufo::core::GgmlType::kQ5_K) ==
                  route::RoutedDown::kQ5K &&
              route::RoutedWmmaDown(gufo::core::GgmlType::kQ4_K) ==
                  route::RoutedDown::kNone &&
              route::RoutedWmmaDown(gufo::core::GgmlType::kQ6_K) ==
                  route::RoutedDown::kNone,
          "routed WMMA down formats");
  Require(route::W8A8Wave64OutProjection(1024, 2560, 6144) &&
              !route::W8A8Wave64OutProjection(1023, 2560, 6144) &&
              !route::W8A8Wave64OutProjection(1024, 2048, 4096),
          "wave64 gate");
  Require(route::WmmaPrefillContextLimit(24, 2, 256, 4) == 262144 &&
              route::WmmaPrefillContextLimit(16, 2, 256, 4) == 262144 &&
              route::WmmaPrefillContextLimit(32, 2, 256, 4) == 0 &&
              route::WmmaPrefillContextLimit(16, 4, 256, 4) == 0 &&
              route::WmmaPrefillContextLimit(24, 2, 256, 8) == 0 &&
              route::WmmaPrefillContextLimit(24, 4, 256, 4) == 0 &&
              route::WmmaPrefillContextLimit(24, 2, 128, 4) == 0,
          "wmma gate");
  Require(
      route::WmmaPrefillKernel(24, 2, 256, 4) == route::WmmaPrefill::kHeads24 &&
          route::WmmaPrefillKernel(16, 2, 256, 4) ==
              route::WmmaPrefill::kHeads16 &&
          route::WmmaPrefillKernel(16, 2, 256, 8) ==
              route::WmmaPrefill::kNone &&
          route::WmmaPrefillKernel(16, 2, 128, 4) ==
              route::WmmaPrefill::kNone &&
          route::WmmaPrefillKernel(12, 2, 256, 4) == route::WmmaPrefill::kNone,
      "wmma kernel choice");
  Require(route::BlasLtOwnsHiddenK(2560, 2560) &&
              !route::BlasLtOwnsHiddenK(2048, 2560) &&
              route::BlasLtOwnsHiddenK(2048, 2048) &&
              !route::BlasLtOwnsHiddenK(2560, 2048) &&
              !route::BlasLtOwnsHiddenK(0, 0),
          "blaslt ownership");
}

void CheckRowGroups() {
  // The grouped raster order has no remainder handling.
  Require(route::RowTilesDivide(10240, 8) && route::RowTilesDivide(2560, 5) &&
              route::RowTilesDivide(2560, 2),
          "Flash-Next row groups must divide");
  // Qwen4: eight tiles of 256 rows (out projection, shared down) do not
  // divide by five; the HC up projection's 32 tiles divide by eight.
  Require(!route::RowTilesDivide(2048, 5) && route::RowTilesDivide(2048, 2) &&
              route::RowTilesDivide(8192, 8) && !route::RowTilesDivide(0, 1) &&
              !route::RowTilesDivide(100, 1) && !route::RowTilesDivide(256, 0),
          "row group divisibility");
}

void CheckFlashNext() {
  const qfn::Config c = FlashNext();
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  // Derived tensor shapes: attn_qkv 13312 x 2560, ssm_in 16384 x 2560,
  // HC down 320 x 10240.
  Require(c.HcDim() == 10240 && c.SsmConvChannels() == 10240 &&
              2 * c.AttentionQDim() + 2 * c.AttentionKvDim() == 13312 &&
              c.SsmConvChannels() + c.SsmValueDim() == 16384,
          "Flash-Next tensor shapes");
  Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2560Rank320,
          "Flash-Next fused HC mixer (2560/320)");
  Require(p.hc_projection == route::HcProjection::kRowGroup8,
          "Flash-Next HcDownF16Gemm + HcMixF16Gemm");
  Require(p.hc_down_deep_f16, "Flash-Next HcDownSiluF16 deep steps");
  Require(p.hc_down_silu_q8, "Flash-Next HcDownSiluQ8_1");
  Require(p.hc_down_mmq_special, "Flash-Next mmq 320 x 10240 routes");
  Require(p.wide_batch == route::WideBatch::kFlashNextShapes,
          "Flash-Next keeps its tuned batch chunk shapes");
  Require(p.hc_up_tile == DenseF16Tile::kHcUpGrouped8,
          "Flash-Next HC up row group 8");
  Require(p.attention_qkv_epilogue == route::QkvEpilogue::kHeads24,
          "Flash-Next QKV epilogue");
  Require(p.ssm_fused_conv == route::SsmConv::kFlash,
          "Flash-Next SSM fused conv");
  Require(p.ssm_out_half == route::SsmOutF16::kRowGroup5,
          "Flash-Next SSM out half route");
  Require(p.ssm_out_tile == DenseF16Tile::kOutProjGrouped5,
          "Flash-Next out projection row group 5");
  Require(p.shared_down_tile == DenseF16Tile::kSharedDownGrouped2,
          "Flash-Next shared down row group 2");
  Require(p.w8a8_wave64_out_projection, "Flash-Next wave64 out projection");
  Require(p.wmma_context_limit == 262144, "Flash-Next WMMA 262144 tokens");
  Require(p.wmma_prefill == route::WmmaPrefill::kHeads24,
          "Flash-Next WMMA 24-head kernel");
  Require(p.blaslt_owns_hidden_k, "Flash-Next blaslt k == 2560");
  Require(p.routed_down_by_expert, "Flash-Next routed down K == 640");
}

void CheckQwen4() {
  const qfn::Config c = Qwen4();
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  Require(c.HcDim() == 8192 && c.SsmConvChannels() == 8192 &&
              2 * c.AttentionQDim() + 2 * c.AttentionKvDim() == 9216 &&
              c.SsmConvChannels() + c.SsmValueDim() == 12288 &&
              c.SsmValueDim() == 4096,
          "Qwen4 tensor shapes");
  // Every route written for the Flash-Next dimensions only is off.
  Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2048Rank256,
          "Qwen4 fused HC mixer (2048/256, qwen4/hc_mix_fused.hip.cpp)");
  Require(p.hc_projection == route::HcProjection::kRowGroup32,
          "Qwen4 fused HC projection with the 32-tile mixer");
  Require(!p.hc_down_deep_f16, "Qwen4 HcDownSiluF16 deep steps must be off");
  Require(!p.hc_down_silu_q8, "Qwen4 HcDownSiluQ8_1 must be off");
  Require(!p.hc_down_mmq_special, "Qwen4 mmq 320 x 10240 must be off");
  Require(p.hc_up_tile == DenseF16Tile::kGeneric, "Qwen4 HC up is plain");
  Require(p.attention_qkv_epilogue == route::QkvEpilogue::kHeads16,
          "Qwen4 16-head QKV epilogue");
  Require(p.ssm_fused_conv == route::SsmConv::kQwen4,
          "Qwen4 SSM fused conv over 8192 channels");
  Require(p.ssm_out_half == route::SsmOutF16::kRowGroup4,
          "Qwen4 SSM out F16 route, four row tiles");
  Require(p.ssm_out_tile == DenseF16Tile::kGeneric,
          "Qwen4 out projection must not use row group 5");
  Require(p.shared_down_tile == DenseF16Tile::kGeneric,
          "Qwen4 shared down is plain");
  Require(!p.w8a8_wave64_out_projection, "Qwen4 wave64 route must be off");
  // Imported upstream kernels (kernels/rocm/qwen4/).
  Require(p.wmma_prefill == route::WmmaPrefill::kHeads16 &&
              p.wmma_context_limit == 262144,
          "Qwen4 WMMA prefill takes the 16-head kernel");
  Require(p.blaslt_owns_hidden_k, "Qwen4 owns its hidden-size K");
  Require(route::BlasLtOwnsHiddenK(2048, c.hidden_size) &&
              !route::BlasLtOwnsHiddenK(2560, c.hidden_size),
          "Qwen4 blaslt ownership follows its hidden size");
  Require(p.routed_down_by_expert, "Qwen4 routed down K == 512 by expert");
  // Shapes a Qwen4 tensor can have never select a tuned tile or chunk.
  for (std::uint64_t m : {2048ULL, 4096ULL, 8192ULL, 9216ULL, 12288ULL})
    for (std::uint64_t k : {256ULL, 512ULL, 2048ULL, 4096ULL, 8192ULL})
      Require(route::DenseF16WideTile(m, k, 4096) == DenseF16Tile::kGeneric,
              "Qwen4 shape selected a tuned DenseF16 tile");
  // Q8_0 batch projections: every matrix of at least 256 rows takes the
  // 32-row tiles, 48 for 33..48 rows of a K 2048 matrix of >= 8192 rows
  // (upstream batch.cpp@816c2f8a).
  Require(p.wide_batch == route::WideBatch::kTallMatrices,
          "Qwen4 takes upstream's batch chunk rule");
  for (std::uint32_t rows : {0U, 8U, 64U, 255U, 256U, 2048U, 8192U, 9216U})
    for (std::uint32_t cols : {256U, 512U, 2048U, 4096U, 8192U})
      for (std::uint32_t batch : {9U, 32U, 33U, 48U, 49U, 2047U}) {
        const std::uint32_t want =
            rows < 256                                                    ? 8U
            : (cols == 2048 && rows >= 8192 && batch > 32 && batch <= 48) ? 48U
                                                                          : 32U;
        Require(route::WideBatchChunk(p.wide_batch, c.hidden_size, rows, cols,
                                      batch, 8) == want,
                "Qwen4 batch chunk differs from upstream's rule");
      }
}

// The config-level fields the executor stores (Executor::routes) and its call
// sites read: each equals the call the runtime made before it stored them.
void CheckStoredRoutes(const qfn::Config& c) {
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  Require(p.fused_hc_mixer ==
              route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
          "stored fused HC mixer equals executor_hc.cpp's former call");
  Require(p.hc_projection == route::HcFusedProjectionKernel(
                                 c.hc_count, c.hidden_size, c.hc_low_rank),
          "stored HC projection equals executor_hc.cpp's former call");
  Require(p.wide_batch == route::WideBatchRule(c.hidden_size),
          "stored batch chunk rule follows the hidden size");
  // attention.hip.cpp WmmaCausalAttentionContextLimit, which the runtime
  // called before, returns this value (static_assert there).
  Require(p.wmma_context_limit ==
              route::WmmaPrefillContextLimit(c.num_heads, c.num_kv_heads,
                                             c.head_dim, c.compress_ratio),
          "stored WMMA limit equals the former call");
}

bool SameDims(const qfn::ProfileDims& a, const qfn::ProfileDims& b) {
  return a.layers == b.layers && a.hidden == b.hidden &&
         a.hc_low_rank == b.hc_low_rank && a.heads == b.heads &&
         a.ssm_v_heads == b.ssm_v_heads && a.experts == b.experts &&
         a.experts_used == b.experts_used && a.expert_ff == b.expert_ff &&
         a.shared_expert_ff == b.shared_expert_ff &&
         a.ple_head_dim == b.ple_head_dim;
}

// The whole profile table (profiles.hpp), field by field. Changing a value
// here changes what a profile loads, how it uploads or how it drafts.
void CheckProfileTable() {
  using gufo::tokenization::ChatTemplateFamily;
  Require(qfn::kProfiles.size() == 2, "two profiles");

  const qfn::ProfileTraits flash = qfn::Traits(qfn::Profile::kFlashNext);
  Require(flash.name == "flash-next" &&
              qfn::ProfileName(qfn::Profile::kFlashNext) == "flash-next",
          "Flash-Next name");
  Require(SameDims(flash.dims, {.layers = 48,
                                .hidden = 2560,
                                .hc_low_rank = 320,
                                .heads = 24,
                                .ssm_v_heads = 48,
                                .experts = 512,
                                .experts_used = 10,
                                .expert_ff = 640,
                                .shared_expert_ff = 640,
                                .ple_head_dim = 160}),
          "Flash-Next dimensions");
  // The deployed numerics: changing either flag changes production output.
  Require(!flash.precision.router_f32, "Flash-Next router stays F16");
  Require(!flash.precision.bf16_matrices_as_f16,
          "Flash-Next keeps BF16 weights as BF16");
  Require(flash.kernels_qualified, "Flash-Next kernels are qualified");
  Require(flash.chat_family == ChatTemplateFamily::kQwen38,
          "Flash-Next formats Qwen3.8 prompts");
  Require(
      flash.mtp_costs == &qfn::kFlashNextMtpCosts && flash.mtp_costs_measured,
      "Flash-Next prices drafts with its measured table");

  const qfn::ProfileTraits q4 = qfn::Traits(qfn::Profile::kQwen4_35bA3b);
  Require(q4.name == "qwen4-35b-a3b" &&
              qfn::ProfileName(qfn::Profile::kQwen4_35bA3b) == "qwen4-35b-a3b",
          "Qwen4 name");
  Require(SameDims(q4.dims, {.layers = 40,
                             .hidden = 2048,
                             .hc_low_rank = 256,
                             .heads = 16,
                             .ssm_v_heads = 32,
                             .experts = 256,
                             .experts_used = 8,
                             .expert_ff = 512,
                             .shared_expert_ff = 512,
                             .ple_head_dim = 128}),
          "Qwen4 dimensions");
  Require(!q4.precision.router_f32,
          "Qwen4 router runs F16 (upstream's numerics, measured)");
  Require(q4.precision.bf16_matrices_as_f16,
          "Qwen4 BF16 matrices must run with F16 activations");
  Require(q4.kernels_qualified, "Qwen4 kernels are qualified");
  Require(q4.chat_family == ChatTemplateFamily::kQwen4,
          "Qwen4 formats Qwen4 prompts");
  // Unmeasured on Qwen4: the Flash-Next table, marked as such.
  Require(q4.mtp_costs == &qfn::kFlashNextMtpCosts && !q4.mtp_costs_measured,
          "Qwen4 borrows the Flash-Next MTP table, unmeasured");

  // Corners of the measured table, so an edit of its values shows here.
  const qfn::MtpCostTable& t = qfn::kFlashNextMtpCosts;
  Require(t.cycle_ms[0][0][0] == 35.2F && t.cycle_ms[0][4][7] == 338.7F &&
              t.cycle_ms[2][0][0] == 36.2F && t.cycle_ms[2][4][7] == 377.8F &&
              t.sampled_subset_ms[0][0] == 35.3F &&
              t.sampled_subset_ms[2][7] == 85.1F,
          "Flash-Next MTP cost table values");
}

}  // namespace

// Upload formats (route::UploadEncodingFor): decided by role and stored
// format only; a no-op for every format the kernels read as stored.
void CheckUploadEncoding() {
  using gufo::core::GgmlType;
  using route::UploadEncoding;
  using route::UploadRole;
  const auto enc = route::UploadEncodingFor;
  // UD-Q4_K_XL: IQ4_NL embedding, Q6_K head and Q6_K down experts.
  Require(enc(UploadRole::kTokenEmbedding, GgmlType::kIQ4_NL) ==
              UploadEncoding::kQ8_0,
          "IQ4_NL embedding -> Q8_0");
  Require(enc(UploadRole::kOutputHead, GgmlType::kQ6_K) ==
              UploadEncoding::kNativeQ6K,
          "Q6_K head -> native kernel");
  Require(
      enc(UploadRole::kOutputHead, GgmlType::kIQ4_NL) == UploadEncoding::kQ8_0,
      "IQ4_NL head -> Q8_0");
  Require(
      enc(UploadRole::kRoutedExperts, GgmlType::kQ6_K) == UploadEncoding::kQ8_0,
      "Q6_K experts -> Q8_0");
  Require(enc(UploadRole::kTokenEmbedding, GgmlType::kQ6_K) ==
              UploadEncoding::kQ8_0,
          "Q6_K embedding -> Q8_0");
  // Every format the Flash-Next packs and Qwen4 UD-Q8_K_XL contain in these
  // roles uploads as stored: token_embd / output Q8_0 (BF16, F16, F32 also
  // read), routed banks Q4_K, Q5_K, Q5_1, Q8_0.
  for (const auto role : {UploadRole::kTokenEmbedding, UploadRole::kOutputHead})
    for (const auto type :
         {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32})
      Require(enc(role, type) == UploadEncoding::kAsStored,
              "vocabulary formats the kernels read are not touched");
  for (const auto type :
       {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ5_1, GgmlType::kQ8_0})
    Require(enc(UploadRole::kRoutedExperts, type) == UploadEncoding::kAsStored,
            "routed formats the kernels read are not touched");
  // Formats no kernel of the role reads, without a re-encoding: refused.
  Require(enc(UploadRole::kRoutedExperts, GgmlType::kIQ4_NL) ==
                  UploadEncoding::kUnsupported &&
              enc(UploadRole::kRoutedExperts, GgmlType::kBF16) ==
                  UploadEncoding::kUnsupported &&
              enc(UploadRole::kOutputHead, GgmlType::kQ4_K) ==
                  UploadEncoding::kUnsupported &&
              enc(UploadRole::kTokenEmbedding, GgmlType::kQ5_K) ==
                  UploadEncoding::kUnsupported,
          "undecodable formats are refused");
  // Every format the binder accepts has an upload for its role.
  for (const auto type : route::kVocabMatrixFormats)
    for (const auto role :
         {UploadRole::kTokenEmbedding, UploadRole::kOutputHead})
      Require(enc(role, type) != UploadEncoding::kUnsupported,
              "accepted vocabulary formats upload");
  for (const auto type : route::kRoutedExpertFormats)
    Require(
        enc(UploadRole::kRoutedExperts, type) != UploadEncoding::kUnsupported,
        "accepted routed formats upload");
  // Dense and HC mixer matrices: the dense kernels' formats as stored; the
  // Q5_K (and Q6_K) matrices of UD-Q4_K_XL's MTP block re-encoded to Q8_0;
  // every format the binder accepts has an upload; no other K-quant.
  for (const auto type :
       {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32})
    Require(enc(UploadRole::kDenseMatrix, type) == UploadEncoding::kAsStored,
            "dense formats the kernels read are not touched");
  Require(
      enc(UploadRole::kDenseMatrix, GgmlType::kQ5_K) == UploadEncoding::kQ8_0 &&
          enc(UploadRole::kDenseMatrix, GgmlType::kQ6_K) ==
              UploadEncoding::kQ8_0,
      "Q5_K / Q6_K dense matrices -> Q8_0");
  Require(enc(UploadRole::kDenseMatrix, GgmlType::kQ4_K) ==
                  UploadEncoding::kUnsupported &&
              enc(UploadRole::kDenseMatrix, GgmlType::kIQ4_NL) ==
                  UploadEncoding::kUnsupported,
          "undecodable dense formats are refused");
  for (const auto type : route::kDenseMatrixFormats) {
    const auto e = enc(UploadRole::kDenseMatrix, type);
    Require(e == UploadEncoding::kAsStored || e == UploadEncoding::kQ8_0,
            "accepted dense formats upload as stored or as Q8_0");
    Require(e != UploadEncoding::kQ8_0 || qfn::CanEncodeQ8_0(type),
            "every dense re-encoding has a host encoder");
  }
  // HC inject rows reach the device as F32 (the fused inject kernels read
  // nothing else): F32 as stored, every other accepted format decoded.
  Require(
      enc(UploadRole::kHcInject, GgmlType::kF32) == UploadEncoding::kAsStored,
      "F32 inject rows are not touched");
  for (const auto type : {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                          GgmlType::kQ5_K, GgmlType::kQ6_K}) {
    Require(enc(UploadRole::kHcInject, type) == UploadEncoding::kF32,
            "inject rows decoded to F32");
    Require(qfn::CanDecodeF32(type), "every inject decoding has a decoder");
  }
  Require(enc(UploadRole::kHcInject, GgmlType::kQ4_K) ==
              UploadEncoding::kUnsupported,
          "undecodable inject formats are refused");
  // The Q8_0 copy of a native Q6_K head only exists for a draft head.
  Require(route::NeedsQ8DraftHeadCopy(UploadEncoding::kNativeQ6K, true) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kNativeQ6K, false) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kAsStored, true) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kQ8_0, true),
          "Q8_0 head copy only for a native Q6_K head with a draft head");
}

int main() {
  try {
    CheckProfileTable();
    CheckLegacyEquivalence();
    CheckRowGroups();
    CheckFlashNext();
    CheckQwen4();
    CheckStoredRoutes(FlashNext());
    CheckStoredRoutes(Qwen4());
    CheckUploadEncoding();
  } catch (const std::exception& e) {
    std::cerr << "route_policy_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "route_policy_test: ok\n";
  return 0;
}
