// Route decisions of the specialized kernels (route_policy.hpp). The rules
// are stated as kernel requirements, instance tables and measured choices;
// this test pins the full decision set both profiles take on their real
// tensor shapes to the exact-dimension predicates the header had before
// (namespace legacy, copied from route_policy.hpp@15427505d), and checks
// the decisions a third geometry gets from the general rules.

#include "src/models/qwen4exp/route_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/families/decoder/execution_policy.hpp"
#include "src/families/decoder/moe.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/families/decoder/recurrent.hpp"
#include "src/families/decoder/residual.hpp"
#include "src/families/qwen/dflash/target_formats.hpp"
#include "src/kernels/rocm/gemm/prefill_tile.hpp"
#include "src/kernels/rocm/moe/formats.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/models/qwen4exp/adaptation.hpp"
#include "src/models/qwen4exp/mtp_costs.hpp"
#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/batch_plan.hpp"
#include "tests/support/launch_plan.hpp"

namespace decoder = gufo::families::decoder;
namespace qfn = gufo::models::qwen4exp;
namespace route = qfn::route;
struct MatrixShape {
  std::uint32_t rows, cols;
};

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::Config FlashNext() {
  qfn::Config c;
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

/// A different decoder geometry: hidden 3072, rank 384, 32 query heads, 64
/// DeltaNet value heads, expert FF 768.
qfn::Config Synthetic() {
  qfn::Config c = FlashNext();
  c.hidden_size = 3072;
  c.hc_low_rank = 384;
  c.num_heads = 32;
  c.ssm_num_v_heads = 64;
  c.ssm_inner_size = 8192;
  c.expert_ff = 768;
  c.shared_expert_ff = 768;
  return c;
}

/// Hidden 3072 and rank 384 with Qwen4's head and DeltaNet geometry: the
/// compiled 16-head and 8192-channel instances at another K.
qfn::Config SyntheticQwen4Heads() {
  qfn::Config c = Qwen4();
  c.hidden_size = 3072;
  c.hc_low_rank = 384;
  return c;
}

// The predicates of route_policy.hpp before the shape rules (15427505d),
// verbatim in substance: the exact Flash-Next / Qwen4 dimension tests.
namespace legacy {

bool HcDownF16Tiles(std::uint32_t rows, std::uint32_t cols) {
  return (rows == 320 && cols == 10240) || (rows == 256 && cols == 8192);
}

bool W8A8Wave64OutProjection(std::uint64_t batch, std::uint64_t m,
                             std::uint64_t k) {
  return batch >= 1024 && m == 2560 && k == 6144;
}

route::WmmaPrefill WmmaPrefillKernel(std::uint32_t heads,
                                     std::uint32_t kv_heads,
                                     std::uint32_t head_dim,
                                     std::uint32_t ratio) {
  if (kv_heads != 2 || head_dim != 256 || ratio != 4)
    return route::WmmaPrefill::kNone;
  if (heads == 24)
    return route::WmmaPrefill::kGroup12;
  if (heads == 16)
    return route::WmmaPrefill::kGroup8;
  return route::WmmaPrefill::kNone;
}

}  // namespace legacy

/// The weight shapes (rows x K) a Config's dense, HC and expert matrices
/// have, plus the transposed and K-only variants a launch can see.
std::vector<MatrixShape> TensorShapes(const qfn::Config& c) {
  const std::uint32_t h = c.hidden_size;
  const std::uint32_t qkv = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  const std::uint32_t ssm_in = c.SsmConvChannels() + c.SsmValueDim();
  return {
      {qkv, h},                                   // attn_qkv
      {c.AttentionQDim(), h},                     // attn_q (EXL3 split)
      {c.AttentionKvDim(), h},                    // attn_k / attn_v
      {h, c.AttentionQDim()},                     // attn_output
      {ssm_in, h},                                // ssm_in (qkv|z)
      {c.SsmConvChannels(), h},                   // ssm qkv alone
      {c.SsmValueDim(), h},                       // ssm z alone
      {2 * c.ssm_num_v_heads, h},                 // alpha/beta
      {h, c.SsmValueDim()},                       // ssm_out
      {c.hc_low_rank, c.HcDim()},                 // HC down
      {c.HcDim(), c.hc_low_rank},                 // HC up
      {c.hc_count, c.HcDim()},                    // HC inject
      {c.num_experts, h},                         // router
      {c.num_experts + 1, h},                     // router + shared gate
      {c.shared_expert_ff, h},                    // shared gate / up
      {2 * c.shared_expert_ff, h},                // shared gate|up
      {h, c.shared_expert_ff},                    // shared down
      {c.expert_ff, h},                           // routed gate / up
      {h, c.expert_ff},                           // routed down
      {c.indexer_heads * c.indexer_head_dim, h},  // indexer q
      {c.indexer_head_dim, h},                    // indexer k
      {h, 2 * h},                                 // MTP eh_proj
      {h, h},                                     // eh_proj halves
  };
}

/// The values the shape-level predicates take on a Config's bound tensors
/// (the launch sites ask with these shapes; RoutePolicy stores only the
/// config-level decisions).
struct ShapeRoutes {
  bool hc_down_deep_f16;
  bool hc_down_silu_q8;
  bool attention_qkv_epilogue;
  bool ssm_fused_conv;
  bool ssm_out_half;
  bool w8a8_wave64_out_projection;
};

ShapeRoutes ShapeRoutesFor(const qfn::Config& c) {
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t qkv_rows = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  return {
      route::HcDownSiluF16Supported(c.hc_count, c.hc_low_rank, c.hc_low_rank,
                                    hc_dim),
      route::HcDownSiluQ8(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim),
      route::AttentionQkvEpilogueSupported(qkv_rows, c.hidden_size, c.num_heads,
                                           c.num_kv_heads, c.head_dim,
                                           c.rotary_dim),
      route::SsmFusedConvSupported(c.SsmConvChannels() + c.SsmValueDim(),
                                   c.hidden_size, c.SsmConvChannels()),
      route::SsmOutF16Supported(c.hidden_size, c.SsmValueDim()),
      gufo::hip::w8a8::SelectTile(1024, c.hidden_size, c.AttentionQDim()) ==
          gufo::hip::w8a8::Tile::kWave64Rows,
  };
}

// Every decision both profiles took before equals the one they take now:
// the config-level policy, and each shape-level predicate at every tensor
// shape and pass width the model can launch.
void CheckPinned(const qfn::Config& c, const char* name) {
  const std::string tag = std::string(name) + ": ";
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  const ShapeRoutes sr = ShapeRoutesFor(c);
  const std::uint32_t h = c.hidden_size;
  const std::uint32_t r = c.hc_low_rank;
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t qkv = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  // Config-level fields, as the former RoutePolicyFor computed them.
  Require(route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
          tag + "fused HC mixer");
  Require(route::HcFusedProjectionSupported(c.hc_count, c.hidden_size,
                                            c.hc_low_rank) &&
              sr.hc_down_deep_f16,
          tag + "four-stream HC projections");
  Require(sr.hc_down_silu_q8 ==
              (r > 0 && r % 32 == 0 && hc_dim > 0 && hc_dim % 32 == 0),
          tag + "HC down SiLU Q8");

  Require(sr.attention_qkv_epilogue && sr.ssm_fused_conv && sr.ssm_out_half,
          tag + "dense epilogues");
  Require(sr.w8a8_wave64_out_projection ==
              legacy::W8A8Wave64OutProjection(1024, h, c.SsmValueDim()),
          tag + "wave64");
  Require(
      p.wmma_prefill == legacy::WmmaPrefillKernel(c.num_heads, c.num_kv_heads,
                                                  c.head_dim, c.compress_ratio),
      tag + "WMMA prefill");
  Require(p.wmma_context_limit ==
              (p.wmma_prefill != route::WmmaPrefill::kNone ? 262144U : 0U),
          tag + "WMMA limit");

  // Launch-site predicates at every tensor shape and pass width.
  for (const MatrixShape s : TensorShapes(c)) {
    const auto at = tag + std::to_string(s.rows) + "x" + std::to_string(s.cols);
    Require(route::HcDownF16Tiles(s.rows, s.cols) ==
                    legacy::HcDownF16Tiles(s.rows, s.cols) ||
                !(s.rows == r && s.cols == hc_dim),
            at + "HcDownF16Tiles at the HC down shape");
    Require(
        route::HcDownSiluQ8(c.hc_count, r, s.rows, s.cols) ==
            (s.rows == r && r > 0 && r % 32 == 0 && s.cols && s.cols % 32 == 0),
        at + "HC down SiLU Q8");
    Require(route::AttentionQkvEpilogueSupported(
                s.rows, s.cols, c.num_heads, c.num_kv_heads, c.head_dim,
                c.rotary_dim) == (s.rows == qkv && s.cols && s.cols % 32 == 0),
            at + "stacked QKV epilogue shape");
  }
  // HcDownF16Gemm at the real HC down shape (the only shape it is called
  // with), and the launchers' own questions.
  Require(route::HcDownF16Tiles(r, hc_dim) == legacy::HcDownF16Tiles(r, hc_dim),
          tag + "HcDownF16Tiles");
}

// The measured tables keep their former shapes exactly, at any shape.
void CheckMeasuredTables() {
  using namespace gufo::hip::w8a8;
  Require(SelectTile(1023, 1536, 3584) != Tile::kWave64Rows &&
              SelectTile(1024, 1536, 3584) == Tile::kWave64Rows &&
              SelectTile(1024, 1537, 3584) != Tile::kWave64Rows &&
              SelectTile(1024, 1536, 3072) != Tile::kWave64Rows &&
              SelectTile(96, 2048, 1024) == Tile::kWave64Square &&
              SelectTile(1, 33, 32) == Tile::kMedium &&
              SelectTile(9, 33, 32) == Tile::kMedium &&
              SelectTile(96, 512, 32) == Tile::kNarrow &&
              SelectTile(96, 513, 32) == Tile::kWide,
          "W8A8 tiles follow token count, alignment and reduction depth");
}

// The routes each profile takes (the values the pinned check equates with
// the former predicates), named.
void CheckFlashNext() {
  const qfn::Config c = FlashNext();
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  const ShapeRoutes sr = ShapeRoutesFor(c);
  Require(c.HcDim() == 10240 && c.SsmConvChannels() == 10240 &&
              2 * c.AttentionQDim() + 2 * c.AttentionKvDim() == 13312 &&
              c.SsmConvChannels() + c.SsmValueDim() == 16384,
          "Flash-Next tensor shapes");
  Require(route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
          "Flash-Next fused HC mixer (2560/320)");
  Require(route::HcFusedProjectionSupported(c.hc_count, c.hidden_size,
                                            c.hc_low_rank),
          "Flash-Next HcDownF16Gemm + HcMixF16Gemm");
  Require(sr.hc_down_deep_f16 && sr.hc_down_silu_q8,
          "Flash-Next 320 x 10240 decode HC down kernels");

  Require(sr.attention_qkv_epilogue, "Flash-Next QKV epilogue");
  Require(sr.ssm_fused_conv, "Flash-Next SSM fused conv");
  Require(sr.ssm_out_half, "Flash-Next SSM out half route");
  Require(sr.w8a8_wave64_out_projection, "Flash-Next wave64 out projection");
  Require(p.wmma_prefill == route::WmmaPrefill::kGroup12 &&
              p.wmma_context_limit == 262144,
          "Flash-Next WMMA 24-head kernel, 262144 tokens");
}

void CheckQwen4() {
  const qfn::Config c = Qwen4();
  const route::RoutePolicy p = route::RoutePolicyFor(c);
  const ShapeRoutes sr = ShapeRoutesFor(c);
  Require(c.HcDim() == 8192 && c.SsmConvChannels() == 8192 &&
              2 * c.AttentionQDim() + 2 * c.AttentionKvDim() == 9216 &&
              c.SsmConvChannels() + c.SsmValueDim() == 12288 &&
              c.SsmValueDim() == 4096,
          "Qwen4 tensor shapes");
  Require(route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
          "Qwen4 fused HC mixer (2048/256)");
  Require(route::HcFusedProjectionSupported(c.hc_count, c.hidden_size,
                                            c.hc_low_rank),
          "Qwen4 fused HC projection with the 32-tile mixer");
  Require(sr.hc_down_deep_f16 && sr.hc_down_silu_q8,
          "256 x 8192 uses the shared Q8 epilogue");
  Require(sr.attention_qkv_epilogue, "Qwen4 16-head QKV epilogue");
  Require(sr.ssm_fused_conv, "Qwen4 SSM fused conv over 8192 channels");
  Require(sr.ssm_out_half, "Qwen4 SSM out F16 route, four row tiles");
  Require(!sr.w8a8_wave64_out_projection, "Qwen4 wave64 route must be off");
  Require(p.wmma_prefill == route::WmmaPrefill::kGroup8 &&
              p.wmma_context_limit == 262144,
          "Qwen4 WMMA prefill takes the 16-head kernel");
  using gufo::hip::gemm::PreferTiledProjection;
  Require(PreferTiledProjection(513, 3072) && PreferTiledProjection(96, 96) &&
              !PreferTiledProjection(3072, 513) &&
              !PreferTiledProjection(40, 77),
          "prepared 16-bit backend follows K16 alignment and projection aspect "
          "ratio");
}

// A geometry without a profile gets every route whose kernel is written for
// its shapes, and the generic route where only a fixed-dimension instance
// exists.
void CheckSynthetic() {
  using gufo::hip::gemm::PrefillTile;
  using gufo::hip::gemm::SelectPrefillTile;
  Require(SelectPrefillTile(65, 896, 3584, 48, true, true) ==
                  PrefillTile::kCompact &&
              SelectPrefillTile(1536, 896, 3584, 48, true, true) ==
                  PrefillTile::kCompact &&
              SelectPrefillTile(1536, 896, 3584, 16, true, true) ==
                  PrefillTile::kWideHalf &&
              SelectPrefillTile(1536, 896, 3584, 48, false, true) ==
                  PrefillTile::kWideHalf &&
              SelectPrefillTile(1024, 1536, 3584, 24, true, false) ==
                  PrefillTile::kWeightReuse &&
              SelectPrefillTile(63, 896, 3584, 48, true, true) ==
                  PrefillTile::kNarrow,
          "prefill tiles follow reduction depth, tile count and device CUs");
  {
    const qfn::Config c = Synthetic();
    const route::RoutePolicy p = route::RoutePolicyFor(c);
    const ShapeRoutes sr = ShapeRoutesFor(c);
    Require(c.HcDim() == 12288 && c.SsmValueDim() == 8192 &&
                c.SsmConvChannels() == 12288,
            "synthetic tensor shapes");
    // Generic kernels: legal shapes take them.
    Require(route::HcDownF16Tiles(384, 12288),
            "rank 384 x K 12288 HC down is whole 64-row tiles");
    Require(route::HcFusedProjectionSupported(c.hc_count, c.hidden_size,
                                              c.hc_low_rank),
            "48 up tiles: eight-tile groups");
    Require(sr.ssm_out_half,
            "3072-row SSM out: twelve tiles in groups of four");

    // Fixed-dimension instances: none for these dimensions.
    Require(!route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
            "no fused decode mixer for 3072 / 384");
    Require(sr.hc_down_deep_f16 && sr.hc_down_silu_q8,
            "aligned 384 x 12288 uses the shared Q8 epilogue");
    Require(sr.attention_qkv_epilogue, "32-head QKV epilogue");
    Require(sr.ssm_fused_conv, "12288-channel SSM convolution");
    Require(p.wmma_prefill == route::WmmaPrefill::kGroup8 &&
                p.wmma_context_limit == route::kWmmaMaskTokens,
            "32 query heads partition into complete WMMA groups");
    Require(sr.w8a8_wave64_out_projection,
            "3072 x 8192 has the alignment and reduction depth for wave64");
  }
  {
    // The 16-head QKV epilogue, 16-head WMMA prefill and the 8192-channel
    // SSM conv fix only their head and channel counts: another hidden size
    // (K 3072) keeps them.
    const qfn::Config c = SyntheticQwen4Heads();
    const route::RoutePolicy p = route::RoutePolicyFor(c);
    const ShapeRoutes sr = ShapeRoutesFor(c);
    Require(sr.attention_qkv_epilogue, "16-head QKV epilogue at K 3072");
    Require(sr.ssm_fused_conv, "8192-channel SSM conv at K 3072");
    Require(p.wmma_prefill == route::WmmaPrefill::kGroup8,
            "16-head WMMA prefill at hidden 3072");
    Require(route::HcFusedProjectionSupported(c.hc_count, c.hidden_size,
                                              c.hc_low_rank) &&
                sr.ssm_out_half,
            "generic HC pair and SSM out at hidden 3072");
    Require(!route::FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank),
            "fused decode mixer exceeds its register row");
  }
  Require(route::FusedHcMixer(4, 1536, 224) &&
              !route::FusedHcMixer(4, 1535, 224) &&
              !route::FusedHcMixer(3, 1536, 224) &&
              !route::FusedHcMixer(4, 1536, 223),
          "HC row and rank tile alignment");
  // Legality edges of the rules.
  Require(!route::HcDownF16Tiles(352, 10240) &&
              !route::HcDownF16Tiles(320, 10248) &&
              !route::HcDownF16Tiles(0, 10240) && route::HcDownF16Tiles(64, 32),
          "HcDownF16Tiles needs rows % 64 and K % 32");
  Require(route::HcFusedProjectionSupported(4, 1088, 256) &&
              !route::HcFusedProjectionSupported(2, 2560, 320) &&
              !route::HcFusedProjectionSupported(4, 2570, 256),
          "four HC streams with whole Q8 blocks");
  Require(route::SsmOutF16Supported(2305, 4096) &&
              !route::SsmOutF16Supported(2305, 4097),
          "Q8 packed strides allow an arbitrary output width");
  Require(route::SsmFusedConvSupported(1540, 256, 1024) &&
              !route::SsmFusedConvSupported(1024, 256, 1024) &&
              !route::SsmFusedConvSupported(1540, 258, 1024) &&
              !route::SsmFusedConvSupported(1540, 256, 1028),
          "four-tap history, separate z rows and aligned K");
  Require(
      route::AttentionQkvEpilogueSupported(4096, 3072, 7, 1, 256, 64) &&
          !route::AttentionQkvEpilogueSupported(4096, 3071, 7, 1, 256, 64) &&
          !route::AttentionQkvEpilogueSupported(4096, 3072, 6, 1, 256, 64) &&
          !route::AttentionQkvEpilogueSupported(4096, 3072, 7, 1, 256, 32),
      "one complete head per tile, stacked rows, Q8 blocks and rotary pairs");
}

void CheckKernelRegistry() {
  using gufo::core::GgmlType;
  using gufo::core::weights::KernelRegistry;
  using Registry = KernelRegistry<unsigned, unsigned (*)(unsigned)>;
  constexpr auto aligned = +[](unsigned n) { return n && n % 32 == 0; };
  constexpr auto shared_kernel = +[](unsigned n) { return n / 32; };
  constexpr auto local_kernel = +[](unsigned n) { return n / 16; };
  const Registry::Entry shared[] = {
      {{"gate", GgmlType::kQ8_0, "aligned"}, aligned, shared_kernel}};
  const auto extra = std::array{Registry::ExtendKernel(
      {"package expert down", GgmlType::kQ6_K, "aligned"}, aligned,
      local_kernel, "This package has an additional expert format")};
  const auto overrides = std::array{Registry::OverrideKernel(
      {"gate", GgmlType::kQ8_0, "aligned"}, local_kernel,
      "This package has a different gate output stride")};
  const Registry common{shared};
  const auto package = common.ForPackage(extra, overrides);
  Require(common.Resolve("gate", GgmlType::kQ8_0, 64) == shared_kernel &&
              package.Resolve("gate", GgmlType::kQ8_0, 64) == local_kernel,
          "kernel override did not stay within its package");
  Require(!common.Resolve("package expert down", GgmlType::kQ6_K, 64) &&
              package.Resolve("package expert down", GgmlType::kQ6_K, 64) ==
                  local_kernel &&
              !package.Resolve("package expert down", GgmlType::kQ6_K, 65),
          "kernel extension ignored its scope or shape");

  const Registry::Entry duplicate[] = {shared[0], shared[0]};
  const auto rejects = [](auto build) {
    try {
      build();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Require(rejects([&] { (void)Registry{duplicate}; }) && rejects([&] {
            (void)Registry{shared,
                           std::array{Registry::ExtendKernel(
                               shared[0].key, aligned, local_kernel,
                               "An existing key requires an override")}};
          }) &&
              rejects([&] {
                (void)Registry{shared, std::array{Registry::ExtendKernel(
                                           {"extra", GgmlType::kF16, "aligned"},
                                           aligned, local_kernel, "  ")}};
              }) &&
              rejects([&] {
                (void)Registry{shared,
                               {},
                               std::array{Registry::OverrideKernel(
                                   shared[0].key, local_kernel, "")}};
              }),
          "invalid kernel registration accepted");
}

void CheckMtpCostTable() {
  // Corners of the measured table, so an edit of its values shows here.
  const qfn::MtpCostTable& t = qfn::kDefaultMtpCosts;
  Require(t.cycle_ms[0][0][0] == 35.2F && t.cycle_ms[0][4][7] == 338.7F &&
              t.cycle_ms[2][0][0] == 36.2F && t.cycle_ms[2][4][7] == 377.8F &&
              t.sampled_subset_ms[0][0] == 35.3F &&
              t.sampled_subset_ms[2][7] == 85.1F &&
              t.extrapolation_limit == 262144U,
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
  // HC inject rows reach the device as F32 (the fused inject kernels read
  // nothing else): F32 as stored, every other accepted format decoded.
  Require(
      enc(UploadRole::kHcInject, GgmlType::kF32) == UploadEncoding::kAsStored,
      "F32 inject rows are not touched");
  for (const auto type : {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                          GgmlType::kQ5_K, GgmlType::kQ6_K}) {
    Require(enc(UploadRole::kHcInject, type) == UploadEncoding::kF32,
            "inject rows decoded to F32");
    Require(gufo::core::weights::CanDecodeF32(type),
            "every inject decoding has a decoder");
  }
  Require(enc(UploadRole::kHcInject, GgmlType::kQ4_K) ==
              UploadEncoding::kUnsupported,
          "undecodable inject formats are refused");
  // DeltaNet alpha/beta: F32 and F16 stack as stored (F32 narrowed on the
  // device), the rest decoded to F32 on the host first.
  for (const auto type : {GgmlType::kF32, GgmlType::kF16})
    Require(enc(UploadRole::kSsmGate, type) == UploadEncoding::kAsStored,
            "F32 / F16 alpha/beta stack as stored");
  for (const auto type :
       {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kQ5_K, GgmlType::kQ6_K})
    Require(enc(UploadRole::kSsmGate, type) == UploadEncoding::kF32,
            "Q8_0 / BF16 / K-quant alpha/beta decoded on the host");
  Require(
      enc(UploadRole::kDraftHeadCopy, GgmlType::kQ6_K) ==
              UploadEncoding::kQ8_0 &&
          !route::UploadAccepts(UploadRole::kDraftHeadCopy, GgmlType::kQ8_0) &&
          !route::UploadAccepts(UploadRole::kDraftHeadCopy, GgmlType::kF32),
      "draft head companion must be registered only for the native head");
  using gufo::core::weights::MixerPackedCopyType;
  Require(MixerPackedCopyType(GgmlType::kF16, 64) == GgmlType::kQ8_0 &&
              !MixerPackedCopyType(GgmlType::kF16, 63) &&
              !MixerPackedCopyType(GgmlType::kBF16, 64),
          "mixer copy requires the registered source and whole output blocks");
}

// Every role x every GGML format: the formats the binder accepts
// (route::UploadAccepts) are exactly the pinned lists, and each accepted
// format has an upload path the uploader implements.
void CheckUploadRoleFormats() {
  using gufo::core::GgmlType;
  using route::UploadEncoding;
  using route::UploadRole;
  constexpr GgmlType kAll[] = {
      GgmlType::kF32,    GgmlType::kF16,   GgmlType::kQ4_0,
      GgmlType::kQ4_1,   GgmlType::kQ5_0,  GgmlType::kQ5_1,
      GgmlType::kQ8_0,   GgmlType::kQ8_1,  GgmlType::kQ2_K,
      GgmlType::kQ3_K,   GgmlType::kQ4_K,  GgmlType::kQ5_K,
      GgmlType::kQ6_K,   GgmlType::kQ8_K,  GgmlType::kIQ2_XXS,
      GgmlType::kIQ4_NL, GgmlType::kIQ3_S, GgmlType::kIQ4_XS,
      GgmlType::kI32,    GgmlType::kBF16};
  struct Accepted {
    UploadRole role;
    const char* name;
    std::vector<GgmlType> types;
  };
  const Accepted roles[] = {
      {UploadRole::kTokenEmbedding,
       "token embedding",
       {GgmlType::kF32, GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ6_K,
        GgmlType::kIQ4_NL, GgmlType::kBF16}},
      {UploadRole::kOutputHead,
       "output head",
       {GgmlType::kF32, GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ6_K,
        GgmlType::kIQ4_NL, GgmlType::kBF16}},
      {UploadRole::kRoutedExperts,
       "routed experts",
       {GgmlType::kQ5_1, GgmlType::kQ8_0, GgmlType::kQ4_K, GgmlType::kQ5_K,
        GgmlType::kQ6_K}},
      {UploadRole::kDenseMatrix,
       "dense matrix",
       {GgmlType::kF32, GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ5_K,
        GgmlType::kQ6_K, GgmlType::kBF16}},
      {UploadRole::kHcInject,
       "HC inject",
       {GgmlType::kF32, GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ5_K,
        GgmlType::kQ6_K, GgmlType::kBF16}},
      {UploadRole::kSsmGate,
       "SSM gate",
       {GgmlType::kF32, GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ5_K,
        GgmlType::kQ6_K, GgmlType::kBF16}},
  };
  for (const Accepted& r : roles) {
    for (const GgmlType type : kAll) {
      const std::string at = std::string(r.name) + " " +
                             std::string(gufo::core::ToString(type)) + ": ";
      const bool listed =
          std::find(r.types.begin(), r.types.end(), type) != r.types.end();
      Require(route::UploadAccepts(r.role, type) == listed,
              at + "accepted set differs from the pinned list");
      switch (route::UploadEncodingFor(r.role, type)) {
        case UploadEncoding::kAsStored:
          Require(route::KernelsRead(r.role, type),
                  at + "as stored only where the kernels read it");
          break;
        case UploadEncoding::kQ8_0:
          Require(gufo::core::weights::CanEncodeQ8_0(type),
                  at + "needs a host Q8_0 encoder");
          break;
        case UploadEncoding::kBF16:
          Require(false, at + "no target projection expands to BF16");
          break;
        case UploadEncoding::kF32:
          Require(gufo::core::weights::CanDecodeF32(type),
                  at + "needs a host F32 decoder");
          break;
        case UploadEncoding::kNativeQ6K:
          Require(r.role == UploadRole::kOutputHead && type == GgmlType::kQ6_K,
                  at + "native Q6_K is the head's Q6_K only");
          break;
        case UploadEncoding::kUnsupported:
          Require(!listed, at + "refused");
          break;
      }
    }
  }
}

// Executor shape rules (cleanup track X): each equals the literal test the
// executor used, over every geometry the profiles and synthetic configs have
// and a sweep of hidden sizes.
void CheckExecutorShapeRules() {
  for (std::uint32_t hc = 1; hc <= 8; ++hc)
    for (std::uint32_t h = 1; h <= 4096; ++h) {
      Require(route::HcFourLaneCombine(hc, h) ==
                  (hc == 4 && h % 128 == 0 && h <= 2560),
              "HcFourLaneCombine");
      Require(route::HcVec4Epilogue(hc, h) == (hc == 4 && h % 4 == 0),
              "HcVec4Epilogue");
      Require(route::HcWideMixerGeometry(hc, h) == (hc == 4 && h % 32 == 0),
              "HcWideMixerGeometry");
    }
  for (const qfn::Config& c : {FlashNext(), Qwen4(), Synthetic()}) {
    Require(route::HcVec4Epilogue(c.hc_count, c.hidden_size) &&
                route::HcWideMixerGeometry(c.hc_count, c.hidden_size),
            "every profile geometry takes the vectorized HC routes");
  }
  Require(!route::HcHalfExpertCombine(4, 0) &&
              route::HcHalfExpertCombine(4, 128) &&
              route::HcHalfExpertCombine(4, 2560) &&
              route::HcHalfExpertCombine(4, 3072) &&
              !route::HcHalfExpertCombine(4, 3200) &&
              !route::HcHalfExpertCombine(4, 129) &&
              !route::HcHalfExpertCombine(3, 128),
          "four-stream half-expert fragment bounds");
  Require(route::HcFourLaneCombine(4, 2560) &&
              route::HcFourLaneCombine(4, 2048) &&
              !route::HcFourLaneCombine(4, 3072),
          "four-lane combine: Flash-Next and Qwen4 yes, hidden 3072 no");
  for (std::uint32_t rows = 0; rows <= 20000; rows += 64)
    for (std::uint32_t cols = 32; cols <= 12288; cols += 32)
      Require(
          route::DenseF16Shape(rows, cols) == (rows >= 2048 && cols <= 2560),
          "DenseF16Shape");
  // The measured shapes (DenseF16Shape's comment) keep their side.
  for (const auto& [rows, cols] :
       std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>{
           {16384, 2560},
           {13312, 2560},
           {10240, 320},
           {2560, 2560},
           {2560, 640}})
    Require(route::DenseF16Shape(rows, cols), "measured F16 shape");
  for (const auto& [rows, cols] :
       std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>{
           {2560, 6144}, {640, 2560}, {320, 10240}})
    Require(!route::DenseF16Shape(rows, cols), "measured int8 shape");
}

// TEMPORARY(unmeasured): the Qwen4 tensor shapes that take the F16 route on
// thresholds measured on Flash-Next only, pinned so a new one is noticed.
void CheckDenseF16Unmeasured() {
  const qfn::Config c = Qwen4();
  std::set<std::pair<std::uint32_t, std::uint32_t>> admitted;
  for (const MatrixShape& s : TensorShapes(c))
    if (route::DenseF16Shape(s.rows, s.cols))
      admitted.insert({s.rows, s.cols});
  const std::set<std::pair<std::uint32_t, std::uint32_t>> unmeasured{
      {9216, 2048}, {12288, 2048}, {8192, 2048}, {4096, 2048},
      {8192, 256},  {2048, 2048},  {2048, 512}};
  Require(admitted == unmeasured,
          "the Qwen4 shapes on the unmeasured F16 threshold changed; measure "
          "them or update the TEMPORARY(unmeasured) list");
}

constexpr auto kAttentionFamilies =
    std::to_array<std::string_view>({"load_staging",
                                     "index_shared",
                                     "index_slices",
                                     "index_project_fused",
                                     "index_tail",
                                     "index_key",
                                     "index_key_batch",
                                     "store_index",
                                     "index_query",
                                     "norm_index",
                                     "rope_index",
                                     "pool_index",
                                     "select",
                                     "half_input",
                                     "fused_qkv",
                                     "stacked_qkv",
                                     "grouped_qkv",
                                     "quantize",
                                     "project_q",
                                     "project_k",
                                     "project_v",
                                     "project_q8_q",
                                     "project_q8_k",
                                     "project_q8_v",
                                     "qkv_terms",
                                     "prepare_queries",
                                     "prepare_qkv",
                                     "unpack",
                                     "prefetch",
                                     "norm_q",
                                     "norm_k",
                                     "rope_q",
                                     "rope_k",
                                     "store_k",
                                     "store_v",
                                     "rotate_kv",
                                     "quant_boundary",
                                     "clear_context",
                                     "rotate_q",
                                     "quant_groups",
                                     "wmma_dense",
                                     "wmma_sparse",
                                     "per_query_4",
                                     "per_query_2",
                                     "per_query_4_list",
                                     "per_query_2_list",
                                     "per_query_4_split",
                                     "per_query_2_split",
                                     "per_query_4_list_split",
                                     "per_query_2_list_split",
                                     "gather_query_4",
                                     "gather_query_2",
                                     "gather_query_4_list",
                                     "gather_query_2_list",
                                     "gather_query_4_split",
                                     "gather_query_2_split",
                                     "gather_query_4_list_split",
                                     "gather_query_2_list_split",
                                     "rotate_context",
                                     "save_kv",
                                     "packed_gate",
                                     "q8_gate",
                                     "rotating_gate",
                                     "gate",
                                     "q8_output",
                                     "output"});

struct AttentionTrace {
  std::vector<std::string> calls;
  std::vector<route::AttentionTile> tiles;
  std::array<gufo::core::plan::Shape, 4> ranges;
  bool last;
};
template<std::size_t I>
bool RecordAttention(void* context, const gufo::core::plan::BoundLaunch& op) {
  auto& t = *static_cast<AttentionTrace*>(context);
  constexpr auto name = kAttentionFamilies[I];
  if constexpr (name == "wmma_sparse" || name == "wmma_dense") {
    const auto& shape = t.ranges.at(op.shape.range);
    if (!shape.rows)
      return true;
    t.tiles.push_back(
        {shape.first_row, shape.rows, name == "wmma_sparse", t.last});
  }
  t.calls.emplace_back(
      std::string(op.lane == gufo::core::plan::Lane::kSide ? "side " : "") +
      std::string(name));
  return op.shape.from_pass;
}

auto AttentionKernels() {
  return []<std::size_t... I>(std::index_sequence<I...>) {
    return gufo::core::plan::KernelTable{
        {kAttentionFamilies[I], RecordAttention<I>}...};
  }(std::make_index_sequence<kAttentionFamilies.size()>{});
}

AttentionTrace RunAttention(const route::AttentionProgram& p, unsigned start,
                            unsigned rows, unsigned top_k,
                            unsigned checkpoint = 0) {
  const auto shape =
      route::BindAttentionRows(p.layout, start, rows, top_k, checkpoint);
  AttentionTrace trace{{},
                       {},
                       route::AttentionTileShapes(shape),
                       shape.last_only && !shape.checkpoint};
  Require(gufo::core::plan::ExecutePlan(
              p.launches, &trace, [] { return true; },
              [&] {
                trace.calls.push_back("join");
                return true;
              }),
          "execute bound attention");
  return trace;
}
void CheckAttentionTiles() {
  using namespace route;
  using namespace decoder;
  AttentionPrograms cache({.exl3 = true, .query_rows = true, .wmma = true},
                          AttentionKernels());
  const unsigned prefill = Prefill | Wide | Sparse | Output;
  const auto& plan = cache[prefill | Checkpoint];
  Require(&plan == &cache[prefill],
          "prefill checkpoint changes only the row ranges");
  Require(RunAttention(plan, 2040, 32, 2060, 12).tiles ==
              std::vector<AttentionTile>{{0, 12, false, false},
                                         {20, 12, true, false},
                                         {12, 8, false, false}},
          "checkpoint splits before the sparse threshold");
  Require(RunAttention(plan, 2050, 24, 2060, 15).tiles ==
              std::vector<AttentionTile>{{10, 5, true, false},
                                         {0, 10, false, false},
                                         {15, 9, true, false}},
          "same bound kernels consume changed checkpoint, dense boundary and "
          "extent");
  const AttentionPrograms compressed(
      {.exl3 = true, .query_rows = true, .wmma = true, .kvarn = true},
      AttentionKernels());
  const auto& staged = compressed[prefill | Staged];
  auto kv = RunAttention(staged, 2040, 32, 2060);
  Require(kv.tiles == std::vector<AttentionTile>{{0, 8, false, false},
                                                 {8, 12, false, false},
                                                 {20, 12, true, false}} &&
              kv.calls[kv.calls.size() - 2] == "packed_gate" &&
              kv.calls.back() == "output",
          "KVarN staging cell, sparse threshold and packed gate");
  Require(
      RunAttention(compressed[prefill | Staged | Last], 2040, 32, 2060).tiles ==
          std::vector<AttentionTile>{{20, 12, true, true}},
      "only final KVarN segment required");
  const auto extent = AttentionMaskExtent(2040, 32, 2060, 4, 16, true);
  Require(!cache[prefill | Last | extent].layout.wmma &&
              !cache[prefill | Last | extent].layout.last,
          "out-of-extent sparse mask requires all rows");
  const auto all_dense = AttentionMaskExtent(2040, 32, 4096, 4, 16, true);
  Require(cache[prefill | Last | all_dense].layout.wmma &&
              !cache[prefill | Last | all_dense].layout.last,
          "all-dense attention can exceed sparse mask extent");
}

void CheckAttentionSchedule() {
  using namespace route;
  using namespace decoder;
  const auto kernels = AttentionKernels();
  AttentionFeatures f{.exl3 = true,
                      .prepare_split = true,
                      .index_slices = true,
                      .fused_tail = true,
                      .side_key = true,
                      .side_query = true,
                      .kvarn = true,
                      .compact_lists = true};
  const unsigned decode = Pair | Sparse | Output | IndexRing;
  for (bool side : {true, false}) {
    f.side_key = f.side_query = side;
    const AttentionPrograms cache(f, kernels);
    Require(
        cache[decode].layout.query_class == PerQueryClass(true, true, true) &&
            cache[decode & ~Pair].layout.query_class ==
                PerQueryClass(false, true, true) &&
            cache[decode & ~Sparse].layout.query_class ==
                PerQueryClass(true, false, true),
        "tiny and wider decode bind the group, sparse compaction and split "
        "merge");
    const auto calls = RunAttention(cache[decode], 4096, 1, 2048).calls;
    const std::vector<std::string> expected =
        side ? std::vector<std::string>{"side index_slices",
                                        "side index_tail",
                                        "side select",
                                        "grouped_qkv",
                                        "prepare_qkv",
                                        "rotate_kv",
                                        "quant_boundary",
                                        "join",
                                        "rotate_q",
                                        "per_query_2_list_split",
                                        "rotate_context",
                                        "gate",
                                        "output"}
             : std::vector<std::string>{
                   "grouped_qkv",    "prepare_qkv",  "rotate_kv",
                   "quant_boundary", "index_slices", "index_tail",
                   "select",         "rotate_q",     "per_query_2_list_split",
                   "rotate_context", "gate",         "output"};
    Require(calls == expected,
            "decode indexer order and join before KVarN scores");
  }
  {
    // A packed pass's ready vector rows record their per-query attention
    // for the pass's gathered launch and leave rotation and gate to it;
    // every other shape, or a layer without the tiled geometry, launches.
    auto g = f;
    g.gathered = true;
    const AttentionPrograms gathered(g, kernels), plain(f, kernels);
    const unsigned batch = Ready | IndexRing | Gathered;
    const auto calls = RunAttention(gathered[batch], 4096, 1, 2048).calls;
    Require(gathered[batch].layout.gathered &&
                calls == std::vector<std::string>{"prepare_qkv", "rotate_kv",
                                                  "quant_boundary",
                                                  "index_key_batch",
                                                  "store_index", "rotate_q",
                                                  "gather_query_4_split"},
            "gathered decode rows record and stop before rotation and gate");
    Require(gathered[batch | Pair].layout.query_class ==
                    PerQueryClass(true, false, true) &&
                RunAttention(gathered[batch | Pair | Sparse], 4096, 1, 2048)
                        .calls.back() == "gather_query_2_list_split",
            "gathered rows keep their own per-query class");
    Require(
        !gathered[(batch & ~Ready) | Output].layout.gathered &&
            !gathered[batch | Wide].layout.gathered &&
            !gathered[batch | Output].layout.gathered &&
            !gathered[Ready | IndexRing].layout.gathered &&
            !plain[batch].layout.gathered &&
            RunAttention(plain[batch], 4096, 1, 2048).calls.back() == "gate",
        "only gathered ready vector rows of a tiled layer gather");
  }
  for (bool q8 : {true, false}) {
    f.q8 = q8;
    f.rotate = !q8;
    const AttentionPrograms formats(f, kernels);
    auto trace = RunAttention(formats[decode], 4096, 1, 2048);
    Require(trace.calls[trace.calls.size() - 2] ==
                    (q8 ? "q8_gate" : "rotating_gate") &&
                trace.calls.back() == (q8 ? "q8_output" : "output"),
            "matched gate/output rewrite");
  }
  const auto has = [](const AttentionProgram& p, std::string_view op) {
    const auto trace = RunAttention(p, 0, 8, 32);
    return std::ranges::find(trace.calls, op) != trace.calls.end();
  };
  const AttentionPrograms stacked({.stacked = true,
                                   .fused_qkv = true,
                                   .prepare_packed = true,
                                   .wmma = true},
                                  kernels);
  const unsigned wide = Prefill | Wide | FitsWorkspace;
  Require(has(stacked[wide], "fused_qkv") &&
              has(stacked[wide | AdaptQkv], "stacked_qkv") &&
              has(stacked[wide & ~FitsWorkspace], "stacked_qkv"),
          "wide projection checks workspace and adapted roles at binding");
  const AttentionPrograms separate({.q8_inputs = 5}, kernels),
      stable({}, kernels);
  Require(
      has(separate[Pair], "project_q8_q") && has(separate[Pair], "project_k") &&
          has(separate[Pair], "project_q8_v") &&
          has(separate[Pair], "quantize") &&
          !has(separate[Prefill], "quantize") && !has(stable[Pair], "quantize"),
      "separate projections consume quantized or float inputs by shape and "
      "format");
}

void CheckLoraRoutes() {
  using R = gufo::adapt::MatrixRole;
  const std::array groups{route::kQkvTerms,
                          route::kIndexTerms,
                          route::kSsmInputTerms,
                          route::kAlphaTerms,
                          route::kSharedGateTerms,
                          route::kExpertTerms,
                          route::RoleBit(R::kRouter),
                          route::RoleBit(R::kSsmOut),
                          route::RoleBit(R::kSharedDown)};
  for (auto roles : groups) {
    Require(roles && !(roles & route::RoleBit(R::kOutputHead)),
            "head has its own term site");
    for (unsigned i = 0; i < unsigned(R::kCount); ++i) {
      const auto role = static_cast<R>(i);
      if (roles & route::RoleBit(role))
        Require(qfn::LoraHooked(role, false) && qfn::LoraHooked(role, true),
                "planned projection accepts GGUF and EXL3 terms");
    }
  }
  Require((route::kQkvTerms & route::RoleBit(R::kAttnV)) &&
              !(route::kQkvTerms & route::RoleBit(R::kAttnOut)),
          "QKV terms require unmodified V but exclude O");
  Require((route::kExpertTerms & route::RoleBit(R::kExpertDown)) &&
              (route::kExpertTerms & route::RoleBit(R::kExpertGate)) &&
              !(route::kExpertTerms & route::RoleBit(R::kSharedUp)),
          "routed expert intermediates are independent of shared up");
  Require(!(route::kSharedGateTerms & route::RoleBit(R::kSharedDown)),
          "shared down can keep its input format with a gate/up term");
  Require(qfn::LoraHooked(R::kExpertDown, false) &&
              qfn::LoraHooked(R::kExpertDown, true),
          "routed experts hook on GGUF and EXL3");
  Require(qfn::LoraHooked(R::kAttnQkv, true) &&
              qfn::LoraHooked(R::kSharedDown, true) &&
              qfn::LoraHooked(R::kOutputHead, true),
          "EXL3 dense projections hook");
  Require(qfn::LoraHooked(R::kMtpProj, false) &&
              qfn::LoraHooked(R::kMtpProj, true) &&
              !qfn::LoraHooked(R::kEmbedding, false),
          "MTP eh_proj hooks; the embedding has no hook");
}

void CheckMoePlan() {
  namespace moe = gufo::hip::moe;
  // Enumerate histograms independently, including empty and hot experts.
  for (unsigned pairs = 0; pairs < 24; ++pairs)
    for (unsigned height : {1u, 3u, 8u, 16u}) {
      unsigned largest = 0;
      const auto tiles = [&](unsigned n) { return (n + height - 1) / height; };
      for (unsigned a = 0; a <= pairs; ++a)
        for (unsigned b = 0; b <= pairs - a; ++b)
          largest =
              std::max(largest, tiles(a) + tiles(b) + tiles(pairs - a - b));
      Require(moe::BucketCapacity(pairs, 3, height) == largest,
              "expert tile capacity covers every histogram");
    }
  const int ids[]{0, 2, 0, 1};
  auto map = moe::ExpertRows(2, 3, 2, ids);
  const auto product = [&](const moe::Rows& rows) {
    return rows.ids == ids && rows.pairs == 4 && rows.entries == 4 &&
           rows.input_divisor == 2 && rows.ldx == 17 && rows.ldy == 5;
  };
  Require(moe::Dispatch(map, 5, 17, product),
          "bound expert product receives physical rows and matrix strides");
  map.ids_stride = 1;
  Require(!moe::Dispatch(map, 5, 17, product),
          "reject overlapping expert ID rows");

  using namespace route;
  using namespace decoder;
  using namespace gufo::core::plan;
  // CPU recorders stand in for the same family entries as the resident layer.
  const auto names = std::to_array<std::string_view>({"router",
                                                      "topk",
                                                      "fused_router",
                                                      "topk_tiles",
                                                      "shared_gate",
                                                      "shared_down",
                                                      "shared_half",
                                                      "shared_tiled",
                                                      "shared_narrow_half",
                                                      "shared_prefill",
                                                      "shared_fast",
                                                      "half_input",
                                                      "compact",
                                                      "wide_gate",
                                                      "wmma_gate",
                                                      "wmma_down",
                                                      "adapted_wmma_gate",
                                                      "adapted_wmma_down",
                                                      "half_gate_terms",
                                                      "half_down_terms",
                                                      "shared_down_terms",
                                                      "routed_gate_terms",
                                                      "routed_down_terms",
                                                      "gated_vec",
                                                      "gated_preq",
                                                      "gate_vec",
                                                      "up_vec",
                                                      "gate_raw",
                                                      "up_raw",
                                                      "pair_vec",
                                                      "pair_q4",
                                                      "expert_swiglu",
                                                      "down_vec",
                                                      "down_raw",
                                                      "exl3_prefill",
                                                      "exl3_decode",
                                                      "exl3_adapted",
                                                      "final_row",
                                                      "return_vec",
                                                      "return_half",
                                                      "return_exl3",
                                                      "exl3_combine",
                                                      "exl3_prefill_combine",
                                                      "epilogue_vec",
                                                      "epilogue_vec4",
                                                      "epilogue_half"});
  const auto kernels = gufo::test::KernelTableFor(names);
  std::map<MoeFeatures, PlanCache<MoeLayout>> plans;
  const auto run = [&](const MoeFeatures& f, unsigned key) {
    const auto& cache =
        plans
            .try_emplace(
                f, MoeShapeMask(f), [&](unsigned k) { return SelectMoe(f, k); },
                [&](const MoeLayout& layout) {
                  return BuildMoePlan(f, layout, kernels);
                })
            .first->second;
    const auto& program = cache[key].launches;
    std::vector<std::size_t> indices;
    Require(ExecutePlan(
                program, &indices,
                [&] {
                  indices.push_back(names.size());
                  return true;
                },
                [&] {
                  indices.push_back(names.size() + 1);
                  return true;
                }),
            "bound MoE execution");
    std::vector<std::string_view> calls;
    for (auto i : indices)
      calls.push_back(i < names.size()    ? names[i]
                      : i == names.size() ? "fork"
                                          : "join");
    return calls;
  };
  using V = std::vector<std::string_view>;
  const MoeFeatures gguf{.fused_router = true,
                         .half_router = true,
                         .can_fork = true,
                         .shared_q8 = true,
                         .down_half = true,
                         .stage_down = true,
                         .pair = true,
                         .pair_q4 = true,
                         .gated_vector = true,
                         .wmma = true,
                         .wmma_adapted = true,
                         .defer_vec = true};
  Require(run(gguf, FuseRouter | DecodeOverlap | InputQ8 | DeferredResult) ==
              V{"fused_router", "fork", "shared_gate", "shared_down",
                "gated_preq", "down_vec", "join", "return_vec"},
          "decode router rewrite and side join before consuming shared rows");
  Require(run(gguf, PrefillMoe | WideRows | MatrixExperts | MatrixSlots |
                        FitsMoe | InputHalf | HalfResult) ==
              V{"fork", "shared_gate", "shared_half", "router", "topk",
                "compact", "wide_gate", "wmma_down", "join", "return_half"},
          "prefill forks immediately when the mixer supplied half rows");
  Require(
      run(gguf, PrefillMoe | WideRows | MatrixExperts | MatrixSlots | FitsMoe |
                    HalfResult) ==
          V{"half_input", "fork", "shared_gate", "shared_half", "router",
            "topk", "compact", "wide_gate", "wmma_down", "join", "return_half"},
      "prefill forks after narrowing and joins before consuming shared rows");
  auto packed_router = gguf;
  packed_router.half_router = false;
  Require(
      run(packed_router, PrefillMoe | WideRows | MatrixExperts | MatrixSlots |
                             FitsMoe | InputHalf | HalfResult) ==
          V{"router", "topk", "compact", "fork", "shared_gate", "shared_half",
            "wide_gate", "wmma_down", "join", "return_half"},
      "prefill orders a router without the F16 input contract before the fork");
  auto adapted = gguf;
  adapted.gate_terms = adapted.down_terms = true;
  Require(run(adapted, RoutedOnly) == V{"pair_vec", "routed_gate_terms",
                                        "expert_swiglu", "down_vec",
                                        "routed_down_terms", "epilogue_vec"},
          "adapted batch experts consume existing shared and router rows");
  Require(run(adapted, RoutedOnly | PrefillMoe) ==
              V{"compact", "half_input", "adapted_wmma_gate", "half_gate_terms",
                "adapted_wmma_down", "half_down_terms", "epilogue_half"},
          "compacted expert terms bracket the F16 SwiGLU and down GEMM");
  adapted.gate_terms = false;
  Require(run(adapted, RoutedOnly) == V{"pair_vec", "expert_swiglu", "down_vec",
                                        "routed_down_terms", "epilogue_vec"},
          "a down-only adapter leaves the gate projection free of terms");
  const MoeFeatures ex{.exl3 = true,
                       .tile_router = true,
                       .shared_exl3 = true,
                       .shared_fast = true,
                       .shared_prefill = true,
                       .can_fork = true};
  Require(run(ex, PrefillMoe | WideRows | EarlyShared | DeferredResult) ==
              V{"fork", "shared_prefill", "router", "topk", "exl3_prefill",
                "join", "return_exl3"},
          "EXL3 prefill starts the shared lane before the router");
  Require(
      run(ex, TilesReady) == V{"router", "topk_tiles", "fork", "shared_fast",
                               "exl3_decode", "join", "exl3_combine"},
      "EXL3 decode reuses router-built tiles");
}

void CheckGdnPlan() {
  using decoder::GdnInput;
  using gufo::core::plan::Lane;
  using gufo::hip::recurrent::RecurrentTiles;
  Require(RecurrentTiles(1) == 1 && RecurrentTiles(8) == 1 &&
              RecurrentTiles(9) == 2 && RecurrentTiles(65) == 9,
          "recurrent tiles cover the complete pass including a ragged tail");
  using namespace gufo::core::plan;
  struct Trace {
    std::string calls;
    unsigned rows, projected{};
  };
  const auto record = []<char Id>() -> Kernel {
    return [](void* context, const BoundLaunch& launch) {
      auto& trace = *static_cast<Trace*>(context);
      trace.calls += Id;
      if constexpr (Id == 'o')
        trace.projected = trace.rows;
      return launch.shape.from_pass;
    };
  };
  const KernelTable kernels{
      {"side_alpha", record.operator()<'s'>()},
      {"half_input", record.operator()<'h'>()},
      {"convolve", record.operator()<'c'>()},
      {"packed", record.operator()<'p'>()},
      {"grouped", record.operator()<'g'>()},
      {"quantize", record.operator()<'Q'>()},
      {"qkv", record.operator()<'q'>()},
      {"qkv_q8", record.operator()<'q'>()},
      {"gate", record.operator()<'z'>()},
      {"gate_q8", record.operator()<'z'>()},
      {"prefetch", record.operator()<'f'>()},
      {"alpha", record.operator()<'a'>()},
      {"terms", record.operator()<'+'>()},
      {"recurrence", record.operator()<'r'>()},
      {"recurrence_alpha", record.operator()<'R'>()},
      {"out", record.operator()<'o'>()},
      {"out_q8", record.operator()<'8'>()},
      {"out_tiled", record.operator()<'t'>()},
      {"out_half", record.operator()<'H'>()},
  };
  const auto execute = [](const auto& launches, unsigned rows) {
    Trace trace{{}, rows};
    Require(ExecutePlan(
                launches, &trace,
                [&] {
                  trace.calls += '(';
                  return true;
                },
                [&] {
                  trace.calls += ')';
                  return true;
                }),
            "bound GDN execution");
    return trace;
  };
  const decoder::GdnGeometry g{.hidden = 64,
                               .channels = 48,
                               .value = 16,
                               .alpha_rows = 8,
                               .out_rows = 64,
                               .input = GdnInput::kPacked,
                               .conv = true,
                               .half_padded = true,
                               .plain_alpha = true,
                               .fused_alpha = true,
                               .tiled = true,
                               .q8 = true,
                               .side = true,
                               .q8_inputs = 3};
  decoder::GdnGeometry rotated{.decode_rotate = true};
  Require(decoder::SelectGdnPlan(rotated, decoder::kGdnProject).output ==
                  decoder::GdnOutput::kRotated &&
              decoder::SelectGdnPlan(
                  rotated, decoder::kGdnProject | decoder::kGdnPrefill)
                      .output == decoder::GdnOutput::kFloat,
          "prefill writes float rows and decode may rotate in the recurrence");
  const decoder::GdnPlanSet cache(g, kernels);
  const unsigned plain_out = decoder::kGdnProject | decoder::kGdnAdaptOutput;
  Require(execute(cache[plain_out].launches, 1).calls == "pfRo",
          "decode folds alpha/beta into recurrence");
  auto separate = g;
  separate.input = GdnInput::kSeparate;
  const decoder::GdnPlanSet separate_plans(separate, kernels);
  const unsigned adapted =
      plain_out | decoder::kGdnTerms | decoder::kGdnAdaptAlpha;
  Require(execute(separate_plans[adapted].launches, 1).calls == "Qqzfa+ro",
          "separate projections share the quantized input");
  Require(
      execute(separate_plans[adapted | decoder::kGdnWide].launches, 17).calls ==
          "qzfa+ro",
      "wide separate projections consume the original F32 rows");
  auto grouped = g;
  grouped.input = GdnInput::kGroup;
  const decoder::GdnPlanSet grouped_plans(grouped, kernels);
  Require(execute(grouped_plans[adapted].launches, 1).calls == "(sgf+)ro",
          "recurrence joins the side alpha/beta after input terms");
  const unsigned wide =
      decoder::kGdnPrefill | decoder::kGdnWide | decoder::kGdnFits;
  Require(execute(cache[plain_out | wide].launches, 64).calls == "hcfaro",
          "wide prefill consumes the fused convolution");
  auto side_prefill = g;
  side_prefill.prefill_side = true;
  const decoder::GdnPlanSet side_prefill_plans(side_prefill, kernels);
  Require(execute(side_prefill_plans[plain_out | wide].launches, 64).calls ==
                  "h(scf)ro" &&
              execute(side_prefill_plans[adapted | wide].launches, 64).calls ==
                  "hcfa+ro",
          "prefill forks after half input and keeps adapted alpha on the main "
          "lane");
  Require(execute(cache[decoder::kGdnReady | decoder::kGdnTerms].launches, 1)
                  .calls == "r",
          "preprojected batch executes only recurrence");
  const auto& decode = cache[decoder::kGdnProject];
  const Buffer q8_rows{"gdn_q8_1", 0, Format::kQ8};
  Require(execute(decode.launches, 1).calls == "pfR8" &&
              std::ranges::find(decode.launches[2].writes, q8_rows) !=
                  decode.launches[2].writes.end() &&
              std::ranges::find(decode.launches.back().reads, q8_rows) !=
                  decode.launches.back().reads.end(),
          "cached decode consumes producer Q8 rows");
  const unsigned prefill_key = decoder::kGdnProject | decoder::kGdnPrefill |
                               decoder::kGdnWide | decoder::kGdnFits;
  Require(
      execute(cache[prefill_key | decoder::kGdnPadded].launches, 1024).calls ==
          "hcfarH",
      "padded four-tile projection");
  const auto& plain = cache[prefill_key | decoder::kGdnAdaptOutput];
  for (unsigned rows : {17U, 65U})
    Require(execute(plain.launches, rows).projected == rows &&
                &plain == &cache[prefill_key | decoder::kGdnAdaptOutput |
                                 decoder::kGdnAdaptAlpha],
            "the same cached prefill binds each pass's rows");
}

template<char Name>
bool RecordBatchOp(void* out, const gufo::core::plan::BoundLaunch&) {
  static_cast<std::string*>(out)->push_back(Name);
  return true;
}

void CheckBatchPlans() {
  using namespace gufo::core::plan;
  const auto trace = [](LaunchList list) {
    const KernelTable kernels{{"packed", RecordBatchOp<'p'>},
                              {"grouped", RecordBatchOp<'g'>},
                              {"first", RecordBatchOp<'1'>},
                              {"second", RecordBatchOp<'2'>},
                              {"value", RecordBatchOp<'v'>},
                              {"alpha_beta", RecordBatchOp<'a'>},
                              {"terms", RecordBatchOp<'+'>},
                              {"prepare_separate", RecordBatchOp<'K'>},
                              {"prepare_packed", RecordBatchOp<'P'>},
                              {"index", RecordBatchOp<'p'>},
                              {"store", RecordBatchOp<'s'>},
                              {"pool", RecordBatchOp<'c'>},
                              {"layer", RecordBatchOp<'L'>},
                              {"pack", RecordBatchOp<'p'>},
                              {"router", RecordBatchOp<'r'>},
                              {"select", RecordBatchOp<'k'>},
                              {"shared_q8", RecordBatchOp<'q'>},
                              {"shared_gate", RecordBatchOp<'g'>},
                              {"shared_down", RecordBatchOp<'s'>},
                              {"routed_gate", RecordBatchOp<'G'>},
                              {"routed_down", RecordBatchOp<'D'>},
                              {"sum", RecordBatchOp<'+'>},
                              {"expert_slabs", RecordBatchOp<'E'>}};
    const auto plan = BuildPlan(std::move(list), kernels);
    std::string calls;
    Require(ExecutePlan(
                plan, &calls, [] { return true; }, [] { return true; }),
            "batch launch execution");
    return calls;
  };
  const auto moe = [&](bool serial, bool shared_q8, bool routed_q4,
                       bool supplied, bool router_q8) {
    return trace(
        route::BatchMoe(serial, shared_q8, routed_q4, supplied, router_q8));
  };
  Require(moe(true, false, false, false, false) == "L" &&
              moe(false, true, true, false, true) == "prkqGDs+" &&
              moe(false, true, true, true, true) == "rkqGDs+" &&
              moe(false, false, true, false, false) == "prkgGDs+" &&
              moe(false, false, false, false, false) == "rkgsE",
          "batch MoE shares one input conversion and runs routed gate before "
          "shared down reuses x_q8t");
  const auto inputs = [&](bool packed, bool grouped, bool linear, bool terms) {
    return trace(route::BatchInputs(
        packed, grouped,
        linear ? route::kRecurrentInputs : route::kAttentionInputs, terms));
  };
  Require(inputs(true, false, true, true) == "pa+" &&
              inputs(false, true, true, false) == "ga" &&
              inputs(false, false, true, true) == "12a+",
          "GDN batch projects all rows before applying input terms");
  Require(inputs(true, false, false, false) == "p" &&
              inputs(false, true, false, false) == "g" &&
              inputs(false, false, false, true) == "12v+",
          "batched attention preserves packed, grouped and separate weights");
  const auto cache = [&](bool packed, bool project, bool sparse) {
    return trace(route::MtpCacheStores(packed, project, sparse));
  };
  Require(cache(false, true, false) == "Kps" &&
              cache(false, true, true) == "Kpsc" &&
              cache(false, false, false) == "Ks" &&
              cache(false, false, true) == "Ksc" &&
              cache(true, true, false) == "Pps" &&
              cache(true, false, true) == "Psc",
          "single and preprojected MTP store keys before pooling");
}

// Resolve the real plans against CPU recorders so each expected trace also
// checks that the producer and consumer agreed on the buffer format.
static void CheckDenseAndCombine() {
  using namespace gufo::core::plan;
  using namespace route;
  using namespace decoder;
  constexpr auto dense_names = std::to_array<std::string_view>(
      {"head_q6_tiled", "head_q6", "exl3", "exl3_prefill", "stable",
       "plain_prefill", "small", "sgemm", "hgemm", "bgemm", "vec", "half_gemm",
       "tiled_gemm", "pack_rows", "pack_batch", "half", "bfloat", "tile"});
  auto kernels = gufo::test::KernelTableFor(dense_names);
  auto trace = [&](const auto& launches, auto& names) {
    std::vector<std::size_t> observed;
    Require(ExecutePlan(
                launches, &observed, [] { return true; }, [] { return true; }),
            "execute family plan");
    std::vector<std::string_view> result;
    for (auto i : observed)
      result.push_back(names.at(i));
    return result;
  };
  using Names = std::vector<std::string_view>;
  const DensePlans q8({DenseWeight::kQ8, false, true}, kernels);
  Require(trace(q8[0].launches, dense_names) == Names{"pack_rows", "vec"} &&
              trace(q8[DenseQ8].launches, dense_names) == Names{"vec"} &&
              q8[DenseQ8].launches.front().reads.back().format == Format::kQ8,
          "decode consumes supplied Q8 rows");
  Require(trace(q8[DenseMatrix | DenseHalf].launches, dense_names) ==
                  Names{"half_gemm"} &&
              trace(q8[DenseMatrix | DenseSide].launches, dense_names) ==
                  Names{"tile", "tiled_gemm"} &&
              trace(q8[DenseMatrix | DenseSide | DenseTiled].launches,
                    dense_names) == Names{"tiled_gemm"},
          "side lane uses its prepared half rows or tiled activations");
  Require(
      trace(q8[DenseBatch | DenseMatrix].launches, dense_names) ==
              Names{"pack_batch", "vec"} &&
          trace(q8[DenseBatch | DenseQ8].launches, dense_names) == Names{"vec"},
      "packed batches issue a single projection");
  const DensePlans exl3({DenseWeight::kExl3}, kernels),
      stable({DenseWeight::kHalf, true}, kernels),
      head({DenseWeight::kQ6Head}, kernels);
  Require(trace(exl3[DensePrefill].launches, dense_names) ==
                  Names{"exl3_prefill"} &&
              trace(stable[0].launches, dense_names) == Names{"stable"} &&
              trace(stable[DensePrefill].launches, dense_names) ==
                  Names{"half", "plain_prefill"} &&
              trace(stable[DensePrefill | DenseHalf].launches, dense_names) ==
                  Names{"plain_prefill"} &&
              trace(head[DenseBatch].launches, dense_names) ==
                  Names{"pack_rows", "head_q6"} &&
              trace(head[DenseBatch | DenseQ8].launches, dense_names) ==
                  Names{"head_q6"},
          "resident families");
  Require(trace(head[DensePrefill | DenseWideHead].launches, dense_names) ==
                  Names{"tile", "head_q6_tiled"} &&
              trace(head[DenseWideHead | DenseTiled].launches, dense_names) ==
                  Names{"head_q6_tiled"},
          "wide Q6_K prompt projection uses its tiled activation");
  const DensePlans wide_half({DenseWeight::kHalf, false, true, true}, kernels);
  Require(trace(wide_half[DensePrefill | DenseMatrix].launches, dense_names) ==
                  Names{"half", "plain_prefill"} &&
              trace(wide_half[DenseMatrix].launches, dense_names) ==
                  Names{"half", "hgemm"},
          "wide resident F16 uses the plain tile only for prefill");
  // A packed pass merges PLE rows only where every vector-row route is the
  // row-independent small GEMM (ple_key/ple_value: "small" or "stable").
  using gufo::families::decoder::DenseVectorRowsIndependent;
  const DensePlans plain_half({DenseWeight::kHalf}, kernels),
      plain_bfloat({DenseWeight::kBfloat, false, true, true}, kernels);
  Require(
      DenseVectorRowsIndependent({DenseWeight::kHalf}) &&
          DenseVectorRowsIndependent({DenseWeight::kHalf, true}) &&
          DenseVectorRowsIndependent(
              {DenseWeight::kBfloat, false, true, true}) &&
          trace(plain_half[0].launches, dense_names) == Names{"small"} &&
          trace(plain_half[DenseQ8 | DenseSide].launches, dense_names) ==
              Names{"small"} &&
          trace(plain_bfloat[DenseQ8].launches, dense_names) == Names{"small"},
      "16-bit vector rows take the row-independent small GEMM");
  Require(!DenseVectorRowsIndependent({DenseWeight::kQ8}) &&
              !DenseVectorRowsIndependent({DenseWeight::kExl3}) &&
              !DenseVectorRowsIndependent({DenseWeight::kQ6Head}) &&
              !DenseVectorRowsIndependent({DenseWeight::kFloat}),
          "other weights project each session's rows alone");
  constexpr auto hc_names = std::to_array<std::string_view>(
      {"settle_residual", "sum_half", "sum_vector", "sum_exl3", "ablate",
       "hc_moe_half", "next_mixer", "hc_wide", "hc_q8", "hc"});
  const auto hc = gufo::test::KernelTableFor(hc_names);
  const auto combine = [&](CombineGeometry g, MoeRows op, unsigned key) {
    return trace(BuildCombinePlan(SelectCombine(g, unsigned(op) | key), hc),
                 hc_names);
  };
  const CombineGeometry wide{true, true, true, false, false, true},
      float_combine{false, true, true, false, false, true},
      prompt{false, true, false, true, true, true};
  Require(combine(wide, MoeRows::kVector, Norm | NextMixer) ==
                  Names{"next_mixer"} &&
              combine(wide, MoeRows::kVector, Norm | NextMixer | Ablate) ==
                  Names{"sum_vector", "ablate", "hc_q8"} &&
              combine(wide, MoeRows::kHalf, Norm | Matrix | HalfResidual) ==
                  Names{"hc_moe_half"} &&
              combine(float_combine, MoeRows::kHalf,
                      Norm | Matrix | HalfResidual) == Names{"hc_moe_half"} &&
              combine(wide, MoeRows::kHalf, Matrix | HalfResidual | Ablate) ==
                  Names{"settle_residual", "sum_half", "ablate", "hc"} &&
              combine(prompt, MoeRows::kExl3,
                      Matrix | Prompt | Norm | FitsNorm) == Names{"hc"},
          "MoE combine honors prior residual and ablation barriers");
  Require(
      !SelectCombine(float_combine, unsigned(MoeRows::kHalf) | Norm | Matrix |
                                        HalfResidual | InjectPartials)
           .partials,
      "float expert combine reserves the next mixer's inject step");
  const auto slots = [&](CombineGeometry geometry, MoeRows rows, unsigned key) {
    return BuildCombinePlan(SelectCombine(geometry, unsigned(rows) | key), hc);
  };
  const Buffer residual{"residual"}, block{"block"}, update{"residual.weights"},
      scale{"norm.scale"}, f32{"norm.f32"}, partials{"inject.partials"};
  const unsigned tiled = Matrix | Prompt | Norm | FitsNorm | DeferResidual;
  const auto delayed = slots(prompt, MoeRows::kBlock, tiled);
  const auto full = slots(prompt, MoeRows::kBlock, tiled | FullNorm);
  const auto fused =
      slots(prompt, MoeRows::kExl3, Matrix | Prompt | PriorResidual);
  const auto barrier =
      slots(prompt, MoeRows::kExl3, Matrix | Prompt | PriorResidual | Ablate);
  const auto inject = slots(wide, MoeRows::kBlock, tiled | InjectPartials);
  const auto has = [](const auto& buffers, Buffer slot) {
    return std::ranges::find(buffers, slot) != buffers.end();
  };
  Require(delayed.size() == 1 && has(delayed[0].writes, update) &&
              has(delayed[0].writes, scale) &&
              !has(delayed[0].writes, residual) && full.size() == 1 &&
              has(full[0].writes, f32) && has(full[0].writes, residual) &&
              !has(full[0].writes, update) && !has(full[0].writes, scale),
          "a mixer needing F32 consumes a materialized residual and norm");
  Require(fused.size() == 1 && has(fused[0].reads, update) &&
              has(fused[0].reads, block) && barrier.size() == 4 &&
              has(barrier[0].reads, block) && has(barrier[0].reads, update) &&
              has(barrier[0].writes, residual) &&
              has(barrier[1].writes, block) &&
              !has(barrier.back().reads, update) &&
              has(inject.back().writes, partials),
          "consume the prior block before expert summation can overwrite it");
}

static void CheckResidentExecutionPolicy() {
  using T = gufo::core::GgmlType;
  using gufo::families::decoder::ResolveExecutionPolicy;
  namespace qwen = gufo::models::qwen;
  const auto descriptor = ResolveExecutionPolicy(std::nullopt, 8192);
  const auto ordinary = ResolveExecutionPolicy(T::kQ8_0, 8192);
  Require(descriptor.descriptor_workspace && descriptor.stable_projections &&
              descriptor.fixed_width_prefill &&
              !descriptor.fused_decode_kernels && ordinary.batch_q8_rows &&
              ordinary.fused_decode_kernels && !ordinary.descriptor_workspace &&
              !ordinary.stable_projections,
          "resident head did not select its arithmetic policy");
  Require(
      qwen::SupportsBorrowedDraftRows(T::kQ8_0, qwen::DraftRows::kEmbedding) &&
          qwen::SupportsBorrowedDraftRows(T::kQ6_K, qwen::DraftRows::kOutput) &&
          !qwen::SupportsBorrowedDraftRows(T::kQ6_K,
                                           qwen::DraftRows::kEmbedding) &&
          !qwen::SupportsBorrowedDraftRows(std::nullopt,
                                           qwen::DraftRows::kOutput),
      "borrowed draft rows lost their role-specific compatibility");
  std::uint16_t storage{};
  gufo::quant::exl3::DeviceLinear view;
  view.trellis = &storage;
  view.k = 128;
  view.n = 256;
  gufo::core::weights::DeviceTensor head{
      .data = &storage, .cols = view.k, .rows = view.n, .exl3 = &view};
  const auto borrow = [&] {
    return qwen::BorrowDraftTensor(head, qwen::DraftRows::kOutput);
  };
  const auto ref = borrow();
  Require(
      ref.exl3 == &view && ref.data == &storage &&
          ref.num_elements == view.k * view.n &&
          qwen::BorrowDraftTensor(head, qwen::DraftRows::kEmbedding).empty(),
      "draft projection needs the full descriptor, lookup needs rows");
  head.output_begin = 1;
  Require(borrow().empty(), "draft cannot project an offset view");
  head.output_begin = 0;
  --head.rows;
  Require(borrow().empty(), "draft cannot project a short view");
  ++head.rows;
  head.experts = 2;
  Require(borrow().empty(), "draft cannot project an expert bank");
}

static void CheckActivationStorage() {
  using T = gufo::core::GgmlType;
  using gufo::families::decoder::DenseActivationStorage;
  const auto packed = DenseActivationStorage(T::kQ8_0, 2048, 512);
  Require(packed.packed_rows && packed.tiled_rows,
          "packed consumer did not request the registered row layouts");
  for (const std::optional<T> format :
       {std::optional{T::kF16}, std::optional{T::kBF16},
        std::optional{T::kQ4_K}, std::optional<T>{}}) {
    const auto storage = DenseActivationStorage(format, 2048, 512);
    Require(!storage.packed_rows && !storage.tiled_rows,
            "consumer requested a packed activation it cannot read");
  }
  const auto tail = DenseActivationStorage(T::kQ8_0, 2048, 513);
  Require(!tail.packed_rows && !tail.tiled_rows,
          "unaligned consumer requested a packed activation");
  namespace recurrent = gufo::hip::recurrent;
  constexpr auto launch = +[] {};
  const auto entry = recurrent::DeltaConvolutionEntry(launch);
  const recurrent::ProjectionRegistry<decltype(+launch)> convolution(
      {&entry, 1});
  const recurrent::ProjectionShape shape{12288, 2048, 8192, 4};
  Require(convolution.Resolve("delta_convolution", T::kQ8_0, shape) &&
              !convolution.Resolve("delta_convolution", T::kF16, shape) &&
              !convolution.Resolve("delta_convolution", T::kQ8_0,
                                   {12288, 2048, 8193, 4}),
          "convolution must bind its own format and boundary");
}

static void CheckMoeFormatCombinations() {
  namespace moe = gufo::hip::moe;
  using T = gufo::core::GgmlType;
  constexpr moe::BankLayout q4{T::kQ4_K, 512, 2048, 64, true};
  constexpr moe::BankLayout q5{T::kQ5_K, 512, 2048, 64, true};
  constexpr moe::BankLayout shared{T::kQ8_0, 2048, 512, 1, true};
  constexpr moe::BankLayout native{{}, 512, 2048, 64, true};
  Require(moe::Supports(moe::kTiledPair, q4) &&
              !moe::Supports(moe::kTiledPair, q5) &&
              moe::Supports(moe::kGatedPair, q5, 8) &&
              !moe::Supports(moe::kGatedPair, q5, 33) &&
              !moe::PairedBank(q4, q5),
          "mixed routed pair and gated assignment limits");
  auto tail = shared;
  tail.cols += 1;
  Require(moe::Supports(moe::kSharedHalf, shared) &&
              moe::Supports(moe::kSharedTiled, shared) &&
              !moe::Supports(moe::kSharedTiled, tail) &&
              !moe::Supports(moe::kSharedHalf, native) &&
              moe::Supports(moe::kDescriptor, native) &&
              !moe::Supports(moe::kDescriptor, q4),
          "packed shared down and native descriptor capability");
}

int main() {
  try {
    CheckMoeFormatCombinations();
    CheckActivationStorage();
    CheckResidentExecutionPolicy();
    CheckGdnPlan();
    CheckMoePlan();
    CheckDenseAndCombine();
    CheckBatchPlans();
    CheckLoraRoutes();
    CheckAttentionTiles();
    CheckAttentionSchedule();
    CheckMtpCostTable();
    CheckKernelRegistry();
    CheckPinned(FlashNext(), "Flash-Next");
    CheckPinned(Qwen4(), "Qwen4");
    CheckMeasuredTables();
    CheckFlashNext();
    CheckQwen4();
    CheckSynthetic();
    CheckUploadEncoding();
    CheckUploadRoleFormats();
    CheckExecutorShapeRules();
    CheckDenseF16Unmeasured();
  } catch (const std::exception& e) {
    std::cerr << "route_policy_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "route_policy_test: ok\n";
  return 0;
}
