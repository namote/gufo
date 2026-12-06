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

#include "src/families/decoder/moe.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/families/decoder/recurrent.hpp"
#include "src/families/decoder/residual.hpp"
#include "src/models/qwen4exp/adaptation.hpp"
#include "src/models/qwen4exp/host_reencode.hpp"
#include "src/models/qwen4exp/kernels/rocm/recurrent_shape.hpp"
#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/batch_plan.hpp"
#include "tests/support/launch_plan.hpp"

namespace decoder = gufo::families::decoder;
namespace qfn = gufo::models::qwen4exp;
namespace route = qfn::route;
using route::DenseF16Tile;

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

/// A geometry no profile has: hidden 3072, rank 384, 32 query heads, 64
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

constexpr bool RowTilesDivide(std::uint64_t m, std::uint32_t group) {
  return group != 0 && m != 0 && m % 256 == 0 && (m / 256) % group == 0;
}

DenseF16Tile DenseF16WideTile(std::uint64_t m, std::uint64_t k,
                              std::uint64_t batch) {
  if (m == 10240 && k == 320 && batch >= 1024 && RowTilesDivide(m, 8))
    return DenseF16Tile::kHcUpGrouped8;
  if (batch >= 1024 && m == 2560 && k == 6144 && RowTilesDivide(m, 5))
    return DenseF16Tile::kOutProjGrouped5;
  if (batch >= 1024 && (m == 16384 || m == 13312) && k == 2560)
    return DenseF16Tile::kSsmQkvTile;
  if (batch >= 1024 && m == 2560 && RowTilesDivide(m, 2))
    return DenseF16Tile::kSharedDownGrouped2;
  return DenseF16Tile::kGeneric;
}

route::FusedHcMixerKernel FusedHcMixer(std::uint32_t hc, std::uint32_t hidden,
                                       std::uint32_t rank) {
  if (hc != 4)
    return route::FusedHcMixerKernel::kNone;
  if (hidden == 2560 && rank == 320)
    return route::FusedHcMixerKernel::kHidden2560Rank320;
  if (hidden == 2048 && rank == 256)
    return route::FusedHcMixerKernel::kHidden2048Rank256;
  return route::FusedHcMixerKernel::kNone;
}

route::HcProjection HcFusedProjectionKernel(std::uint32_t hc,
                                            std::uint32_t hidden,
                                            std::uint32_t rank) {
  if (hc == 4 && hidden == 2560 && rank == 320)
    return route::HcProjection::kRowGroup8;
  if (hc == 4 && hidden == 2048 && rank == 256 &&
      RowTilesDivide(4 * hidden, 32))
    return route::HcProjection::kRowGroup32;
  return route::HcProjection::kNone;
}

bool HcDownF16Tiles(std::uint32_t rows, std::uint32_t cols) {
  return (rows == 320 && cols == 10240) || (rows == 256 && cols == 8192);
}

bool HcDownTiles(std::uint32_t rows, std::uint32_t cols) {
  return rows == 320 && cols == 10240;
}

bool HcDownDeepF16(std::uint32_t hc, std::uint32_t rank, std::uint32_t rows,
                   std::uint32_t cols) {
  return hc == 4 && rank == 320 && HcDownTiles(rows, cols);
}

/// The batch chunk rule chosen by hidden size, as before.
std::uint32_t WideBatchChunk(std::uint32_t hidden, std::uint32_t w_rows,
                             std::uint32_t w_cols, std::uint32_t batch_rows,
                             std::uint32_t decode_rows) {
  const bool tiles = hidden == 2048 ? w_rows >= 256
                                    : (w_cols == 2560 && w_rows >= 1024) ||
                                          (w_cols == 320 && w_rows == 10240);
  if (!tiles)
    return decode_rows;
  return w_cols == hidden && w_rows >= 8192 && batch_rows > 32 &&
                 batch_rows <= 48
             ? 48U
             : 32U;
}

route::QkvEpilogue AttentionQkvEpilogueKernel(
    std::uint32_t rows, std::uint32_t cols, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rotary) {
  if (rows == 13312 && cols == 2560 && heads == 24 && kv_heads == 2 &&
      head_dim == 256 && rotary == 64)
    return route::QkvEpilogue::kHeads24;
  if (rows == 9216 && cols == 2048 && heads == 16 && kv_heads == 2 &&
      head_dim == 256 && rotary == 64)
    return route::QkvEpilogue::kHeads16;
  return route::QkvEpilogue::kNone;
}

route::SsmConv SsmFusedConvKernel(std::uint64_t m, std::uint64_t k,
                                  std::uint64_t channels) {
  if (m == 16384 && k == 2560 && channels == 10240)
    return route::SsmConv::kFlash;
  if (m == 12288 && k == 2048 && channels == 8192)
    return route::SsmConv::kQwen4;
  return route::SsmConv::kNone;
}

route::SsmOutF16 SsmOutF16Kernel(std::uint32_t rows, std::uint32_t cols) {
  if (rows == 2560 && cols == 6144)
    return route::SsmOutF16::kRowGroup5;
  if (rows == 2048 && cols == 4096 && RowTilesDivide(rows, 4))
    return route::SsmOutF16::kRowGroup4;
  return route::SsmOutF16::kNone;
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
    return route::WmmaPrefill::kHeads24;
  if (heads == 16)
    return route::WmmaPrefill::kHeads16;
  return route::WmmaPrefill::kNone;
}

bool RoutedDownByExpert(std::uint32_t k) {
  return k == 640 || k == 512;
}

}  // namespace legacy

/// The weight shapes (rows x K) a Config's dense, HC and expert matrices
/// have, plus the transposed and K-only variants a launch can see.
std::vector<route::MatrixShape> TensorShapes(const qfn::Config& c) {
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
  DenseF16Tile hc_up_tile;
  route::QkvEpilogue attention_qkv_epilogue;
  route::SsmConv ssm_fused_conv;
  route::SsmOutF16 ssm_out_half;
  DenseF16Tile ssm_out_tile;
  DenseF16Tile shared_down_tile;
  bool w8a8_wave64_out_projection;
  bool blaslt_owns_hidden_k;
};

ShapeRoutes ShapeRoutesFor(const qfn::Config& c) {
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t qkv_rows = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  return {
      route::HcDownDeepF16(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim),
      route::HcDownSiluQ8(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim),
      route::DenseF16WideTile(hc_dim, c.hc_low_rank, 1024),
      route::AttentionQkvEpilogueKernel(qkv_rows, c.hidden_size, c.num_heads,
                                        c.num_kv_heads, c.head_dim,
                                        c.rotary_dim),
      route::SsmFusedConvKernel(c.SsmConvChannels() + c.SsmValueDim(),
                                c.hidden_size, c.SsmConvChannels()),
      route::SsmOutF16Kernel(c.hidden_size, c.SsmValueDim()),
      route::DenseF16WideTile(c.hidden_size, c.SsmValueDim(), 1024),
      route::DenseF16WideTile(c.hidden_size, c.shared_expert_ff, 1024),
      route::W8A8Wave64OutProjection(1024, c.hidden_size, c.AttentionQDim()),
      route::BlasLtOwnsHiddenK(c.hidden_size, c.hidden_size),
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
  const std::uint32_t ssm_in = c.SsmConvChannels() + c.SsmValueDim();
  // Config-level fields, as the former RoutePolicyFor computed them.
  Require(p.fused_hc_mixer == legacy::FusedHcMixer(c.hc_count, h, r),
          tag + "fused HC mixer");
  Require(p.hc_projection == legacy::HcFusedProjectionKernel(c.hc_count, h, r),
          tag + "HC projection");
  Require(
      sr.hc_down_deep_f16 == legacy::HcDownDeepF16(c.hc_count, r, r, hc_dim),
      tag + "HC down deep");
  Require(sr.hc_down_silu_q8 == legacy::HcDownDeepF16(c.hc_count, r, r, hc_dim),
          tag + "HC down SiLU Q8");
  Require(p.hc_down_mmq_special == legacy::HcDownTiles(r, hc_dim),
          tag + "HC down mmq");
  Require(sr.hc_up_tile == legacy::DenseF16WideTile(hc_dim, r, 1024),
          tag + "HC up tile");
  Require(sr.attention_qkv_epilogue == legacy::AttentionQkvEpilogueKernel(
                                           qkv, h, c.num_heads, c.num_kv_heads,
                                           c.head_dim, c.rotary_dim),
          tag + "QKV epilogue");
  Require(sr.ssm_fused_conv ==
              legacy::SsmFusedConvKernel(ssm_in, h, c.SsmConvChannels()),
          tag + "SSM fused conv");
  Require(sr.ssm_out_half == legacy::SsmOutF16Kernel(h, c.SsmValueDim()),
          tag + "SSM out F16");
  Require(sr.ssm_out_tile == legacy::DenseF16WideTile(h, c.SsmValueDim(), 1024),
          tag + "SSM out tile");
  Require(sr.shared_down_tile ==
              legacy::DenseF16WideTile(h, c.shared_expert_ff, 1024),
          tag + "shared down tile");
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
  Require(sr.blaslt_owns_hidden_k, tag + "blaslt");
  Require(p.routed_down_by_expert == legacy::RoutedDownByExpert(c.expert_ff),
          tag + "routed down by expert");

  // Launch-site predicates at every tensor shape and pass width.
  const std::uint64_t batches[] = {1,  8,    9,    33,   48,   49,  95,
                                   96, 1023, 1024, 1025, 2048, 4096};
  for (const route::MatrixShape s : TensorShapes(c)) {
    const std::string at =
        tag + std::to_string(s.rows) + " x " + std::to_string(s.cols) + " ";
    for (const std::uint64_t b : batches) {
      Require(route::DenseF16WideTile(s.rows, s.cols, b) ==
                  legacy::DenseF16WideTile(s.rows, s.cols, b),
              at + "DenseF16 tile");
      Require(route::W8A8Wave64OutProjection(b, s.rows, s.cols) ==
                  legacy::W8A8Wave64OutProjection(b, s.rows, s.cols),
              at + "wave64");
      Require(route::WideBatchChunk(p.wide_batch, h, r, hc_dim, s.rows, s.cols,
                                    static_cast<std::uint32_t>(b), 8) ==
                  legacy::WideBatchChunk(h, s.rows, s.cols,
                                         static_cast<std::uint32_t>(b), 8),
              at + "batch chunk");
    }
    Require(route::HcDownF16Tiles(s.rows, s.cols) ==
                    legacy::HcDownF16Tiles(s.rows, s.cols) ||
                !(s.rows == r && s.cols == hc_dim),
            at + "HcDownF16Tiles at the HC down shape");
    Require(route::HcDownTiles(s.rows, s.cols) ==
                legacy::HcDownTiles(s.rows, s.cols),
            at + "HC down decode tiles");
    Require(route::HcDownMmqSpecial(s.rows, s.cols) ==
                legacy::HcDownTiles(s.rows, s.cols),
            at + "HC down mmq");
    Require(route::HcDownDeepF16(c.hc_count, r, s.rows, s.cols) ==
                    legacy::HcDownDeepF16(c.hc_count, r, s.rows, s.cols) &&
                route::HcDownSiluQ8(c.hc_count, r, s.rows, s.cols) ==
                    legacy::HcDownDeepF16(c.hc_count, r, s.rows, s.cols),
            at + "HC down deep / SiLU Q8");
    Require(route::SmallGemmTailVector(s.cols) == (s.cols == 320),
            at + "SmallGemm tail vector K");
    // The launchers ask with the layer's real shape (SSM out: rows x K).
    if (s.rows == h && s.cols == c.SsmValueDim()) {
      Require(route::SsmOutF16Kernel(s.rows, s.cols) ==
                  legacy::SsmOutF16Kernel(s.rows, s.cols),
              at + "SSM out F16");
      // DenseF16Gemm's strided gate (its only strided caller is this
      // projection): formerly DenseF16WideTile == kOutProjGrouped5.
      for (const std::uint64_t b : batches)
        Require((b >= 1024 && route::SsmOutF16Kernel(s.rows, s.cols) ==
                                  route::SsmOutF16::kRowGroup5) ==
                    (legacy::DenseF16WideTile(s.rows, s.cols, b) ==
                     DenseF16Tile::kOutProjGrouped5),
                at + "strided DenseF16Gemm gate");
    }
    if (s.rows == ssm_in && s.cols == h)
      Require(
          route::SsmFusedConvKernel(s.rows, s.cols, c.SsmConvChannels()) ==
              legacy::SsmFusedConvKernel(s.rows, s.cols, c.SsmConvChannels()),
          at + "SSM conv");
    Require(route::AttentionQkvEpilogueKernel(s.rows, s.cols, c.num_heads,
                                              c.num_kv_heads, c.head_dim,
                                              c.rotary_dim) ==
                legacy::AttentionQkvEpilogueKernel(s.rows, s.cols, c.num_heads,
                                                   c.num_kv_heads, c.head_dim,
                                                   c.rotary_dim),
            at + "QKV epilogue");
  }
  // HcDownF16Gemm at the real HC down shape (the only shape it is called
  // with), and the launchers' own questions.
  Require(route::HcDownF16Tiles(r, hc_dim) == legacy::HcDownF16Tiles(r, hc_dim),
          tag + "HcDownF16Tiles");
  Require(route::HcFusedProjectionKernel(4, h, r) ==
              legacy::HcFusedProjectionKernel(4, h, r),
          tag + "HcMixF16Gemm launcher");
  const std::uint32_t launcher_rows = 2 * (c.num_heads + c.num_kv_heads) * 256;
  Require(route::AttentionQkvEpilogueKernel(launcher_rows, h, c.num_heads,
                                            c.num_kv_heads, 256, 64) ==
              legacy::AttentionQkvEpilogueKernel(launcher_rows, h, c.num_heads,
                                                 c.num_kv_heads, 256, 64),
          tag + "AttentionF16Gemm launcher");
  for (const std::uint32_t k : {c.expert_ff, h, c.shared_expert_ff})
    Require(route::RoutedDownByExpert(k) == legacy::RoutedDownByExpert(k),
            tag + "routed down K");
}

// The measured tables keep their former shapes exactly, at any shape.
void CheckMeasuredTables() {
  const std::uint64_t ms[] = {0,     8,     64,    256,   320,  512,  640,
                              2048,  2560,  4096,  5120,  6144, 8192, 9216,
                              10240, 12288, 13312, 16384, 20480};
  const std::uint64_t ks[] = {0,    32,   256,  320,  512,  640,  2048,
                              2560, 4096, 5120, 6144, 8192, 10240};
  const std::uint64_t batches[] = {0, 1, 95, 96, 512, 1023, 1024, 4096};
  for (auto m : ms)
    for (auto k : ks)
      for (auto b : batches) {
        Require(route::DenseF16WideTile(m, k, b) ==
                    legacy::DenseF16WideTile(m, k, b),
                "DenseF16WideTile differs from the measured chain");
        Require(route::W8A8Wave64OutProjection(b, m, k) ==
                    legacy::W8A8Wave64OutProjection(b, m, k),
                "wave64 differs from the measured shape");
      }
  // Flash-Next's batch chunk list, at any shape.
  const std::uint32_t dims[] = {0,    128,  256,  320,   640,   1024, 2048,
                                2560, 8192, 8193, 10240, 13312, 16384};
  const std::uint32_t rows[] = {0, 1, 8, 32, 33, 47, 48, 49, 64, 96};
  Require(
      route::WideBatchRule(2560, 320) == route::WideBatch::kHiddenRowsAndHcDown,
      "Flash-Next keeps its measured batch chunk list");
  for (auto w_rows : dims)
    for (auto w_cols : dims)
      for (auto r : rows)
        Require(route::WideBatchChunk(route::WideBatch::kHiddenRowsAndHcDown,
                                      2560, 320, 10240, w_rows, w_cols, r, 8) ==
                    legacy::WideBatchChunk(2560, w_rows, w_cols, r, 8),
                "WideBatchChunk differs from the measured list");
  for (std::uint32_t k = 0; k <= 12288; k += 32)
    Require(route::SmallGemmTailVector(k) == (k == 320),
            "SmallGemm tail vector K");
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
  Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2560Rank320,
          "Flash-Next fused HC mixer (2560/320)");
  Require(p.hc_projection == route::HcProjection::kRowGroup8,
          "Flash-Next HcDownF16Gemm + HcMixF16Gemm");
  Require(sr.hc_down_deep_f16 && sr.hc_down_silu_q8 && p.hc_down_mmq_special,
          "Flash-Next 320 x 10240 decode HC down kernels");
  Require(p.wide_batch == route::WideBatch::kHiddenRowsAndHcDown,
          "Flash-Next keeps its measured batch chunk shapes");
  Require(sr.hc_up_tile == DenseF16Tile::kHcUpGrouped8,
          "Flash-Next HC up row group 8");
  Require(sr.attention_qkv_epilogue == route::QkvEpilogue::kHeads24,
          "Flash-Next QKV epilogue");
  Require(sr.ssm_fused_conv == route::SsmConv::kFlash,
          "Flash-Next SSM fused conv");
  Require(sr.ssm_out_half == route::SsmOutF16::kRowGroup5,
          "Flash-Next SSM out half route");
  Require(sr.ssm_out_tile == DenseF16Tile::kOutProjGrouped5,
          "Flash-Next out projection row group 5");
  Require(sr.shared_down_tile == DenseF16Tile::kSharedDownGrouped2,
          "Flash-Next shared down row group 2");
  Require(sr.w8a8_wave64_out_projection, "Flash-Next wave64 out projection");
  Require(p.wmma_prefill == route::WmmaPrefill::kHeads24 &&
              p.wmma_context_limit == 262144,
          "Flash-Next WMMA 24-head kernel, 262144 tokens");
  Require(sr.blaslt_owns_hidden_k, "Flash-Next blaslt k == 2560");
  Require(p.routed_down_by_expert, "Flash-Next routed down K == 640");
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
  Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2048Rank256,
          "Qwen4 fused HC mixer (2048/256, qwen4/hc_mix_fused.hip.cpp)");
  Require(p.hc_projection == route::HcProjection::kRowGroup32,
          "Qwen4 fused HC projection with the 32-tile mixer");
  Require(!sr.hc_down_deep_f16 && !sr.hc_down_silu_q8 && !p.hc_down_mmq_special,
          "Qwen4 has no 256 x 8192 decode HC down instance");
  Require(sr.hc_up_tile == DenseF16Tile::kGeneric, "Qwen4 HC up is plain");
  Require(sr.attention_qkv_epilogue == route::QkvEpilogue::kHeads16,
          "Qwen4 16-head QKV epilogue");
  Require(sr.ssm_fused_conv == route::SsmConv::kQwen4,
          "Qwen4 SSM fused conv over 8192 channels");
  Require(sr.ssm_out_half == route::SsmOutF16::kRowGroup4,
          "Qwen4 SSM out F16 route, four row tiles");
  Require(sr.ssm_out_tile == DenseF16Tile::kGeneric &&
              sr.shared_down_tile == DenseF16Tile::kGeneric,
          "Qwen4 out projection and shared down are plain");
  Require(!sr.w8a8_wave64_out_projection, "Qwen4 wave64 route must be off");
  Require(p.wmma_prefill == route::WmmaPrefill::kHeads16 &&
              p.wmma_context_limit == 262144,
          "Qwen4 WMMA prefill takes the 16-head kernel");
  Require(sr.blaslt_owns_hidden_k && route::BlasLtOwnsHiddenK(2048, 2048) &&
              !route::BlasLtOwnsHiddenK(2560, 2048),
          "Qwen4 owns its hidden-size K");
  Require(p.routed_down_by_expert, "Qwen4 routed down K == 512 by expert");
  // Q8_0 batch projections: every matrix of at least 256 rows takes the
  // 32-row tiles, 48 for 33..48 rows of a K 2048 matrix of >= 8192 rows
  // (upstream batch.cpp@816c2f8a).
  Require(p.wide_batch == route::WideBatch::kTallMatrices,
          "Qwen4 takes the general batch chunk rule");
}

// A geometry without a profile gets every route whose kernel is written for
// its shapes, and the generic route where only a fixed-dimension instance
// exists.
void CheckSynthetic() {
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
    Require(p.hc_projection == route::HcProjection::kRowGroup8,
            "48 up tiles: eight-tile groups");
    Require(sr.ssm_out_half == route::SsmOutF16::kRowGroup4,
            "3072-row SSM out: twelve tiles in groups of four");
    Require(p.wide_batch == route::WideBatch::kTallMatrices,
            "unmeasured geometry takes the general batch chunk rule");
    Require(route::WideBatchChunk(p.wide_batch, 3072, 384, 12288, 384, 12288,
                                  64, 8) == 32 &&
                route::WideBatchChunk(p.wide_batch, 3072, 384, 12288, 16384,
                                      3072, 40, 8) == 48 &&
                route::WideBatchChunk(p.wide_batch, 3072, 384, 12288, 128, 3072,
                                      64, 8) == 8,
            "general batch chunks");
    Require(sr.blaslt_owns_hidden_k, "own hidden-size K");
    // Fixed-dimension instances: none for these dimensions.
    Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kNone,
            "no fused decode mixer for 3072 / 384");
    Require(
        !sr.hc_down_deep_f16 && !sr.hc_down_silu_q8 && !p.hc_down_mmq_special,
        "no decode HC down instance for 384 x 12288");
    Require(sr.attention_qkv_epilogue == route::QkvEpilogue::kNone,
            "no 32-head QKV epilogue instance");
    Require(sr.ssm_fused_conv == route::SsmConv::kNone,
            "no 12288-channel SSM conv instance");
    Require(p.wmma_prefill == route::WmmaPrefill::kNone &&
                p.wmma_context_limit == 0,
            "no 32-head WMMA prefill instance");
    // Measured choices: unmeasured shapes take the generic plan.
    Require(sr.hc_up_tile == DenseF16Tile::kGeneric &&
                sr.ssm_out_tile == DenseF16Tile::kGeneric &&
                sr.shared_down_tile == DenseF16Tile::kGeneric &&
                !sr.w8a8_wave64_out_projection && !p.routed_down_by_expert,
            "unmeasured shapes take the generic tile plans");
  }
  {
    // The 16-head QKV epilogue, 16-head WMMA prefill and the 8192-channel
    // SSM conv fix only their head and channel counts: another hidden size
    // (K 3072) keeps them.
    const qfn::Config c = SyntheticQwen4Heads();
    const route::RoutePolicy p = route::RoutePolicyFor(c);
    const ShapeRoutes sr = ShapeRoutesFor(c);
    Require(sr.attention_qkv_epilogue == route::QkvEpilogue::kHeads16,
            "16-head QKV epilogue at K 3072");
    Require(sr.ssm_fused_conv == route::SsmConv::kQwen4,
            "8192-channel SSM conv at K 3072");
    Require(p.wmma_prefill == route::WmmaPrefill::kHeads16,
            "16-head WMMA prefill at hidden 3072");
    Require(p.hc_projection == route::HcProjection::kRowGroup8 &&
                sr.ssm_out_half == route::SsmOutF16::kRowGroup4,
            "generic HC pair and SSM out at hidden 3072");
    Require(p.fused_hc_mixer == route::FusedHcMixerKernel::kNone,
            "the fused decode mixer is compiled for 2048 / 256 only");
  }
  // Legality edges of the rules.
  Require(!route::HcDownF16Tiles(352, 10240) &&
              !route::HcDownF16Tiles(320, 10248) &&
              !route::HcDownF16Tiles(0, 10240) && route::HcDownF16Tiles(64, 32),
          "HcDownF16Tiles needs rows % 64 and K % 32");
  Require(route::HcFusedProjectionKernel(4, 1024, 256) ==
                  route::HcProjection::kRowGroup8 &&
              route::HcFusedProjectionKernel(4, 1088, 256) ==
                  route::HcProjection::kNone &&
              route::HcFusedProjectionKernel(4, 4096, 256) ==
                  route::HcProjection::kRowGroup32 &&
              route::HcFusedProjectionKernel(4, 2560, 288) ==
                  route::HcProjection::kNone &&
              route::HcFusedProjectionKernel(2, 2560, 320) ==
                  route::HcProjection::kNone &&
              route::HcFusedProjectionKernel(4, 2592, 320) ==
                  route::HcProjection::kNone,
          "HC pair rule: four streams, whole tiles, a dividing row group");
  Require(
      route::SsmOutF16Kernel(2304, 4096) == route::SsmOutF16::kNone &&
          route::SsmOutF16Kernel(5120, 4096) == route::SsmOutF16::kRowGroup5 &&
          route::SsmOutF16Kernel(2560, 6150) == route::SsmOutF16::kNone,
      "SSM out rule: a dividing row group, K % 32");
  Require(
      route::SsmFusedConvKernel(16384, 2560, 10240) == route::SsmConv::kFlash &&
          route::SsmFusedConvKernel(10240, 2560, 10240) ==
              route::SsmConv::kNone &&
          route::SsmFusedConvKernel(16384, 2570, 10240) ==
              route::SsmConv::kNone &&
          route::SsmFusedConvKernel(16400, 2560, 10240) ==
              route::SsmConv::kNone &&
          route::SsmFusedConvKernel(10496, 2560, 10240) ==
              route::SsmConv::kNone &&
          route::SsmFusedConvKernel(16640, 2560, 10240) ==
              route::SsmConv::kNone,
      "SSM conv rule: z rows after the channels, whole tile pairs, K % 32");
  Require(route::AttentionQkvEpilogueKernel(13312, 3072, 24, 2, 256, 64) ==
                  route::QkvEpilogue::kHeads24 &&
              route::AttentionQkvEpilogueKernel(13312, 2570, 24, 2, 256, 64) ==
                  route::QkvEpilogue::kNone &&
              route::AttentionQkvEpilogueKernel(13056, 2560, 24, 2, 256, 64) ==
                  route::QkvEpilogue::kNone &&
              route::AttentionQkvEpilogueKernel(13312, 2560, 24, 2, 256, 32) ==
                  route::QkvEpilogue::kNone,
          "QKV epilogue rule: instance heads, stacked rows, K % 32");
  // The instance tables answer their own kernels' compiled constants.
  Require(
      route::QkvEpilogueDims(route::QkvEpilogue::kHeads24).heads == 24 &&
          route::QkvEpilogueDims(route::QkvEpilogue::kHeads16).heads == 16 &&
          route::SsmConvChannels(route::SsmConv::kFlash) == 10240 &&
          route::SsmConvChannels(route::SsmConv::kQwen4) == 8192,
      "instance lookups");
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
  // The deployed pack's general.name: changing it changes the served model
  // id and the Qwen3.8 chat-template identification.
  Require(flash.model_name == "Qwen3.8 Flash Next", "Flash-Next model name");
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
  Require(!flash.precision.bf16_matrices_as_f16,
          "Flash-Next keeps BF16 weights as BF16");
  Require(flash.kernels_qualified, "Flash-Next kernels are qualified");
  Require(flash.chat_family == ChatTemplateFamily::kQwen38,
          "Flash-Next formats Qwen3.8 prompts");
  Require(flash.mtp_costs == &qfn::kFlashNextMtpCosts,
          "Flash-Next prices drafts with its measured table");

  const qfn::ProfileTraits q4 = qfn::Traits(qfn::Profile::kQwen4_35bA3b);
  Require(q4.name == "qwen4-35b-a3b" &&
              qfn::ProfileName(qfn::Profile::kQwen4_35bA3b) == "qwen4-35b-a3b",
          "Qwen4 name");
  Require(q4.model_name == "Qwen4 35B A3B" &&
              q4.model_name.find("Qwen4") != std::string_view::npos,
          "Qwen4 model name (identifies a Qwen4 artifact)");
  // Matching by dimensions: each profile's own, the PLE head dimension only
  // with a PLE layer, nothing for another geometry.
  for (const qfn::Profile profile : qfn::kProfiles) {
    qfn::ProfileDims d = qfn::Traits(profile).dims;
    Require(qfn::MatchProfile(d, true) == profile, "profile matches its dims");
    d.ple_head_dim += 16;
    Require(
        !qfn::MatchProfile(d, true) && qfn::MatchProfile(d, false) == profile,
        "PLE head dimension counts only with a PLE layer");
    d.hidden += 64;
    Require(!qfn::MatchProfile(d, false), "another hidden size matches none");
  }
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
  Require(q4.precision.bf16_matrices_as_f16,
          "Qwen4 BF16 matrices must run with F16 activations");
  Require(q4.kernels_qualified, "Qwen4 kernels are qualified");
  Require(q4.chat_family == ChatTemplateFamily::kQwen4,
          "Qwen4 formats Qwen4 prompts");
  // Unmeasured on Qwen4: the Flash-Next table, marked as such.
  Require(q4.mtp_costs == &qfn::kFlashNextMtpCosts,
          "Qwen4 borrows the Flash-Next MTP table, unmeasured");

  // Corners of the measured table, so an edit of its values shows here.
  const qfn::MtpCostTable& t = qfn::kFlashNextMtpCosts;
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
    Require(qfn::CanDecodeF32(type), "every inject decoding has a decoder");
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
  // The Q8_0 copy of a native Q6_K head only exists for a draft head.
  Require(route::NeedsQ8DraftHeadCopy(UploadEncoding::kNativeQ6K, true) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kNativeQ6K, false) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kAsStored, true) &&
              !route::NeedsQ8DraftHeadCopy(UploadEncoding::kQ8_0, true),
          "Q8_0 head copy only for a native Q6_K head with a draft head");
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
          Require(qfn::CanEncodeQ8_0(type), at + "needs a host Q8_0 encoder");
          break;
        case UploadEncoding::kF32:
          Require(qfn::CanDecodeF32(type), at + "needs a host F32 decoder");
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
  for (const route::MatrixShape& s : TensorShapes(c))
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
  using namespace route;
  using namespace decoder;
  using namespace gufo::core::plan;
  // CPU recorders stand in for the same family entries as the resident layer.
  const auto names = std::to_array<std::string_view>({"router",
                                                      "topk",
                                                      "fused_router",
                                                      "topk_tiles",
                                                      "expert_counts",
                                                      "shared_gate",
                                                      "shared_down",
                                                      "shared_half",
                                                      "shared_tiled",
                                                      "shared_narrow_half",
                                                      "shared_prefill",
                                                      "shared_fast",
                                                      "half_input",
                                                      "compact",
                                                      "tile_map",
                                                      "wide_map",
                                                      "wide_gate",
                                                      "wmma_gate",
                                                      "wide_down_q5",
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
                         .wide_down_q5 = true,
                         .defer_vec = true};
  Require(run(gguf, FuseRouter | DecodeOverlap | InputQ8 | DeferredResult) ==
              V{"fused_router", "fork", "shared_gate", "shared_down",
                "gated_preq", "down_vec", "join", "return_vec"},
          "decode router rewrite and side join before consuming shared rows");
  Require(run(gguf, PrefillMoe | WideRows | MatrixExperts | MatrixSlots |
                        FitsMoe | InputHalf | HalfResult) ==
              V{"router", "topk", "expert_counts", "fork", "shared_gate",
                "shared_half", "wide_map", "compact", "wide_gate",
                "wide_down_q5", "join", "return_half"},
          "padded WMMA consumes the producer's half rows");
  Require(run(gguf, PrefillMoe | WideRows | MatrixExperts | MatrixSlots |
                        FitsMoe | HalfResult) ==
              V{"half_input", "router", "topk", "expert_counts", "fork",
                "shared_gate", "shared_half", "wide_map", "compact",
                "wide_gate", "wide_down_q5", "join", "return_half"},
          "router publishes narrowed rows before the shared side lane");
  auto adapted = gguf;
  adapted.gate_terms = adapted.down_terms = true;
  Require(run(adapted, RoutedOnly) == V{"pair_vec", "routed_gate_terms",
                                        "expert_swiglu", "down_vec",
                                        "routed_down_terms", "epilogue_vec"},
          "adapted batch experts consume existing shared and router rows");
  Require(run(adapted, RoutedOnly | PrefillMoe) ==
              V{"tile_map", "compact", "half_input", "adapted_wmma_gate",
                "half_gate_terms", "adapted_wmma_down", "half_down_terms",
                "epilogue_half"},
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
  using qfn::rocm::GdnPrefillRoute;
  alignas(16) float storage[4]{};
  auto prefill = [&](bool split, bool stable, unsigned taps, float* z) {
    return qfn::rocm::SelectGdnPrefill(split, false, stable, false, taps, false,
                                       true, storage, 4, z, 4, storage, 4);
  };
  Require(prefill(true, true, 4, storage) == GdnPrefillRoute::kConvolve &&
              prefill(true, false, 4, storage) == GdnPrefillRoute::kPrefill,
          "both fused prefill kernels require the output projection to rotate");
  Require(prefill(false, true, 4, storage) == GdnPrefillRoute::kDecode &&
              prefill(true, true, 3, storage + 2) == GdnPrefillRoute::kDecode,
          "split alignment and tap legality decide the rotating epilogue");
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
      {"out_half4", record.operator()<'4'>()},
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
                               .half_group = 4,
                               .plain_alpha = true,
                               .fused_alpha = true,
                               .tiled = true,
                               .q8 = true,
                               .side = true,
                               .q8_inputs = 3};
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
          "hcfar4",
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
    return trace(route::BatchMoe(serial, shared_q8 || router_q8, shared_q8,
                                 routed_q4, supplied, router_q8));
  };
  Require(
      moe(true, false, false, false, false) == "L" &&
          moe(false, true, true, false, true) == "prkqsGD+" &&
          moe(false, true, true, true, true) == "rkqsGD+" &&
          moe(false, false, false, false, false) == "rkgsE",
      "batch MoE shares one input conversion and joins routed and shared rows");
  const auto inputs = [&](bool packed, bool grouped, bool linear, bool terms) {
    return trace(route::BatchInputs(packed, grouped, linear, terms));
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
      {"head_q6", "exl3", "exl3_prefill", "stable", "plain_prefill", "small",
       "sgemm", "hgemm", "bgemm", "vec", "half_gemm", "tiled_gemm", "batch_vec",
       "pack_rows", "pack_batch", "half", "bfloat", "tile"});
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
  const DensePlans q8({DenseWeight::kQ8, false, true, false, 32, 48}, kernels);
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
  Require(q8[DenseBatch | DenseMatrix | DenseMid].layout.chunk == 48 &&
              q8[DenseBatch | DenseMatrix | DenseLarge].layout.chunk == 32 &&
              &q8[DenseQ8] == &q8[DenseQ8 | DenseMid],
          "ragged vector slabs and interned decode");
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
  constexpr auto hc_names = std::to_array<std::string_view>(
      {"settle_residual", "sum_half", "sum_vector", "sum_exl3", "ablate",
       "hc_moe_half", "next_mixer", "hc_wide", "hc_q8", "hc"});
  const auto hc = gufo::test::KernelTableFor(hc_names);
  const auto combine = [&](CombineGeometry g, MoeRows op, unsigned key) {
    return trace(BuildCombinePlan(SelectCombine(g, unsigned(op) | key), hc),
                 hc_names);
  };
  const CombineGeometry wide{true, true, true, false, false, true},
      prompt{false, true, false, true, true, true};
  Require(combine(wide, MoeRows::kVector, Norm | NextMixer) ==
                  Names{"next_mixer"} &&
              combine(wide, MoeRows::kVector, Norm | NextMixer | Ablate) ==
                  Names{"sum_vector", "ablate", "hc_q8"} &&
              combine(wide, MoeRows::kHalf, Norm | Matrix | HalfResidual) ==
                  Names{"hc_moe_half"} &&
              combine(wide, MoeRows::kHalf, Matrix | HalfResidual | Ablate) ==
                  Names{"settle_residual", "sum_half", "ablate", "hc"} &&
              combine(prompt, MoeRows::kExl3,
                      Matrix | Prompt | Norm | FitsNorm) == Names{"hc"},
          "MoE combine honors prior residual and ablation barriers");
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

int main() {
  try {
    CheckGdnPlan();
    CheckMoePlan();
    CheckDenseAndCombine();
    CheckBatchPlans();
    CheckLoraRoutes();
    CheckAttentionTiles();
    CheckAttentionSchedule();
    CheckProfileTable();
    CheckPinned(FlashNext(), "Flash-Next");
    CheckPinned(Qwen4(), "Qwen4");
    CheckMeasuredTables();
    CheckRowGroups();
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
