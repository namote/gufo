#include "src/families/decoder/trunk_plan.hpp"
#include "src/families/decoder/workspace.hpp"
#include "src/kernels/rocm/gemm/projection_bands.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/model_programs.hpp"
#include "src/models/qwen/prompt_plan.hpp"
#include "tests/models/qwen27b/batch_plan_cases.hpp"

namespace {
using namespace gufo;
using namespace models::qwen;
using core::plan::LaunchList;
using T = core::GgmlType;
constexpr auto names = std::to_array<std::string_view>({"embed",
                                                        "batch_embed",
                                                        "image",
                                                        "head_norm",
                                                        "head_rotated",
                                                        "head",
                                                        "head_exl3",
                                                        "head_terms",
                                                        "argmax",
                                                        "prompt_argmax",
                                                        "input_norm",
                                                        "qkv",
                                                        "qkv_terms",
                                                        "unpack",
                                                        "q_norm",
                                                        "k_norm",
                                                        "rope",
                                                        "qk_rope_store",
                                                        "tail_write",
                                                        "kvarn_attention",
                                                        "split_attention",
                                                        "attention",
                                                        "ssm_inputs",
                                                        "ssm_terms",
                                                        "recurrence",
                                                        "gemv",
                                                        "writer_terms",
                                                        "writer_direction",
                                                        "writer_add",
                                                        "ffn_norm",
                                                        "gate_swiglu",
                                                        "down_terms",
                                                        "mlp_direction",
                                                        "ffn_add",
                                                        "residual_direction",
                                                        "tap",
                                                        "gate_terms",
                                                        "swiglu",
                                                        "norm",
                                                        "quantize",
                                                        "bf16_gemm",
                                                        "qk_store",
                                                        "wmma",
                                                        "bf16_context",
                                                        "kvarn_pass",
                                                        "kvarn_prefill",
                                                        "capture_ssm",
                                                        "row_split",
                                                        "residual",
                                                        "bf16_swiglu",
                                                        "f32_gemm",
                                                        "q8_gemm",
                                                        "exl3",
                                                        "exl3_wmma",
                                                        "half_norm",
                                                        "half_pair",
                                                        "half_residual",
                                                        "half_gemm",
                                                        "half_qkv_terms",
                                                        "half_context",
                                                        "half_gate_terms",
                                                        "half_swiglu",
                                                        "half_up_swiglu",
                                                        "half_writer_terms",
                                                        "q8_norm",
                                                        "pair_q8_swiglu",
                                                        "q8_context",
                                                        "pair_q8"});
const auto table = test::KernelTableFor(names);
TextProgram Check(LaunchList list,
                  std::initializer_list<std::string_view> sequence) {
  const auto layer = list.launches.front().layer;
  auto program = core::plan::BuildPlan(std::move(list), table);
  std::vector<std::size_t> trace;
  if (!core::plan::ExecutePlan(program, &trace) ||
      !std::ranges::equal(trace, sequence, {},
                          [](auto i) { return names[i]; }) ||
      !std::ranges::all_of(program, [&](const auto& op) {
        return op.layer == layer && op.shape.from_pass;
      }))
    throw std::runtime_error("incorrect 27B launch order or shape");
  return program;
}
void CheckProjectionBands() {
  unsigned calls = 0, generation = 1;
  auto bind = [&](std::size_t n) {
    ++calls;
    return n == 2 ? 0U : generation;
  };
  hip::gemm::ProjectionBands<unsigned> mixed(13, false, bind),
      native(13, true, bind);
  ++generation;
  using Band = std::pair<std::size_t, unsigned>;
  const auto replay = [&](const auto& plan, std::size_t rows,
                          std::initializer_list<Band> expected) {
    std::vector<Band> actual;
    plan.ForEach(rows, [&](auto span, auto backend) {
      actual.emplace_back(span, backend);
    });
    if (!std::ranges::equal(actual, expected) || calls != 5)
      throw std::runtime_error("BF16 row bands changed after binding");
  };
  replay(mixed, 11, {{8, 1}, {2, 0}, {1, 1}});
  replay(mixed, 13, {{13, 1}});
  replay(native, 11, {{11, 0}});
  replay(native, 0, {});
  try {
    native.ForEach(14, [](auto, auto) {});
  } catch (const std::out_of_range&) {
    return;
  }
  throw std::runtime_error("BF16 row band exceeded capacity");
}
void CheckExl3Rows() {
  models::QwenLayerWeights weights;
  ModelConfig config;
  gufo::quant::exl3::DeviceLinear small{}, large{};
  small.k = 512;
  small.n = 256;
  large.k = 8192;
  large.n = 8192;
  weights.ffn_gate.exl3 = &small;
  weights.ffn_up.exl3 = &large;
  for (unsigned rows : {1, 8, 9, 16, 17, 65}) {
    const unsigned key =
        (rows >= hip::kExl3WmmaMinRowsLarge ? LargeExl3Wmma : 0U) |
        (rows >= hip::kExl3WmmaMinRows ? SmallExl3Wmma : 0U);
    PromptFragment plan{{{}, 0}, config, weights, key, {}};
    if (plan.Matrix(Wg, small.n, small.k).kernel !=
            (rows >= 17 ? "exl3_wmma" : "exl3") ||
        plan.Matrix(Wu, large.n, large.k).kernel !=
            (rows >= 9 ? "exl3_wmma" : "exl3"))
      throw std::runtime_error("EXL3 row class bound the wrong projection");
  }
}
void CheckResidentPrograms() {
  hip::QwenModelPrograms model;
  const hip::QwenProgramKey key{1, 0, 0, true, true};
  unsigned bindings = 0;
  const auto bind = [&] {
    ++bindings;
    return hip::QwenPassPrograms{};
  };
  const auto* first = &model.Get(key, bind);
  if (&model.Get(key, bind) != first || bindings != 1)
    throw std::runtime_error("session rebound resident 27B programs");
  for (auto other : {hip::QwenProgramKey{2, 0, 0, true, true},
                     {1, 8, 0, true, true},
                     {1, 0, 17, true, true},
                     {1, 0, 0, false, true},
                     {1, 0, 0, true, false}})
    if (&model.Get(other, bind) == first)
      throw std::runtime_error("27B programs crossed policy or workspace");
}
void CheckSingle() {
  models::QwenModelWeights weights;
  auto& c = weights.config;
  c.num_layers = 64;
  c.hidden_size = 5120;
  c.intermediate_size = 17408;
  c.num_attention_heads = 24;
  c.ssm_inner_size = 6144;
  c.ssm_time_step_rank = 48;
  constexpr auto carry_names = std::to_array<std::string_view>(
      {"prepare_kvarn_pass", "prepare_kvarn_prefill"});
  for (bool packed : {false, true}) {
    auto carry = core::plan::BuildPlan(TextCarry(16, true, packed),
                                       test::KernelTableFor(carry_names));
    std::vector<std::size_t> trace;
    if (!core::plan::ExecutePlan(carry, &trace) ||
        trace != std::vector<std::size_t>{unsigned(packed)} ||
        carry[0].writes.size() != 16 || carry[0].reads != carry[0].writes)
      throw std::runtime_error("wrong carried KVarN layer planes");
  }
  Check(TextEmbedding(false), {"embed", "image"});
  Check(TextEmbedding(true), {"batch_embed", "image"});
  Check(TextHead(weights, false),
        {"head_norm", "head", "head_terms", "argmax"});
  Check(TextHead(weights, true),
        {"head_norm", "head", "head_terms", "prompt_argmax"});
  const TextTerms terms{true, true, true, true, true};
  models::QwenLayerWeights w;
  for (auto ref : text_matrices)
    (w.*ref).type = T::kBF16;
  w.attn_k_norm = w.attn_q_norm = {&w, T::kF32, 256};
  PromptRules rules{.fused_qk = true,
                    .wmma = true,
                    .split_ssm = true,
                    .norm_q8 = true,
                    .directions = true};
  for (unsigned l = 0; l < c.num_layers; ++l) {
    w.is_full_attention = l % 4 == 3;
    if (!w.is_full_attention) {
      auto gdn =
          Check(DecodeMixer(c, w, l, false, false, false, false, terms),
                {"input_norm", "ssm_inputs", "ssm_terms", "recurrence", "gemv",
                 "writer_terms", "writer_direction", "writer_add"});
      auto prompt =
          Check(PromptMixer(c, w, l, 0, rules),
                {"norm", "quantize", "bf16_gemm", "bf16_gemm", "bf16_gemm",
                 "bf16_gemm", "capture_ssm", "row_split", "bf16_context",
                 "quantize", "bf16_gemm", "writer_direction"});
      for (const auto& op : {gdn[3], prompt[7]})
        if (op.writes.front() != core::plan::Buffer{"state", l - l / 4})
          throw std::runtime_error("incorrect GDN state");
    } else {
      for (unsigned context : {127u, 128u, 257u}) {
        bool split = context >= hip::detail::SplitKDecodeThreshold(
                                    c.num_attention_heads,
                                    c.num_key_value_heads, c.head_dim);
        auto p =
            Check(DecodeMixer(c, w, l, true, false, split, false, terms),
                  {"input_norm", "qkv", "qkv_terms", "unpack", "qk_rope_store",
                   context >= 128 ? "split_attention" : "attention", "gemv",
                   "writer_terms", "writer_direction", "writer_add"});
        if (p[1].shape.cols != 14336 || p[1].shape.inner != 5120 ||
            p[1].reads.front() != core::plan::Buffer{"q_weight", l})
          throw std::runtime_error("incorrect QKV projection");
      }
      Check(DecodeMixer(c, w, l, false, false, false, false, terms),
            {"input_norm", "qkv", "qkv_terms", "unpack", "q_norm", "k_norm",
             "rope", "attention", "gemv", "writer_terms", "writer_direction",
             "writer_add"});
      Check(DecodeMixer(c, w, l, true, true, false, false, terms),
            {"input_norm", "qkv", "qkv_terms", "unpack", "qk_rope_store",
             "tail_write", "kvarn_attention", "gemv", "writer_terms",
             "writer_direction", "writer_add"});
      for (unsigned mode : {0u, 1u, 2u}) {
        rules.kvarn = mode != 0;
        auto p = Check(
            PromptMixer(c, w, l, mode == 1 ? KvarnShort : 0u, rules),
            {"norm", "bf16_gemm", "bf16_gemm", "bf16_gemm", "unpack",
             "qk_store",
             mode == 0   ? "wmma"
             : mode == 1 ? "kvarn_pass"
                         : "kvarn_prefill",
             "bf16_context", "quantize", "bf16_gemm", "writer_direction"});
        if (p[1].shape.cols != 12288 || p[1].shape.inner != 5120 ||
            p[1].shape.range != Wq)
          throw std::runtime_error("incorrect prompt Q binding");
      }
      rules.kvarn = false;
    }
    Check(DecodeFfn(c, w, l, false, false, false, terms),
          {"ffn_norm", "gate_swiglu", "gemv", "down_terms", "mlp_direction",
           "ffn_add", "residual_direction", "tap"});
    Check(PromptFfn(c, w, l, 0, rules),
          {"residual", "norm", "quantize", "bf16_gemm", "bf16_gemm",
           "bf16_swiglu", "quantize", "bf16_gemm", "writer_direction",
           "residual", "residual_direction"});
  }
  for (unsigned flushed : {128u, 256u}) {
    const auto plan = hip::PlanKvarnPass({flushed, 256}, 256, 1);
    if (!plan.error.empty() || plan.groups != (flushed == 128) ||
        plan.read_groups != 1)
      throw std::runtime_error("incorrect carried KVarN group");
  }
  w.attn_q.type = T::kQ4_K;
  w.attn_v.type = T::kF32;
  Check(PromptMixer(c, w, 3, InputTerms, rules),
        {"norm", "quantize", "q8_gemm", "bf16_gemm", "f32_gemm", "qkv_terms",
         "unpack", "qk_store", "wmma", "bf16_context", "quantize", "bf16_gemm",
         "writer_direction"});
  w.attn_q.type = T::kQ8_K;
  const auto prompt =
      Check(PromptMixer(c, w, 3, 0, rules),
            {"norm", "quantize", "q8_gemm", "bf16_gemm", "f32_gemm", "unpack",
             "qk_store", "wmma", "bf16_context", "quantize", "bf16_gemm",
             "writer_direction"});
  if (prompt[2].shape.range != Wq)
    throw std::runtime_error("Q8_K projection bound the wrong weight");
  w.ffn_gate.type = w.ffn_up.type = T::kQ8_K;
  Check(PromptFfn(c, w, 3, 0, rules),
        {"q8_norm", "pair_q8", "bf16_swiglu", "quantize", "bf16_gemm",
         "writer_direction", "residual", "residual_direction"});
  w.ffn_gate.type = T::kQ4_K;
  w.ffn_up.type = T::kQ5_K;
  w.ffn_down.type = T::kQ8_0;
  // FP16 prefill rows are fragment-major unless an add-term reads them.
  using core::plan::Format;
  const auto half_ffn =
      Check(PromptFfn(c, w, 3, Half, rules),
            {"half_norm", "half_pair", "half_residual", "residual_direction"});
  if (half_ffn[0].writes.front().format != Format::kF16Fragments ||
      half_ffn[1].reads.front().format != Format::kF16Fragments ||
      half_ffn[2].reads.front().format != Format::kF16Fragments)
    throw std::runtime_error("half prompt rows are not fragment-major");
  const auto adapted =
      Check(PromptFfn(c, w, 3, Half | GateTerms | DownTerms | Direction, rules),
            {"half_norm", "half_gemm", "half_gemm", "half_gate_terms",
             "half_swiglu", "half_gemm", "half_writer_terms",
             "writer_direction", "residual", "residual_direction"});
  if (adapted[0].writes.front().format != Format::kF16 ||
      adapted[6].reads.front().format != Format::kF16)
    throw std::runtime_error("adapted half prompt rows are not row-major");
  Check(PromptFfn(c, w, 3, Half | DownTerms, rules),
        {"half_norm", "half_gemm", "half_up_swiglu", "half_residual",
         "half_writer_terms", "residual_direction"});
  const auto gates = Check(
      DecodeFfn(c, w, 3, false, true, true, terms),
      {"ffn_norm", "gemv", "gemv", "gate_terms", "swiglu", "gemv", "down_terms",
       "mlp_direction", "ffn_add", "residual_direction", "tap"});
  if (gates[1].shape.range != Wg || gates[2].shape.range != Wu ||
      gates[5].shape.range != Wd)
    throw std::runtime_error("misbound FFN projection");
  w.ffn_gate.type = w.ffn_up.type = T::kQ8_0;
  Check(PromptFfn(c, w, 3, Dual, rules),
        {"q8_norm", "pair_q8_swiglu", "q8_gemm", "writer_direction", "residual",
         "residual_direction"});
}
void CheckSizeFromMetadata() {
  using gufo::core::GgufReader;
  using Value = core::GgufValueType;
  const auto metadata = GgufReader::FromMetadata(
      {{"general.architecture", {Value::kString, std::string_view("qwen35")}},
       {"general.name",
        {Value::kString, std::string_view("Synthetic dense decoder")}},
       {"qwen35.block_count", {Value::kUint32, std::uint64_t{44}}},
       {"qwen35.embedding_length", {Value::kUint32, std::uint64_t{3072}}},
       {"qwen35.feed_forward_length", {Value::kUint32, std::uint64_t{10240}}},
       {"qwen35.attention.key_length", {Value::kUint32, std::uint64_t{256}}},
       {"qwen35.rope.dimension_count", {Value::kUint32, std::uint64_t{64}}}});
  std::string error;
  const auto dimensions = ExtractModelConfig(*metadata, &error);
  if (!dimensions || dimensions->num_layers != 44 ||
      dimensions->hidden_size != 3072 || dimensions->intermediate_size != 10240)
    throw std::runtime_error("synthetic dense decoder configuration: " + error);
  const auto& config = *dimensions;
  const auto trunk = families::decoder::TrunkPlan(config.Decoder());
  if (trunk.boundaries.size() != 44 || trunk.graph.launches.size() != 88 ||
      config.FullAttentionLayerCount() != 11)
    throw std::runtime_error("synthetic dense decoder topology");

  models::QwenLayerWeights weights;
  for (auto member : text_matrices)
    (weights.*member).type = T::kBF16;
  const auto mix =
      core::plan::BuildPlan(PromptMixer(config, weights, 3, 0, {}), table);
  const auto feed =
      core::plan::BuildPlan(PromptFfn(config, weights, 3, 0, {}), table);
  const auto has_projection = [](const auto& ops, unsigned cols,
                                 unsigned inner) {
    return std::ranges::any_of(ops, [&](const auto& op) {
      return op.shape.cols == cols && op.shape.inner == inner;
    });
  };
  if (!has_projection(mix, 2 * config.AttentionSize(), 3072) ||
      !has_projection(feed, 10240, 3072) || !has_projection(feed, 3072, 10240))
    throw std::runtime_error("synthetic dense decoder projection shape");

  const auto elements =
      std::size_t{config.hidden_size} * config.ssm_time_step_rank;
  const auto bytes = quant::EncodedSizeBytes(T::kQ8_0, elements);
  std::vector<std::byte> controls(2 * bytes + 1);
  weights.ssm_alpha = {controls.data(), T::kQ8_0, elements, controls.size()};
  weights.ssm_beta = {controls.data() + bytes, T::kQ8_0, elements, bytes};
  const auto policy = hip::QwenExecutionPolicy::Production();
  if (!batch::LayerShape(weights, config, policy)(batch::ControlRows)
           .packed_control)
    throw std::runtime_error(
        "synthetic decoder lost packed recurrent controls");
  weights.ssm_beta.data = controls.data() + bytes + 1;
  if (batch::LayerShape(weights, config, policy)(batch::ControlRows)
          .packed_control)
    throw std::runtime_error("synthetic decoder packed nonadjacent controls");
}

void CheckWorkspace() {
  using families::decoder::Workspace;
  alignas(256) std::array<std::byte, 1024> slab{};
  float *hidden{}, *gate{}, *up{}, *attn{}, *side{};
  const auto stages = [&](auto& w) {
    w(hidden, 3);
    w.Overlay(
        [&](auto& stage) {
          stage(gate, 5);
          stage(up, 2);
        },
        [&](auto& stage) { stage(attn, 17); });
    w(side, 1);
  };
  Workspace::AllocateRows(2, stages, [&](std::size_t bytes) {
    if (bytes != 776)
      throw std::runtime_error("padded decoder slab");
    return slab.data();
  });
  const auto offset = [&](float* p) {
    return reinterpret_cast<std::byte*>(p) - slab.data();
  };
  if (offset(hidden) || offset(gate) != 256 || offset(up) != 512 ||
      gate != attn || offset(side) != 768)
    throw std::runtime_error("decoder workspace alias");
  std::vector<std::size_t> allocations;
  Workspace placed(2, [&](std::size_t bytes) -> void* {
    allocations.push_back(bytes);
    return slab.data() + (allocations.size() - 1) * 256;
  });
  stages(placed);
  if (!placed.ok() || allocations != std::vector<std::size_t>{24, 136, 8} ||
      gate != attn || offset(up) != 296 || offset(side) != 512)
    throw std::runtime_error("placed decoder stages");
  auto packed = Workspace::Packed(3, slab.data());
  void *raw{}, *next{};
  packed.Rows(10, raw, next);
  if (raw != slab.data() || next != slab.data() + 32 || packed.bytes() != 62)
    throw std::runtime_error("packed byte rows");
  Workspace failed(2, [](std::size_t) -> void* { return nullptr; });
  stages(failed);
  if (failed.ok() || hidden || gate || up || attn || side)
    throw std::runtime_error("failed decoder placement");
}
}  // namespace
int main() {
  CheckWorkspace();
  CheckSizeFromMetadata();
  constexpr auto replay_names = std::to_array<std::string_view>(
      {"StageRows", "StagedRecurrence", "Recurrence"});
  const auto layers = families::decoder::IntervalLayers(
      3, 2, families::decoder::FeedForward::Dense);
  for (bool staged : {false, true}) {
    const auto program = BuildPlan(ReplayList(layers, staged),
                                   test::KernelTableFor(replay_names));
    std::vector<std::size_t> seq;
    const std::vector<std::size_t> expected =
        staged ? std::vector<std::size_t>{0, 1, 0, 1}
               : std::vector<std::size_t>{2, 2};
    if (!ExecutePlan(program, &seq) || seq != expected ||
        program.front().layer != 0 || program.back().layer != 2)
      throw std::runtime_error("incorrect SSM replay order");
  }
  CheckProjectionBands();
  CheckResidentPrograms();
  CheckExl3Rows();
  CheckSingle();
  CheckQwenBatchPlans();
}
