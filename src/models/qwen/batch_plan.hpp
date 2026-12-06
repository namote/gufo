#pragma once

#include "src/core/adapt/add_term_plan.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::models::qwen::batch {
using core::plan::BoundLaunch;
using core::plan::Buffer;
using core::plan::KernelTable;
using core::plan::LaunchList;
using core::plan::Shape;

enum Row : unsigned {
  Hidden,
  Norm,
  Qkv,
  Q,
  K,
  V,
  Gate,
  Alpha,
  Beta,
  Context,
  Writer,
  FfnGate,
  Up,
  Activation,
  FfnOut,
  Packed,
  Logits,
  Tokens,
  RowCount
};
inline Buffer RowSlot(Row r) {
  return {"rows", r};
}
inline constexpr auto& matrices = text_matrices;
using Matrix = TextMatrix;
using enum TextMatrix;

inline std::string_view Projection(const QwenTensorRef& w) {
  if (w.exl3)
    return "Exl3Projection";
  if (w.type == core::GgmlType::kBF16)
    return "ExactBf16GEMMFp32SmallBatch";
  const auto format = DescribeQwenGemmFormat(w.type);
  return format.quantized && format.hip_decode_direct ? "BatchedQuantGEMMFp32"
                                                      : "GEMV";
}
inline core::plan::Launch MatrixOp(LaunchList& list, const QwenTensorRef& w,
                                   Matrix id, Row x, Row y, unsigned cols,
                                   unsigned inner) {
  Buffer weight{"matrix", id};
  list.inputs.push_back(weight);
  return {Projection(w),
          Shape::PassRows(cols, inner),
          {RowSlot(x), weight},
          {RowSlot(y)}};
}

enum Class : unsigned {
  Verify = 1,
  SplitGate = 2,
  SplitDown = 4,
  PackedRows = 8,
  FusedRows = 16,
  ControlRows = 32
};
struct Layout {
  bool verify, fused_qk, packed_control, packed_gate, fused_gate, split_exl3;
  auto operator<=>(const Layout&) const = default;
};
inline bool Adjacent(const QwenTensorRef& a, const QwenTensorRef& b,
                     std::size_t n) {
  if (!a.data || a.exl3 || b.exl3 || a.type != b.type || a.num_elements != n ||
      b.num_elements != n)
    return false;
  const auto bytes = a.EncodedSizeBytes();
  return bytes && bytes <= a.available_bytes / 2 &&
         static_cast<const std::byte*>(a.data) + bytes == b.data;
}
struct LayerShape {
  bool qk{}, control{}, packed{}, fused{}, exl{};
  LayerShape(const QwenLayerWeights& l, const ModelConfig& c,
             const hip::QwenExecutionPolicy& policy) {
    using T = core::GgmlType;
    qk = hip::ResolveQwenLayerRoute(policy, hip::QwenExecutionMode::kDecode,
                                    true)
             .fuse_qk_norm_rope_kv &&
         hip::detail::IsFusedQkNormSupported(c.head_dim);
    control = c.ssm_time_step_rank == 48 && c.hidden_size == 5120 &&
              l.ssm_alpha.type == T::kQ8_0 &&
              Adjacent(l.ssm_alpha, l.ssm_beta,
                       std::size_t{c.ssm_time_step_rank} * c.hidden_size);
    const auto t = l.ffn_gate.type;
    fused = t == T::kQ4_K || t == T::kQ5_K || t == T::kIQ4_XS;
    packed = hip::ggml::PackedSwiGluShape(c.intermediate_size, c.hidden_size) &&
             (fused || t == T::kQ6_K || t == T::kQ8_0) &&
             Adjacent(l.ffn_gate, l.ffn_up,
                      std::size_t{c.intermediate_size} * c.hidden_size);
    exl = l.ffn_gate.exl3 != nullptr;
  }
  Layout operator()(unsigned key) const {
    const bool available = packed && !(key & SplitGate);
    const bool fuse = available && fused && (key & FusedRows);
    return {bool(key & Verify),
            bool(key & Verify) && qk,
            control && bool(key & ControlRows),
            available && !fuse && bool(key & PackedRows),
            fuse,
            exl && bool(key & (SplitGate | SplitDown))};
  }
};
using Terms = TextTerms;

inline auto LayerPlan(const QwenLayerWeights& l, const ModelConfig& c,
                      bool kvarn, Terms t, Layout shape,
                      const KernelTable& kernels) {
  LaunchList list{{RowSlot(Hidden)}, {RowSlot(Hidden)}, {}};
  using namespace families::decoder;
  const auto op = [](std::string_view name, std::initializer_list<Row> in,
                     std::initializer_list<Row> out, unsigned width = 0) {
    core::plan::Launch launch{name, Shape::PassRows(0, width), {}, {}};
    for (auto row : in)
      launch.reads.push_back(RowSlot(row));
    for (auto row : out)
      launch.writes.push_back(RowSlot(row));
    return launch;
  };
  const auto add = [&](auto name, std::initializer_list<Row> in,
                       std::initializer_list<Row> out, bool term = false,
                       unsigned width = 0) {
    auto launch = op(name, in, out, width);
    if (term)
      adapt::AppendAddTerm(list, adapt::AddTerm::kLora, std::move(launch));
    else
      list.launches.push_back(std::move(launch));
  };
  const auto matrix = [&](Matrix m, Row x, Row y, unsigned cols,
                          unsigned inner) {
    return MatrixOp(list, l.*matrices[m], m, x, y, cols, inner);
  };
  const auto proj = [&](Matrix m, Row x, Row y, unsigned cols, unsigned inner) {
    AppendProjection(list, matrix(m, x, y, cols, inner));
  };
  const auto h = c.hidden_size, a = c.AttentionSize(),
             kv = c.num_key_value_heads * c.head_dim, ff = c.intermediate_size,
             z = c.ssm_inner_size, rank = c.ssm_time_step_rank;
  add(l.rotation.attn_in ? "AttnNormRotated" : "AttnNorm", {Hidden}, {Norm});
  if (l.is_full_attention) {
    if (l.attn_q.exl3)
      add("Exl3Qkv", {Norm}, {Qkv, K, V});
    else {
      proj(Wq, Norm, Qkv, 2 * a, h);
      proj(Wk, Norm, K, kv, h);
      proj(Wv, Norm, V, kv, h);
    }
    if (t.inputs)
      add("QkvTerms", {Norm, Qkv, K, V}, {Qkv, K, V}, true);
    add("BatchedUnpackQG", {Qkv}, {Q, Gate});
    if (shape.fused_qk)
      add("BatchedFusedQKNormRoPEKvWrite", {Q, K, V}, {Q, K});
    else {
      families::decoder::AppendNormRope(
          add, Q, K, l.attn_q_norm.empty() ? "" : "QNorm",
          l.attn_k_norm.empty() ? "" : "KNorm", "RoPE");
    }
    if (kvarn && !shape.verify)
      add("KvarnWriteRows", {K, V}, {});
    AppendAttention(
        {"Attention",
         shape.verify ? "KvarnPassAttention" : "KvarnDecodeAttention",
         "CausalDecodeAttention"},
        {kvarn, shape.fused_qk}, [&](auto name, bool, unsigned) {
          add(name, {Q, K, V, Gate}, {Context});
        });
    if (l.rotation.attn_out_in)
      add("RotateAttention", {Context}, {Context}, false, a);
    proj(Wo, Context, Writer, h, a);
  } else {
    if (l.attn_qkv.exl3)
      add("Exl3QkvGate", {Norm}, {Qkv, Gate});
    else {
      proj(Wqkv, Norm, Qkv, c.SsmQkvSize(), h);
      proj(Wgate, Norm, Gate, z, h);
    }
    if (shape.packed_control) {
      proj(Wa, Norm, Packed, 2 * rank, h);
      add("PackedControls", {Packed}, {Alpha, Beta});
    } else {
      proj(Wa, Norm, Alpha, rank, h);
      proj(Wb, Norm, Beta, rank, h);
    }
    if (t.inputs)
      add("SsmTerms", {Norm, Qkv, Gate, Alpha, Beta}, {Qkv, Gate, Alpha, Beta},
          true);
    add("SSMConvRecurrenceBatch", {Qkv, Gate, Alpha, Beta}, {Context});
    if (l.rotation.ssm_out_in)
      add("RotateSsm", {Context}, {Context}, false, z);
    proj(Ws, Context, Writer, h, z);
  }
  if (t.writer)
    add("WriterTerms", {Context, Writer}, {Writer}, true,
        l.is_full_attention ? a : z);
  const auto direction = [&](auto name, Row r) {
    return op(t.directions ? name : "", {r}, {r});
  };
  AppendResidual(list, op("ResidualAdd", {Hidden, Writer}, {Hidden}),
                 direction("AttentionDirection", Writer));
  add(l.rotation.ffn_in ? "FfnNormRotated" : "FfnNorm", {Hidden}, {Norm});
  Mlp mlp{};
  if (l.ffn_gate.exl3 && !shape.split_exl3)
    mlp.gate = op("Exl3SwiGLUMlp", {Norm}, {FfnOut});
  else {
    if (shape.fused_gate)
      mlp.gate = op("PackedQuantSwiGLU", {Norm}, {Activation});
    else if (shape.packed_gate) {
      mlp.gate = matrix(Wg, Norm, Packed, 2 * ff, h);
      mlp.activation = op("PackedSwiGLU", {Packed}, {Activation});
    } else {
      if (l.ffn_gate.exl3)
        mlp.gate = op("Exl3GateUp", {Norm}, {FfnGate, Up});
      else {
        mlp.gate = matrix(Wg, Norm, FfnGate, ff, h);
        mlp.up = matrix(Wu, Norm, Up, ff, h);
      }
      mlp.gate_term =
          op(t.gate ? "GateTerms" : "", {Norm, FfnGate, Up}, {FfnGate, Up});
      mlp.activation = op("BatchedSwiGLU", {FfnGate, Up}, {Activation});
    }
    if (!l.ffn_gate.exl3 && l.rotation.ffn_down_in)
      mlp.down_input = op("RotateDown", {Activation}, {Activation}, ff);
    mlp.down = matrix(Wd, Activation, FfnOut, h, ff);
    mlp.down_term =
        op(t.down ? "DownTerms" : "", {Activation, FfnOut}, {FfnOut});
  }
  AppendDenseMlp(list, std::move(mlp));
  AppendResidual(list, op("ResidualAdd", {Hidden, FfnOut}, {Hidden}),
                 direction("FfnDirection", FfnOut),
                 direction("ResidualDirection", Hidden));
  add(shape.verify ? "CaptureVerify" : "CaptureDecode", {Hidden}, {});
  return BuildPlan(std::move(list), kernels);
}
inline auto PassPlan(const QwenModelWeights& w, bool verify, bool kvarn,
                     bool head_terms, const KernelTable& kernels) {
  const auto h = RowSlot(Hidden), n = RowSlot(Norm), y = RowSlot(Logits),
             tokens = RowSlot(Tokens);
  LaunchList list{{tokens}, {tokens}, {}};

  if (kvarn) {
    const Buffer cache{"kv_cache"};
    list.inputs.push_back(cache);
    list.Add("KvarnFlush", {cache}, {cache});
  }
  list.Add("BatchedEmbeddingLookup", {tokens}, {h});
  list.Add("VisionInject", {h}, {h});
  list.Add("Positions", {}, {});
  for (unsigned l = 0; l < w.layers.size(); ++l)
    list.Add("Layer", {h}, {h}, l);
  if (verify)
    list.Add("SaveVerifyHidden", {h}, {});
  list.Add(w.head_in_rotation ? "HeadNormRotated" : "HeadNorm", {h}, {n});
  families::decoder::AppendProjection(
      list,
      MatrixOp(list, w.output, Head, Norm, Logits, w.config.vocab_size,
               w.config.hidden_size),
      {head_terms ? "HeadTerms" : "", Shape::PassRows(), {h, n, y}, {y}});
  list.Add("BatchedGPUArgmax", {y}, {tokens});
  return BuildPlan(std::move(list), kernels);
}
}  // namespace gufo::models::qwen::batch
