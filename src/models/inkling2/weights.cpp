#include "src/models/inkling2/weights.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <vector>

#include "src/core/weights/gguf_matrix_binder.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/kernels/rocm/moe/formats.hpp"

namespace gufo::models::inkling2 {
namespace {

using Binder = core::weights::GgufMatrixBinder;
using Role = core::weights::UploadRole;

struct Axes {
  std::array<std::uint64_t, 3> extents;
  unsigned rank;
  constexpr Axes(std::uint64_t n) : extents{n, 1, 1}, rank(1) {}
  constexpr Axes(std::uint64_t cols, std::uint64_t rows)
      : extents{cols, rows, 1}, rank(2) {}
  constexpr Axes(std::uint64_t cols, std::uint64_t rows, std::uint64_t stack)
      : extents{cols, rows, stack}, rank(3) {}
  auto span() const { return std::span(extents).first(rank); }
};

template<class Owner>
struct Label {
  std::string_view name;
  TensorRef Owner::* member;
  Axes axes;
  Role role = Role::kWidenBf16;
  bool active = true;
  bool requantize = false;
};
using Global = Label<Inkling2Weights>;
using Layer = Label<LayerWeights>;
using Loop = Label<LoopController>;

auto Globals(const Inkling2Config& c) {
  return std::array{
      Global{"token_embd.weight",
             &Inkling2Weights::token_embd,
             {c.n_embd, c.n_vocab},
             Role::kDirectDense},
      Global{"token_embd_norm.weight", &Inkling2Weights::token_embd_norm,
             c.n_embd},
      Global{"output.weight",
             &Inkling2Weights::output,
             {c.n_embd, c.n_vocab},
             Role::kDirectDense,
             true,
             true},
      Global{"output_norm.weight", &Inkling2Weights::output_norm, c.n_embd},
      Global{"output_res_query.weight", &Inkling2Weights::output_res_query,
             c.n_embd},
  };
}

auto LayerLabels(const Inkling2Config& c, bool global, bool first) {
  constexpr auto widen = Role::kWidenBf16, dense = Role::kDirectDense;
  constexpr auto experts = Role::kBlockScaleExperts;
  const auto hidden = c.n_embd, q = c.n_head * c.head_dim,
             kv = c.n_head_kv * c.head_dim, tap = c.conv_kernel;
  return std::array{
      Layer{"attn_norm.weight", &LayerWeights::attn_norm, hidden, widen,
            !global},
      Layer{"attn_q_inp_norm.weight", &LayerWeights::attn_q_inp_norm, hidden,
            widen, global},
      Layer{"attn_k_inp_norm.weight", &LayerWeights::attn_k_inp_norm, hidden,
            widen, global},
      Layer{"attn_v_inp_norm.weight", &LayerWeights::attn_v_inp_norm, hidden,
            widen, global},
      Layer{"attn_q.weight",
            &LayerWeights::attn_q,
            {hidden, q},
            dense,
            true,
            true},
      Layer{"attn_k.weight",
            &LayerWeights::attn_k,
            {hidden, kv},
            dense,
            true,
            true},
      Layer{"attn_v.weight",
            &LayerWeights::attn_v,
            {hidden, kv},
            dense,
            true,
            true},
      Layer{"attn_gate.weight",
            &LayerWeights::attn_gate,
            {hidden, q},
            dense,
            true,
            true},
      Layer{"attn_output.weight",
            &LayerWeights::attn_output,
            {q, hidden},
            dense,
            true,
            true},
      Layer{"attn_rel.weight",
            &LayerWeights::attn_rel,
            {hidden, c.rel_dim * c.n_head},
            dense,
            true,
            true},
      Layer{"attn_sink_proj.weight",
            &LayerWeights::attn_sink_proj,
            {hidden, c.n_head},
            dense},
      Layer{"attn_q_clip.weight",
            &LayerWeights::attn_q_clip,
            {c.head_dim, c.n_head}},
      Layer{"attn_rel_clip.weight",
            &LayerWeights::attn_rel_clip,
            {c.rel_dim, c.n_head}},
      Layer{"attn_rel_bias.weight",
            &LayerWeights::attn_rel_bias,
            {c.rel_dim, c.rel_extent}},
      Layer{"attn_k_conv.weight", &LayerWeights::attn_k_conv, {tap, kv}},
      Layer{"attn_v_conv.weight", &LayerWeights::attn_v_conv, {tap, kv}},
      Layer{"attn_k_conv_proj.weight",
            &LayerWeights::attn_k_conv_proj,
            {hidden, tap * c.n_head_kv},
            dense,
            global},
      Layer{"attn_v_conv_proj.weight",
            &LayerWeights::attn_v_conv_proj,
            {hidden, tap * c.n_head_kv},
            dense,
            global},
      Layer{"attn_post_conv.weight",
            &LayerWeights::attn_post_conv,
            {tap, hidden}},
      Layer{
          "ffn_post_conv.weight", &LayerWeights::ffn_post_conv, {tap, hidden}},
      Layer{"attn_res_query.weight", &LayerWeights::attn_res_query,
            global ? Axes{hidden, 3} : Axes{hidden}, widen, !first},
      Layer{"ffn_res_query.weight", &LayerWeights::ffn_res_query, hidden},
      Layer{"ffn_norm.weight", &LayerWeights::ffn_norm, hidden},
      Layer{"ffn_gate_inp.weight",
            &LayerWeights::ffn_gate_inp,
            {hidden, c.n_expert}},
      Layer{"exp_probs_b.bias", &LayerWeights::exp_probs_b, c.n_expert},
      Layer{"ffn_gate_up_exps.weight",
            &LayerWeights::ffn_gate_up_exps,
            {hidden, 2 * c.n_ff_expert, c.n_expert},
            experts},
      Layer{"ffn_down_exps.weight",
            &LayerWeights::ffn_down_exps,
            {c.n_ff_expert, hidden, c.n_expert},
            experts},
  };
}

auto ExpertCompanions(const Inkling2Config& c) {
  return std::array{
      Layer{"ffn_gate_up_exps.scale", &LayerWeights::ffn_gate_up_scale,
            c.n_expert},
      Layer{"ffn_down_exps.scale", &LayerWeights::ffn_down_scale, c.n_expert},
      Layer{"ffn_gate_up_exps.mx_scale",
            &LayerWeights::ffn_gate_up_mx,
            {c.n_embd / kMxfp8Block, 2 * c.n_ff_expert, c.n_expert},
            Role::kMxExponent},
      Layer{"ffn_down_exps.mx_scale",
            &LayerWeights::ffn_down_mx,
            {c.n_ff_expert / kMxfp8Block, c.n_embd, c.n_expert},
            Role::kMxExponent},
  };
}

constexpr std::string_view kStreamNames[kStreams] = {"q", "k", "v", "ffn"};
auto ControllerLabels(const Inkling2Config& c) {
  return std::array{
      Loop{"down", &LoopController::down, {2 * c.n_embd, c.gate_rank}},
      Loop{"gain", &LoopController::gain, {c.gate_rank, c.n_embd}},
      Loop{"forget", &LoopController::forget, {c.gate_rank, c.n_embd}},
  };
}

std::string TypeLabel(GgmlType type) {
  const auto name = TypeName(type);
  return name == "UNKNOWN"
             ? "type " + std::to_string(static_cast<unsigned>(type))
             : std::string(name);
}

bool BindTensor(Binder& binder, TensorRef& output, std::string_view name,
                Axes axes, Role role, bool required = true) {
  const auto data = binder.ReadField({name, axes.span(), role, required});
  if (data.data)
    output = {data.data, data.bytes, data.type, axes.extents, axes.rank};
  return binder.ok();
}

template<class Owner>
bool BindLabel(Binder& binder, Owner& owner, const Label<Owner>& label,
               const std::string& prefix, bool required = true) {
  return !label.active || BindTensor(binder, owner.*label.member,
                                     prefix + std::string(label.name),
                                     label.axes, label.role, required);
}

std::string Blk(std::uint32_t il, std::string_view suffix) {
  return "blk." + std::to_string(il) + "." + std::string(suffix);
}

/// Row `row` of a 2-D F32 tensor as its own 1-D tensor.
TensorRef Row(const TensorRef& whole, std::uint64_t row) {
  const auto bytes = whole.ne[0] * sizeof(float);
  TensorRef out = whole;
  out.data = static_cast<const char*>(whole.data) + row * bytes;
  out.size_bytes = static_cast<std::size_t>(bytes);
  out.ne = {whole.ne[0], 1, 1};
  out.n_dims = 1;
  return out;
}

bool BindLayer(Binder& b, const Inkling2Config& c, std::uint32_t il,
               LayerWeights& layer) {
  layer.is_global = c.global_layer[il];
  layer.is_core = c.IsCore(il);
  const auto prefix = Blk(il, "");
  for (const auto& label : LayerLabels(c, layer.is_global, il == 0))
    if (!BindLabel(b, layer, label, prefix))
      return false;
  const TensorRef* experts[] = {&layer.ffn_gate_up_exps, &layer.ffn_down_exps};
  using core::weights::DescribeExpertStorage;
  const auto gate = DescribeExpertStorage(experts[0]->type);
  const auto down = DescribeExpertStorage(experts[1]->type);
  const auto fail_experts = [&](std::string_view error) {
    return b.Fail(Blk(il, "ffn experts") + ": " + std::string(error));
  };
  if (gate.exponents_required != down.exponents_required)
    return fail_experts(core::weights::kExpertExponentPairError);
  if (gate.exponents_required &&
      !::gufo::hip::moe::BindExpertPair(
           experts[0]->type, experts[1]->type,
           {static_cast<int>(c.n_embd), static_cast<int>(c.n_ff_expert)})
           .exact)
    return fail_experts(core::weights::kExpertExponentShapeError);
  const auto companions = ExpertCompanions(c);
  const core::weights::ExpertStorage formats[]{gate, down};
  for (std::size_t i = 0; i < std::size(formats); ++i) {
    if (!BindLabel(b, layer, companions[i], prefix, formats[i].scale_required))
      return false;
    if (formats[i].exponents_required &&
        !BindLabel(b, layer, companions[i + std::size(formats)], prefix))
      return false;
  }
  return true;
}

/// Loop controllers and message queries of every core layer.
bool BindLoop(Binder& b, const Inkling2Config& c,
              std::span<LayerWeights> layers) {
  const auto controls = ControllerLabels(c);
  for (auto il = c.core_start; il < c.core_end; ++il) {
    auto& layer = layers[il];
    const auto prefix = Blk(il, "loop_");
    for (std::size_t stream = 0; stream < kStreams; ++stream)
      for (const auto& label : controls) {
        const auto name = prefix + std::string(kStreamNames[stream]) +
                          "_ctrl_" + std::string(label.name) + ".weight";
        if (!BindTensor(b, layer.loop[stream].*label.member, name, label.axes,
                        label.role))
          return false;
      }
    TensorRef messages;
    if (!BindTensor(b, messages, Blk(il, "loop_msg_query.weight"),
                    {c.n_embd, kStreams}, Role::kWidenBf16))
      return false;
    for (std::size_t stream = 0; stream < kStreams; ++stream)
      layer.msg_query[stream] = Row(messages, stream);
  }
  return true;
}

}  // namespace

std::optional<Inkling2Weights> Inkling2Weights::Bind(
    const core::GgufReader& reader, std::string* why) {
  Inkling2Weights w;
  Binder b(reader, why);
  if (!ParseConfig(reader, &w.config, why))
    return std::nullopt;
  const auto& c = w.config;
  for (const auto& field : Globals(c)) {
    if (!BindLabel(b, w, field, {}))
      return std::nullopt;
  }
  w.layers.resize(c.n_phys);
  for (std::uint32_t il = 0; il < c.n_phys; ++il) {
    if (!BindLayer(b, c, il, w.layers[il]))
      return std::nullopt;
  }
  if (!BindLoop(b, c, w.layers) || !b.CheckAllFields())
    return std::nullopt;
  w.widened = std::move(b.converted);
  return w;
}

void ForEachTensor(
    const Inkling2Weights& w,
    const std::function<void(const std::string&, const TensorRef&)>& fn) {
  const auto& c = w.config;
  for (const auto& label : Globals(c))
    fn(std::string(label.name), w.*label.member);
  const auto companions = ExpertCompanions(c);
  const auto controls = ControllerLabels(c);
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    const auto& layer = w.layers[il];
    const auto visit = [&](const auto& labels) {
      for (const auto& label : labels)
        if (layer.*label.member)
          fn(Blk(il, label.name), layer.*label.member);
    };
    visit(LayerLabels(c, layer.is_global, il == 0));
    visit(companions);
    if (!layer.is_core)
      continue;
    for (std::size_t i = 0; i < kStreams; ++i) {
      const auto stream = std::string(kStreamNames[i]);
      fn(Blk(il, "msg_query." + stream), layer.msg_query[i]);
      const auto prefix = Blk(il, "loop.") + stream + ".";
      for (const auto& label : controls)
        fn(prefix + std::string(label.name), layer.loop[i].*label.member);
    }
  }
}

void ForEachDenseMatrix(
    Inkling2Weights& w,
    const std::function<void(const std::string&, TensorRef&)>& fn) {
  const auto& c = w.config;
  for (std::uint32_t il = 0; il < w.layers.size(); ++il)
    for (const auto& label : LayerLabels(c, w.layers[il].is_global, il == 0))
      if (label.requantize)
        fn(Blk(il, label.name), w.layers[il].*label.member);
  for (const auto& label : Globals(c))
    if (label.requantize)
      fn(std::string(label.name), w.*label.member);
}

std::size_t RetypeDenseToQ8_0(Inkling2Weights& w) {
  std::size_t retyped = 0;
  ForEachDenseMatrix(w, [&](const std::string&, TensorRef& t) {
    const auto resident = core::weights::RequantizedBfloatRows(t.type);
    const auto stride = core::weights::UploadedRowBytes(resident, t.ne[0]);
    if (!t || resident == t.type || !stride)
      return;
    t.type = resident;
    t.size_bytes = stride * t.ne[1] * t.ne[2];
    t.q8_from_bf16 = true;
    ++retyped;
  });
  return retyped;
}

std::string Summarize(const Inkling2Weights& w) {
  struct Total {
    std::size_t count = 0;
    std::uint64_t bytes = 0;
  };
  std::map<std::string, Total> by_type;
  std::size_t tensors = 0;
  ForEachTensor(w, [&](const std::string&, const TensorRef& t) {
    auto& total = by_type[TypeLabel(t.type)];
    ++total.count;
    total.bytes += t.size_bytes;
    ++tensors;
  });
  std::ostringstream out;
  out << "layout inkling2_loop (" << w.config.n_phys << " blocks), " << tensors
      << " tensors\n";
  for (const auto& [type, total] : by_type) {
    out << "  " << type << ": " << total.count << " tensors, "
        << total.bytes / (1024.0 * 1024.0) << " MiB\n";
  }
  // Expert types per layer, as runs: "L0-19 NVFP4/NVFP4, L20-23 Q8_0/Q8_0".
  out << "  experts (gate_up/down):";
  for (std::size_t il = 0; il < w.layers.size();) {
    const auto& layer = w.layers[il];
    const auto label = TypeLabel(layer.ffn_gate_up_exps.type) + "/" +
                       TypeLabel(layer.ffn_down_exps.type);
    auto end = il;
    while (end + 1 < w.layers.size() &&
           TypeLabel(w.layers[end + 1].ffn_gate_up_exps.type) + "/" +
                   TypeLabel(w.layers[end + 1].ffn_down_exps.type) ==
               label) {
      ++end;
    }
    out << (il ? "," : "") << " L" << il << "-" << end << " " << label;
    il = end + 1;
  }
  out << "\n";
  return out.str();
}

}  // namespace gufo::models::inkling2
