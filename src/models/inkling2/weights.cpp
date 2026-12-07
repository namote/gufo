#include "src/models/inkling2/weights.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <unordered_set>
#include <vector>

#include "src/core/weights/gguf_matrix_binder.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::models::inkling2 {
namespace {

using Dims = std::vector<std::uint64_t>;

using core::weights::UploadAccepts;
using core::weights::UploadEncoding;
using core::weights::UploadEncodingFor;
using Role = core::weights::UploadRole;

/// Which physical layers carry a tensor.
enum class Where { kAll, kSwa, kGlobal, kNotFirst };

struct Field {
  std::string_view suffix;  // after `blk.N.`
  TensorRef LayerWeights::* member;
  Role role;
  Where where;
  Dims (*shape)(const Inkling2Config&, bool is_global);
  bool requantize = false;
};

#define SHAPE(...) \
  [](const Inkling2Config& c, bool) -> Dims { return Dims{__VA_ARGS__}; }

// ggml order: ne[0] is the contiguous input dimension.
const Field kFields[] = {
    {"attn_norm.weight", &LayerWeights::attn_norm, Role::kWidenBf16,
     Where::kSwa, SHAPE(c.n_embd)},
    {"attn_q_inp_norm.weight", &LayerWeights::attn_q_inp_norm, Role::kWidenBf16,
     Where::kGlobal, SHAPE(c.n_embd)},
    {"attn_k_inp_norm.weight", &LayerWeights::attn_k_inp_norm, Role::kWidenBf16,
     Where::kGlobal, SHAPE(c.n_embd)},
    {"attn_v_inp_norm.weight", &LayerWeights::attn_v_inp_norm, Role::kWidenBf16,
     Where::kGlobal, SHAPE(c.n_embd)},
    {"attn_q.weight", &LayerWeights::attn_q, Role::kDirectDense, Where::kAll,
     SHAPE(c.n_embd, c.n_head* c.head_dim), true},
    {"attn_k.weight", &LayerWeights::attn_k, Role::kDirectDense, Where::kAll,
     SHAPE(c.n_embd, c.n_head_kv* c.head_dim), true},
    {"attn_v.weight", &LayerWeights::attn_v, Role::kDirectDense, Where::kAll,
     SHAPE(c.n_embd, c.n_head_kv* c.head_dim), true},
    {"attn_gate.weight", &LayerWeights::attn_gate, Role::kDirectDense,
     Where::kAll, SHAPE(c.n_embd, c.n_head* c.head_dim), true},
    {"attn_output.weight", &LayerWeights::attn_output, Role::kDirectDense,
     Where::kAll, SHAPE(c.n_head* c.head_dim, c.n_embd), true},
    {"attn_rel.weight", &LayerWeights::attn_rel, Role::kDirectDense,
     Where::kAll, SHAPE(c.n_embd, c.rel_dim* c.n_head), true},
    {"attn_sink_proj.weight", &LayerWeights::attn_sink_proj, Role::kDirectDense,
     Where::kAll, SHAPE(c.n_embd, c.n_head)},
    {"attn_q_clip.weight", &LayerWeights::attn_q_clip, Role::kWidenBf16,
     Where::kAll, SHAPE(c.head_dim, c.n_head)},
    {"attn_rel_clip.weight", &LayerWeights::attn_rel_clip, Role::kWidenBf16,
     Where::kAll, SHAPE(c.rel_dim, c.n_head)},
    {"attn_rel_bias.weight", &LayerWeights::attn_rel_bias, Role::kWidenBf16,
     Where::kAll, SHAPE(c.rel_dim, c.rel_extent)},
    {"attn_k_conv.weight", &LayerWeights::attn_k_conv, Role::kWidenBf16,
     Where::kAll, SHAPE(c.conv_kernel, c.n_head_kv* c.head_dim)},
    {"attn_v_conv.weight", &LayerWeights::attn_v_conv, Role::kWidenBf16,
     Where::kAll, SHAPE(c.conv_kernel, c.n_head_kv* c.head_dim)},
    {"attn_k_conv_proj.weight", &LayerWeights::attn_k_conv_proj,
     Role::kDirectDense, Where::kGlobal,
     SHAPE(c.n_embd, c.conv_kernel* c.n_head_kv)},
    {"attn_v_conv_proj.weight", &LayerWeights::attn_v_conv_proj,
     Role::kDirectDense, Where::kGlobal,
     SHAPE(c.n_embd, c.conv_kernel* c.n_head_kv)},
    {"attn_post_conv.weight", &LayerWeights::attn_post_conv, Role::kWidenBf16,
     Where::kAll, SHAPE(c.conv_kernel, c.n_embd)},
    {"ffn_post_conv.weight", &LayerWeights::ffn_post_conv, Role::kWidenBf16,
     Where::kAll, SHAPE(c.conv_kernel, c.n_embd)},
    // Layer 0 reads the normalised embedding directly; global layers keep one
    // query per q/k/v input.
    {"attn_res_query.weight", &LayerWeights::attn_res_query, Role::kWidenBf16,
     Where::kNotFirst,
     [](const Inkling2Config& c, bool is_global) -> Dims {
       return is_global ? Dims{c.n_embd, 3} : Dims{c.n_embd};
     }},
    {"ffn_res_query.weight", &LayerWeights::ffn_res_query, Role::kWidenBf16,
     Where::kAll, SHAPE(c.n_embd)},
    {"ffn_norm.weight", &LayerWeights::ffn_norm, Role::kWidenBf16, Where::kAll,
     SHAPE(c.n_embd)},
    {"ffn_gate_inp.weight", &LayerWeights::ffn_gate_inp, Role::kWidenBf16,
     Where::kAll, SHAPE(c.n_embd, c.n_expert)},
    {"exp_probs_b.bias", &LayerWeights::exp_probs_b, Role::kWidenBf16,
     Where::kAll, SHAPE(c.n_expert)},
    {"ffn_gate_up_exps.weight", &LayerWeights::ffn_gate_up_exps,
     Role::kBlockScaleExperts, Where::kAll,
     SHAPE(c.n_embd, 2 * c.n_ff_expert, c.n_expert)},
    {"ffn_down_exps.weight", &LayerWeights::ffn_down_exps,
     Role::kBlockScaleExperts, Where::kAll,
     SHAPE(c.n_ff_expert, c.n_embd, c.n_expert)},
};
struct GlobalField {
  const char* name;
  TensorRef Inkling2Weights::* member;
  Role role;
  Dims (*shape)(const Inkling2Config&, bool);
};
const GlobalField kGlobals[] = {
    {"token_embd.weight", &Inkling2Weights::token_embd, Role::kDirectDense,
     SHAPE(c.n_embd, c.n_vocab)},
    {"token_embd_norm.weight", &Inkling2Weights::token_embd_norm,
     Role::kWidenBf16, SHAPE(c.n_embd)},
    {"output.weight", &Inkling2Weights::output, Role::kDirectDense,
     SHAPE(c.n_embd, c.n_vocab)},
    {"output_norm.weight", &Inkling2Weights::output_norm, Role::kWidenBf16,
     SHAPE(c.n_embd)},
    {"output_res_query.weight", &Inkling2Weights::output_res_query,
     Role::kWidenBf16, SHAPE(c.n_embd)},
};
// Per-expert scales sit beside the expert tensors.
const Field kScaleFields[] = {
    {"ffn_gate_up_exps.scale", &LayerWeights::ffn_gate_up_scale,
     Role::kWidenBf16, Where::kAll, SHAPE(c.n_expert)},
    {"ffn_down_exps.scale", &LayerWeights::ffn_down_scale, Role::kWidenBf16,
     Where::kAll, SHAPE(c.n_expert)},
    // One UE8M0 exponent per 32 values of a row, beside MXFP8 experts.
    {"ffn_gate_up_exps.mx_scale", &LayerWeights::ffn_gate_up_mx,
     Role::kMxExponent, Where::kAll,
     SHAPE(c.n_embd / kMxfp8Block, 2 * c.n_ff_expert, c.n_expert)},
    {"ffn_down_exps.mx_scale", &LayerWeights::ffn_down_mx, Role::kMxExponent,
     Where::kAll, SHAPE(c.n_ff_expert / kMxfp8Block, c.n_embd, c.n_expert)},
};
#undef SHAPE

constexpr std::string_view kStreamNames[kStreams] = {"q", "k", "v", "ffn"};
struct ControllerField {
  std::string_view name;
  TensorRef LoopController::* member;
};
constexpr ControllerField kLoopParts[] = {{"down", &LoopController::down},
                                          {"gain", &LoopController::gain},
                                          {"forget", &LoopController::forget}};

std::string TypeLabel(GgmlType type) {
  const auto name = TypeName(type);
  return name == "UNKNOWN"
             ? "type " + std::to_string(static_cast<unsigned>(type))
             : std::string(name);
}

class Binder : public core::weights::GgufMatrixBinder {
public:
  using GgufMatrixBinder::GgufMatrixBinder;

  /// Finds `name`, checks shape and type, fills `out`. A missing tensor is an
  /// error unless `optional`.
  bool Take(TensorRef& out, const std::string& name, Role role, const Dims& ne,
            bool optional = false) {
    const auto* info = Find(
        name, ne, [role](GgmlType type) { return UploadAccepts(role, type); },
        !optional);
    if (!info)
      return ok();
    const auto type = info->type;
    out.type = type;
    out.data = info->data;
    out.size_bytes = info->size_bytes;
    out.n_dims = static_cast<std::uint32_t>(ne.size());
    std::ranges::copy(ne, out.ne.begin());
    if (!info->sized) {
      // Core could not size it; the extension sizes NVFP4 and the MXFP8
      // value / exponent bytes (one per element) and nothing else.
      const auto bytes = type == kNvfp4 ? Nvfp4Bytes(info->ElementCount())
                         : type == kMxfp8E4m3 || type == kUe8m0
                             ? info->ElementCount()
                             : 0;
      if (bytes == 0 || bytes > info->size_bytes) {
        return Fail(name + " (" + TypeLabel(type) + ") cannot be sized");
      }
      out.size_bytes = static_cast<std::size_t>(bytes);
    }
    if (UploadEncodingFor(role, type) == UploadEncoding::kF32) {
      // Small tensors are used as F32 everywhere: widen a BF16 copy once.
      const auto count = static_cast<std::size_t>(info->ElementCount());
      if (info->size_bytes < count * 2)
        return Fail(name + " is smaller than its shape");
      out.data = Widen(type, info->data, count);
      out.type = GgmlType::kF32;
      out.size_bytes = count * sizeof(float);
    }
    claimed_.insert(info->name);
    return true;
  }

  /// Reports the first tensor of the file that nothing claimed.
  bool CheckAllClaimed() {
    for (const auto& tensor : reader().GetTensors()) {
      if (!claimed_.contains(tensor.name)) {
        return Fail("unexpected tensor " + std::string(tensor.name));
      }
    }
    return true;
  }

private:
  std::unordered_set<std::string_view> claimed_;
};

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
  const auto wanted = [&](Where where) {
    switch (where) {
      case Where::kAll:
        return true;
      case Where::kSwa:
        return !layer.is_global;
      case Where::kGlobal:
        return layer.is_global;
      case Where::kNotFirst:
        return il != 0;
    }
    return false;
  };
  for (const auto& f : kFields) {
    if (wanted(f.where) && !b.Take(layer.*f.member, Blk(il, f.suffix), f.role,
                                   f.shape(c, layer.is_global))) {
      return false;
    }
  }
  const TensorRef* experts[] = {&layer.ffn_gate_up_exps, &layer.ffn_down_exps};
  const bool mxfp8 = experts[0]->type == kMxfp8E4m3;
  if (mxfp8 != (experts[1]->type == kMxfp8E4m3))
    return b.Fail(Blk(il, "ffn experts") +
                  ": MXFP8 gate/up and down must both be MXFP8");
  if (mxfp8 && !::gufo::hip::moe::kMxExperts.Supports(c.n_embd, c.n_ff_expert))
    return b.Fail(
        Blk(il, "ffn experts") +
        ": MXFP8 gate/up and down require whole exponent blocks in every row");
  for (std::size_t i = 0; i < 2; ++i) {
    // NVFP4 needs its per-expert F32 scale (optional for other types), MXFP8
    // its exponents (a stray exponent tensor stays unclaimed and fails).
    const bool nvfp4 = experts[i]->type == kNvfp4;
    const auto& f = kScaleFields[i];
    if (!b.Take(layer.*f.member, Blk(il, f.suffix), f.role, f.shape(c, false),
                !nvfp4)) {
      return false;
    }
    const auto& m = kScaleFields[2 + i];
    if (mxfp8 && !b.Take(layer.*m.member, Blk(il, m.suffix), m.role,
                         m.shape(c, false))) {
      return false;
    }
  }
  return true;
}

/// Loop controllers and message queries of every core layer.
bool BindLoop(Binder& b, const Inkling2Config& c,
              std::array<LayerWeights, Inkling2Config::kPhysLayers>& layers) {
  const Dims shapes[] = {{2 * c.n_embd, c.gate_rank},
                         {c.gate_rank, c.n_embd},
                         {c.gate_rank, c.n_embd}};
  for (auto il = c.core_start; il < c.core_end; ++il) {
    auto& layer = layers[il];
    for (std::size_t s = 0; s < kStreams; ++s) {
      for (std::size_t part = 0; part < std::size(kLoopParts); ++part) {
        const auto name = std::string(kStreamNames[s]) + "_ctrl_" +
                          std::string(kLoopParts[part].name);
        if (!b.Take(layer.loop[s].*kLoopParts[part].member,
                    Blk(il, "loop_" + name + ".weight"), Role::kWidenBf16,
                    shapes[part])) {
          return false;
        }
      }
    }
    TensorRef packed;
    if (!b.Take(packed, Blk(il, "loop_msg_query.weight"), Role::kWidenBf16,
                {c.n_embd, kStreams})) {
      return false;
    }
    for (std::uint64_t s = 0; s < kStreams; ++s) {
      layer.msg_query[s] = Row(packed, s);
    }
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
  for (const auto& field : kGlobals) {
    if (!b.Take(w.*field.member, field.name, field.role, field.shape(c, false)))
      return std::nullopt;
  }
  for (std::uint32_t il = 0; il < c.n_phys; ++il) {
    if (!BindLayer(b, c, il, w.layers[il]))
      return std::nullopt;
  }
  if (!BindLoop(b, c, w.layers) || !b.CheckAllClaimed())
    return std::nullopt;
  w.widened = std::move(b.converted);
  return w;
}

void ForEachTensor(
    const Inkling2Weights& w,
    const std::function<void(const std::string&, const TensorRef&)>& fn) {
  for (const auto& field : kGlobals)
    fn(field.name, w.*field.member);
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    const auto& layer = w.layers[il];
    for (const auto fields : {std::span<const Field>(kFields),
                              std::span<const Field>(kScaleFields)}) {
      for (const auto& f : fields) {
        if (layer.*f.member) {
          fn(Blk(il, f.suffix), layer.*f.member);
        }
      }
    }
    for (std::size_t s = 0; s < kStreams && layer.is_core; ++s) {
      fn(Blk(il, "msg_query." + std::string(kStreamNames[s])),
         layer.msg_query[s]);
      for (std::size_t part = 0; part < std::size(kLoopParts); ++part) {
        fn(Blk(il, "loop." + std::string(kStreamNames[s]) + "." +
                       std::string(kLoopParts[part].name)),
           layer.loop[s].*kLoopParts[part].member);
      }
    }
  }
}

void ForEachDenseMatrix(
    Inkling2Weights& w,
    const std::function<void(const std::string&, TensorRef&)>& fn) {
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    for (const auto& f : kFields)
      if (f.requantize)
        fn(Blk(il, f.suffix), w.layers[il].*f.member);
  }
  fn("output.weight", w.output);
}

std::size_t RetypeDenseToQ8_0(Inkling2Weights& w) {
  std::size_t retyped = 0;
  ForEachDenseMatrix(w, [&](const std::string&, TensorRef& t) {
    // Q8_0 blocks run along ne[0] (2304 or 3072, whole blocks).
    if (!t ||
        UploadEncodingFor(Role::kRequantizeBf16, t.type) !=
            UploadEncoding::kQ8_0 ||
        !core::weights::UploadedRowBytes(GgmlType::kQ8_0, t.ne[0])) {
      return;
    }
    t.type = GgmlType::kQ8_0;
    t.size_bytes = core::weights::Q8_0Bytes(t.ne[1] * t.ne[2], t.ne[0]);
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
  out << "layout inkling2_loop (24 blocks), " << tensors << " tensors\n";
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
