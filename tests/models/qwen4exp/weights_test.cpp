// HC mixer binding for both GGUF layouts, on in-memory tensor files.
#include "src/models/qwen4exp/weights.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen4exp/route_policy.hpp"

namespace q = gufo::models::qwen4exp;
using gufo::core::GgmlType;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

struct Spec {
  std::string name;
  std::vector<std::uint64_t> dims;
  GgmlType type;
  std::size_t bytes;
};

// Explicit payloads by tensor name; other tensors get the fill below.
std::map<std::string, std::vector<std::uint8_t>> payloads;

// A tensor-only GGUF: no metadata, 32-byte alignment, tensor `i` filled with
// the byte value i + 1 except that every byte of row r of a tensor named
// *down_inject* is r + 1, so slices are identifiable.
std::vector<std::uint8_t> Build(const std::vector<Spec>& tensors,
                                std::size_t drop_tail = 0) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto at = bytes.size();
    bytes.resize(at + sizeof(value));
    std::memcpy(bytes.data() + at, &value, sizeof(value));
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{tensors.size()});
  pod(std::uint64_t{0});
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    pod(std::uint64_t{t.name.size()});
    bytes.insert(bytes.end(), t.name.begin(), t.name.end());
    pod(static_cast<std::uint32_t>(t.dims.size()));
    for (const auto d : t.dims)
      pod(d);
    pod(static_cast<std::uint32_t>(t.type));
    pod(offset);
    offset += (t.bytes + 31) / 32 * 32;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    const auto begin = bytes.size();
    bytes.resize(begin + (t.bytes + 31) / 32 * 32, 0);
    const std::size_t rows = t.dims.size() > 1 ? t.dims[1] : 1;
    const bool by_row = t.name.find("down_inject") != std::string::npos ||
                        t.name.find("qkv_gate") != std::string::npos ||
                        t.name.find("beta_alpha") != std::string::npos;
    for (std::size_t b = 0; b < t.bytes; ++b)
      bytes[begin + b] =
          static_cast<std::uint8_t>(by_row ? b / (t.bytes / rows) + 1 : i + 1);
    if (const auto it = payloads.find(t.name); it != payloads.end())
      std::memcpy(bytes.data() + begin, it->second.data(), it->second.size());
  }
  bytes.resize(bytes.size() - drop_tail);
  return bytes;
}

std::uint32_t g_hidden = 8;

q::Config Geometry() {
  q::Config c;
  c.hidden_size = g_hidden;
  c.hc_count = 4;  // hc_dim 32: one Q8_0 block per row
  c.hc_low_rank = 3;
  return c;
}

constexpr std::size_t kQ8Row = 34;
constexpr std::size_t kBf16Row = 64;

struct Bound {
  std::unique_ptr<gufo::core::GgufReader> reader;
  std::vector<std::uint8_t> bytes;
  q::HcMixer mixer;
  std::string error;
};

Bound Bind(std::vector<Spec> tensors, bool with_inject = true,
           const std::string& prefix = "blk.0.hc_attn",
           std::size_t drop_tail = 0) {
  Bound b;
  b.bytes = Build(tensors, drop_tail);
  b.reader = gufo::core::GgufReader::OpenMemory(b.bytes.data(), b.bytes.size(),
                                                &b.error);
  if (b.reader != nullptr) {
    b.error.clear();
    b.mixer =
        q::BindHcMixer(*b.reader, prefix, Geometry(), with_inject, &b.error);
  }
  return b;
}

Spec Norm() {
  return {"blk.0.hc_attn_norm.weight", {32}, GgmlType::kF32, 128};
}
Spec Up() {
  return {"blk.0.hc_attn_up.weight", {3, 32}, GgmlType::kF32, 3 * 32 * 4};
}

void TestCombined(GgmlType type, std::size_t row) {
  payloads.clear();
  const std::size_t rows = 3 + 4;
  auto b =
      Bind({Norm(),
            {"blk.0.hc_attn_down_inject.weight", {32, rows}, type, row * rows},
            Up()});
  Check(b.error.empty() && !b.mixer.down.empty(), b.error.c_str());
  const auto& m = b.mixer;
  Check(m.down.type == type && m.inject.type == type, "slice keeps the type");
  Check(m.down.rows == 3 && m.inject.rows == 4, "slice rows");
  Check(m.down.cols == 32 && m.inject.cols == 32, "slice columns");
  Check(m.inject.file_offset == m.down.file_offset + 3 * row,
        "inject starts after the down rows");
  Check(static_cast<const std::uint8_t*>(m.inject.data) ==
            static_cast<const std::uint8_t*>(m.down.data) + 3 * row,
        "inject data pointer is a byte-offset view");
  Check(m.down.SizeBytes() == 3 * row && m.inject.SizeBytes() == 4 * row,
        "slice sizes");
  const auto* d = static_cast<const std::uint8_t*>(m.down.data);
  const auto* j = static_cast<const std::uint8_t*>(m.inject.data);
  Check(d[0] == 1 && d[3 * row - 1] == 3, "down holds rows 0..2");
  Check(j[0] == 4 && j[4 * row - 1] == 7, "inject holds rows 3..6");
  Check(m.down.shard == m.inject.shard && m.up.rows == 32, "shared shard");
  // The slice must stay inside its shard: the last inject row ends at the
  // combined tensor's end.
  const auto& region = b.reader->GetMappedRegions()[m.inject.shard];
  Check(m.inject.file_offset + m.inject.SizeBytes() <= region.size,
        "inject slice inside the file");
}

// 64-column rows are two Q8_0 blocks (68 bytes) or 128 BF16 bytes, so a wrong
// row stride would misplace the inject slice. Also covers hc_ffn.
void TestCombinedWide(GgmlType type, std::size_t row) {
  payloads.clear();
  g_hidden = 16;  // hc_dim 64
  const std::size_t rows = 3 + 4;
  auto b =
      Bind({{"blk.0.hc_ffn_norm.weight", {64}, GgmlType::kF32, 256},
            {"blk.0.hc_ffn_down_inject.weight", {64, rows}, type, row * rows},
            {"blk.0.hc_ffn_up.weight", {3, 64}, GgmlType::kF32, 3 * 64 * 4}},
           true, "blk.0.hc_ffn");
  g_hidden = 8;
  Check(b.error.empty() && !b.mixer.down.empty(), b.error.c_str());
  const auto& m = b.mixer;
  Check(m.down.RowBytes() == row && m.inject.RowBytes() == row,
        "wide rows have the expected stride");
  Check(m.inject.file_offset == m.down.file_offset + 3 * row,
        "wide inject offset uses the row stride");
  const auto* d = static_cast<const std::uint8_t*>(m.down.data);
  const auto* j = static_cast<const std::uint8_t*>(m.inject.data);
  Check(d[0] == 1 && d[3 * row - 1] == 3 && j[0] == 4 && j[4 * row - 1] == 7,
        "wide slices hold the right rows");
}

void TestSeparate() {
  payloads.clear();
  auto b = Bind(
      {Norm(),
       {"blk.0.hc_attn_down.weight", {32, 3}, GgmlType::kQ8_0, 3 * kQ8Row},
       Up(),
       {"blk.0.hc_attn_inject.weight", {32, 4}, GgmlType::kF32, 4 * 32 * 4}});
  Check(b.error.empty() && !b.mixer.down.empty(), b.error.c_str());
  Check(b.mixer.down.rows == 3 && b.mixer.inject.rows == 4 &&
            b.mixer.inject.type == GgmlType::kF32,
        "separate layout binds as before");
  // A head mixer has no inject tensor and uses separate down/up only.
  auto head =
      Bind({{"output_hc_norm.weight", {32}, GgmlType::kF32, 128},
            {"output_hc_down.weight", {32, 3}, GgmlType::kQ8_0, 3 * kQ8Row},
            {"output_hc_up.weight", {3, 32}, GgmlType::kF32, 3 * 32 * 4}},
           false, "output_hc");
  Check(head.error.empty() && head.mixer.inject.empty() &&
            !head.mixer.down.empty() && !head.mixer.up.empty(),
        "head mixer binds without inject");
}

void TestRejections() {
  payloads.clear();
  const Spec down = {
      "blk.0.hc_attn_down.weight", {32, 3}, GgmlType::kQ8_0, 3 * kQ8Row};
  const Spec combined = {
      "blk.0.hc_attn_down_inject.weight", {32, 7}, GgmlType::kQ8_0, 7 * kQ8Row};
  auto both = Bind({Norm(), down, Up(), combined});
  Check(both.mixer.down.empty() && both.error.find("both") != std::string::npos,
        "both layouts rejected");
  auto neither = Bind({Norm(), Up()});
  Check(neither.mixer.down.empty() &&
            neither.error.find("_down_inject.weight") != std::string::npos,
        "missing mixer rejected with both names");
  auto only_inject =
      Bind({Norm(),
            Up(),
            {"blk.0.hc_attn_inject.weight", {32, 4}, GgmlType::kF32, 512}});
  Check(only_inject.mixer.down.empty() &&
            only_inject.error.find("hc_attn_down.weight") != std::string::npos,
        "inject without down rejected");
  auto only_down = Bind({Norm(), down, Up()});
  Check(only_down.mixer.down.empty() &&
            only_down.error.find("hc_attn_inject.weight") != std::string::npos,
        "down without inject rejected");
  auto wrong_rows = Bind(
      {Norm(), {combined.name, {32, 6}, GgmlType::kQ8_0, 6 * kQ8Row}, Up()});
  Check(wrong_rows.mixer.down.empty() &&
            wrong_rows.error.find("shape") != std::string::npos,
        "combined tensor with the wrong row count rejected");
  // The combined rows upload as both a dense down projection and inject
  // rows (route::UploadAccepts for each role): F16 suits both, Q4_K neither.
  auto f16 =
      Bind({Norm(), {combined.name, {32, 7}, GgmlType::kF16, 7 * 64}, Up()});
  Check(f16.error.empty() && f16.mixer.down.type == GgmlType::kF16 &&
            f16.mixer.inject.type == GgmlType::kF16,
        "combined F16 binds for the down and inject roles");
  auto separate_f16 =
      Bind({Norm(),
            down,
            Up(),
            {"blk.0.hc_attn_inject.weight", {32, 4}, GgmlType::kF16, 4 * 64}});
  Check(separate_f16.error.empty() &&
            separate_f16.mixer.inject.type == GgmlType::kF16,
        "separate F16 inject rows bind");
  g_hidden = 64;  // hc_dim 256: one Q4_K block per row
  auto q4k = Bind(
      {{"blk.0.hc_attn_norm.weight", {256}, GgmlType::kF32, 1024},
       {combined.name, {256, 7}, GgmlType::kQ4_K, 7 * 144},
       {"blk.0.hc_attn_up.weight", {3, 256}, GgmlType::kF32, 3 * 256 * 4}});
  g_hidden = 8;
  Check(q4k.mixer.down.empty() &&
            q4k.error.find("unsupported format") != std::string::npos,
        "combined Q4_K (no dense or inject upload) rejected");
  // The head mixer never reads the combined form.
  auto head = Bind(
      {{"output_hc_norm.weight", {32}, GgmlType::kF32, 128},
       {"output_hc_down_inject.weight", {32, 7}, GgmlType::kQ8_0, 7 * kQ8Row},
       {"output_hc_up.weight", {3, 32}, GgmlType::kF32, 3 * 32 * 4}},
      false, "output_hc");
  Check(head.mixer.down.empty(), "head mixer ignores the combined form");
}

void TestTruncated() {
  payloads.clear();
  auto b = Bind({Norm(),
                 {"blk.0.hc_attn_down_inject.weight",
                  {32, 7},
                  GgmlType::kQ8_0,
                  7 * kQ8Row},
                 Up()},
                true, "blk.0.hc_attn", 8 * 32);
  Check(b.mixer.down.empty() && !b.error.empty(),
        "tensor running past the file rejected");
}

// ---- Whole linear layer: combined qkv|gate, beta|alpha and a narrow PLE conv.

// Hidden size and expert width of the synthetic layer; the Q4_K / Q6_K expert
// formats need 256-wide rows.
std::uint32_t g_layer_hidden = 32;
std::uint32_t g_layer_ff = 32;

q::Config LayerGeometry() {
  q::Config c;
  c.hidden_size = g_layer_hidden;
  c.hc_count = 4;  // hc_dim 4 * hidden
  c.hc_low_rank = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 4;
  c.ssm_num_k_heads = 2;  // key dim 8
  c.ssm_num_v_heads = 4;  // value dim 16, conv channels 32
  c.num_experts = 2;
  c.expert_ff = g_layer_ff;
  c.shared_expert_ff = 32;
  c.ple_heads = 2;
  c.ple_head_dim = 4;  // ple dim 8
  c.ple_conv_kernel = 4;
  return c;
}

std::size_t Bytes(GgmlType type, std::size_t elements) {
  switch (type) {
    case GgmlType::kF32:
      return 4 * elements;
    case GgmlType::kQ8_0:
      return elements / 32 * 34;
    case GgmlType::kQ4_K:
      return elements / 256 * 144;
    case GgmlType::kQ5_K:
      return elements / 256 * 176;
    case GgmlType::kQ6_K:
      return elements / 256 * 210;
    default:
      return 2 * elements;
  }
}

Spec Tensor(const std::string& name, std::vector<std::uint64_t> dims,
            GgmlType type) {
  std::size_t elements = 1;
  for (const auto d : dims)
    elements *= d;
  return {name, std::move(dims), type, Bytes(type, elements)};
}

struct LayerForm {
  bool combined_qkv_gate{false};
  bool combined_beta_alpha{false};
  GgmlType ple_conv{GgmlType::kF32};
  GgmlType expert_gate_up{GgmlType::kQ8_0};
  GgmlType expert_down{GgmlType::kQ8_0};
};

// Every tensor of a linear PLE layer 1 of LayerGeometry().
std::vector<Spec> LinearLayer(const LayerForm& f) {
  const std::string p = "blk.1.";
  const auto F = GgmlType::kF32;
  const auto Q = GgmlType::kQ8_0;
  const std::uint64_t H = g_layer_hidden, D = 4 * H, X = g_layer_ff;
  std::vector<Spec> t;
  for (const char* m : {"hc_attn", "hc_ffn"}) {
    const std::string n = p + m;
    t.push_back(Tensor(n + "_norm.weight", {D}, F));
    t.push_back(Tensor(n + "_down.weight", {D, 4}, Q));
    t.push_back(Tensor(n + "_up.weight", {4, D}, F));
    t.push_back(Tensor(n + "_inject.weight", {D, 4}, F));
  }
  if (f.combined_qkv_gate) {
    t.push_back(Tensor(p + "attn_qkv_gate.weight", {H, 48}, Q));
  } else {
    t.push_back(Tensor(p + "attn_qkv.weight", {H, 32}, Q));
    t.push_back(Tensor(p + "attn_gate.weight", {H, 16}, Q));
  }
  t.push_back(Tensor(p + "ssm_conv1d.weight", {4, 32}, F));
  if (f.combined_beta_alpha) {
    t.push_back(Tensor(p + "ssm_beta_alpha.weight", {H, 8}, Q));
  } else {
    t.push_back(Tensor(p + "ssm_alpha.weight", {H, 4}, Q));
    t.push_back(Tensor(p + "ssm_beta.weight", {H, 4}, Q));
  }
  t.push_back(Tensor(p + "ssm_dt.bias", {4}, F));
  t.push_back(Tensor(p + "ssm_a", {4}, F));
  t.push_back(Tensor(p + "ssm_norm.weight", {4}, F));
  t.push_back(Tensor(p + "ssm_out.weight", {16, H}, F));
  t.push_back(Tensor(p + "ple_key.weight", {8, D}, F));
  t.push_back(Tensor(p + "ple_value.weight", {8, H}, F));
  for (const char* n : {"ple_norm_key", "ple_norm_query", "ple_norm_conv"})
    t.push_back(Tensor(p + n + ".weight", {D}, F));
  t.push_back(Tensor(p + "ple_conv1d.weight", {4, D}, f.ple_conv));
  t.push_back(Tensor(p + "ffn_gate_inp.weight", {H, 2}, F));
  t.push_back(Tensor(p + "ffn_gate_exps.weight", {H, X, 2}, f.expert_gate_up));
  t.push_back(Tensor(p + "ffn_up_exps.weight", {H, X, 2}, f.expert_gate_up));
  t.push_back(Tensor(p + "ffn_down_exps.weight", {X, H, 2}, f.expert_down));
  t.push_back(Tensor(p + "ffn_gate_inp_shexp.weight", {H}, F));
  t.push_back(Tensor(p + "ffn_gate_shexp.weight", {H, 32}, Q));
  t.push_back(Tensor(p + "ffn_up_shexp.weight", {H, 32}, Q));
  t.push_back(Tensor(p + "ffn_down_shexp.weight", {32, H}, Q));
  return t;
}

struct Layer {
  std::vector<std::uint8_t> bytes;
  std::unique_ptr<gufo::core::GgufReader> reader;
  q::LayerWeights weights;
  std::shared_ptr<std::deque<std::vector<float>>> converted;
  std::string error;
  bool bound{false};
};

Layer BindLinear(std::vector<Spec> tensors, std::size_t drop_tail = 0) {
  Layer l;
  l.bytes = Build(tensors, drop_tail);
  l.reader = gufo::core::GgufReader::OpenMemory(l.bytes.data(), l.bytes.size(),
                                                &l.error);
  if (l.reader == nullptr)
    return l;
  l.error.clear();
  l.weights = q::BindLayer(*l.reader, LayerGeometry(), 1, true, true, false,
                           l.converted, &l.error);
  l.bound = !l.weights.ssm_qkv.empty();
  return l;
}

const std::uint8_t* Bytes(const q::TensorRef& t) {
  return static_cast<const std::uint8_t*>(t.data);
}

void TestLinearCombined() {
  payloads.clear();
  auto l = BindLinear(LinearLayer({true, true}));
  Check(l.bound, l.error.c_str());
  const auto& w = l.weights;
  // Rows 0..31 are qkv, rows 32..47 are the z gate (llama.cpp qwen4exp:
  // n_qkv = ne0 - n_z, z viewed at row n_qkv).
  Check(w.ssm_qkv.rows == 32 && w.ssm_gate.rows == 16, "qkv/gate rows");
  Check(w.ssm_qkv.cols == 32 && w.ssm_gate.cols == 32, "qkv/gate cols");
  Check(w.ssm_qkv.type == GgmlType::kQ8_0 && w.ssm_gate.type == GgmlType::kQ8_0,
        "qkv/gate keep Q8_0");
  Check(w.ssm_gate.file_offset == w.ssm_qkv.file_offset + 32 * kQ8Row,
        "gate starts after the qkv rows");
  Check(Bytes(w.ssm_qkv)[0] == 1 && Bytes(w.ssm_qkv)[32 * kQ8Row - 1] == 32,
        "qkv holds rows 0..31");
  Check(Bytes(w.ssm_gate)[0] == 33 && Bytes(w.ssm_gate)[16 * kQ8Row - 1] == 48,
        "gate holds rows 32..47");
  // Rows 0..3 are beta, rows 4..7 are alpha (beta viewed at offset 0, alpha
  // at row num_v_heads).
  Check(w.ssm_beta.rows == 4 && w.ssm_alpha.rows == 4, "beta/alpha rows");
  Check(Bytes(w.ssm_beta)[0] == 1 && Bytes(w.ssm_beta)[4 * kQ8Row - 1] == 4,
        "beta holds the first rows");
  Check(Bytes(w.ssm_alpha)[0] == 5 && Bytes(w.ssm_alpha)[4 * kQ8Row - 1] == 8,
        "alpha holds the last rows");
  Check(w.ssm_alpha.file_offset == w.ssm_beta.file_offset + 4 * kQ8Row,
        "alpha starts after the beta rows");
}

void TestLinearSeparate() {
  payloads.clear();
  auto l = BindLinear(LinearLayer({false, false}));
  Check(l.bound, l.error.c_str());
  const auto& w = l.weights;
  Check(w.ssm_qkv.rows == 32 && w.ssm_gate.rows == 16 &&
            w.ssm_alpha.rows == 4 && w.ssm_beta.rows == 4,
        "separate layout binds as before");
  Check(w.ssm_qkv.name == "blk.1.attn_qkv.weight" &&
            w.ssm_beta.name == "blk.1.ssm_beta.weight",
        "separate tensors keep their own names");
}

void TestLinearErrors() {
  payloads.clear();
  auto both = LinearLayer({true, false});
  both.push_back(Tensor("blk.1.attn_qkv.weight", {32, 32}, GgmlType::kQ8_0));
  auto l = BindLinear(both);
  Check(!l.bound && l.error.find("both layouts") != std::string::npos,
        "qkv_gate together with attn_qkv rejected");
  auto neither = LinearLayer({false, false});
  neither.erase(
      std::remove_if(neither.begin(), neither.end(),
                     [](const Spec& s) {
                       return s.name.find("ssm_alpha") != std::string::npos ||
                              s.name.find("ssm_beta") != std::string::npos;
                     }),
      neither.end());
  l = BindLinear(neither);
  Check(!l.bound && l.error.find("ssm_beta_alpha.weight") != std::string::npos,
        "missing alpha/beta names the combined tensor");
  auto wrong = LinearLayer({false, true});
  for (auto& s : wrong)
    if (s.name == "blk.1.ssm_beta_alpha.weight") {
      s.dims = {32, 7};
      s.bytes = 7 * kQ8Row;
    }
  l = BindLinear(wrong);
  Check(!l.bound && l.error.find("shape") != std::string::npos,
        "combined beta_alpha with the wrong rows rejected");
  auto bad_type = LinearLayer({true, true});
  for (auto& s : bad_type)
    if (s.name == "blk.1.attn_qkv_gate.weight") {
      s.type = GgmlType::kQ5_1;  // not a dense projection format
      s.bytes = 48 * 24;
    }
  l = BindLinear(bad_type);
  Check(!l.bound && l.error.find("unsupported format") != std::string::npos,
        "combined qkv_gate of an unsupported type rejected");
  l = BindLinear(LinearLayer({true, true}), 16 * 32);
  Check(!l.bound && !l.error.empty(), "truncated layer file rejected");
}

// The Unsloth mixes: Q4_K gate/up with Q6_K down (UD-Q4_K_XL layers 16-39),
// all-Q6_K banks (UD-Q6_K_XL) and Q5_K banks bind with the right shapes and
// formats; a format outside the routed list is refused.
void TestExpertFormats() {
  payloads.clear();
  g_layer_hidden = 256;
  g_layer_ff = 256;
  const struct {
    GgmlType gate_up, down;
  } cases[] = {{GgmlType::kQ4_K, GgmlType::kQ6_K},
               {GgmlType::kQ6_K, GgmlType::kQ6_K},
               {GgmlType::kQ5_K, GgmlType::kQ5_K},
               {GgmlType::kQ8_0, GgmlType::kQ8_0}};
  for (const auto& c : cases) {
    auto l = BindLinear(
        LinearLayer({true, true, GgmlType::kF32, c.gate_up, c.down}));
    Check(l.bound, l.error.c_str());
    const auto& w = l.weights;
    Check(w.ffn_gate_exps.type == c.gate_up &&
              w.ffn_up_exps.type == c.gate_up &&
              w.ffn_down_exps.type == c.down && w.ffn_gate_exps.experts == 2 &&
              w.ffn_down_exps.cols == 256 && w.ffn_down_exps.rows == 256,
          "routed expert formats bind as stored");
    Check(w.ffn_down_exps.SizeBytes() == Bytes(c.down, 2 * 256 * 256),
          "routed expert byte size follows the stored format");
  }
  auto bad = BindLinear(LinearLayer(
      {true, true, GgmlType::kF32, GgmlType::kQ4_K, GgmlType::kIQ4_NL}));
  Check(!bad.bound && bad.error.find("unsupported format") != std::string::npos,
        "IQ4_NL is not a routed expert format");
  g_layer_hidden = 32;
  g_layer_ff = 32;
}

// A real GGUF header (GUFO_QFN_BIND_GGUF: a model file, or a header-only
// sparse copy of one, the first shard of a split set): the whole trunk binds,
// and every vocabulary matrix and routed bank has an upload for its role.
// Skipped without the variable (not a pass for the real files).
void TestRealHeader() {
  const char* path = std::getenv("GUFO_QFN_BIND_GGUF");
  if (path == nullptr || *path == 0) {
    std::printf("real-header bind: skipped (GUFO_QFN_BIND_GGUF unset)\n");
    return;
  }
  namespace route = q::route;
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  Check(reader != nullptr, error.c_str());
  if (reader == nullptr)
    return;
  auto w = q::ModelWeights::Bind(*reader, &error);
  Check(w.has_value(), error.c_str());
  if (!w.has_value())
    return;
  const auto show = [](const char* name, const q::TensorRef& t,
                       route::UploadRole role) {
    const auto e = route::UploadEncodingFor(role, t.type);
    std::printf("  %s %s -> encoding %d\n", name,
                std::string(gufo::core::ToString(t.type)).c_str(),
                static_cast<int>(e));
    Check(e != route::UploadEncoding::kUnsupported, name);
    return e;
  };
  std::printf("real-header bind: %s, %zu layers\n", path, w->layers.size());
  show("token_embd", w->token_embd, route::UploadRole::kTokenEmbedding);
  show("output", w->output, route::UploadRole::kOutputHead);
  std::size_t reencoded = 0;
  for (const auto& l : w->layers)
    for (const auto* t : {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
      const auto e =
          route::UploadEncodingFor(route::UploadRole::kRoutedExperts, t->type);
      Check(e != route::UploadEncoding::kUnsupported, "routed bank format");
      reencoded += e == route::UploadEncoding::kQ8_0;
    }
  std::printf("  routed banks re-encoded to Q8_0: %zu\n", reencoded);
}

void TestPleConvWidening() {
  payloads.clear();
  // 1, -2, 0.5 and the smallest subnormal 2^-24.
  const std::uint16_t f16[4] = {0x3C00, 0xC000, 0x3800, 0x0001};
  const std::uint16_t bf16[4] = {0x3F80, 0xC000, 0x3F00, 0x0000};
  for (const auto type : {GgmlType::kF16, GgmlType::kBF16}) {
    const auto* src = type == GgmlType::kF16 ? f16 : bf16;
    payloads["blk.1.ple_conv1d.weight"].assign(
        reinterpret_cast<const std::uint8_t*>(src),
        reinterpret_cast<const std::uint8_t*>(src) + 8);
    auto l = BindLinear(LinearLayer({true, true, type}));
    Check(l.bound, l.error.c_str());
    const auto& c = l.weights.ple_conv1d;
    Check(c.type == GgmlType::kF32 && c.memory_owned && c.rows == 128 &&
              c.cols == 4 && c.SizeBytes() == 4 * 128 * 4,
          "narrow PLE conv widened to owned F32");
    const auto* v = static_cast<const float*>(c.data);
    const float expected[4] = {1.0F, -2.0F, 0.5F,
                               type == GgmlType::kF16 ? 5.9604645e-8F : 0.0F};
    Check(v[0] == expected[0] && v[1] == expected[1] && v[2] == expected[2] &&
              v[3] == expected[3],
          "widened PLE conv values are exact");
    Check(l.converted != nullptr && l.converted->size() == 1,
          "converted copy is kept alive");
  }
  payloads.clear();
  auto l = BindLinear(LinearLayer({true, true, GgmlType::kF32}));
  Check(l.bound && !l.weights.ple_conv1d.memory_owned &&
            l.weights.ple_conv1d.type == GgmlType::kF32,
        "F32 PLE conv stays a file view");
}

}  // namespace

int main() {
  TestCombined(GgmlType::kQ8_0, kQ8Row);
  TestCombined(GgmlType::kBF16, kBf16Row);
  TestCombinedWide(GgmlType::kQ8_0, 68);
  TestCombinedWide(GgmlType::kBF16, 128);
  TestSeparate();
  TestRejections();
  TestTruncated();
  TestLinearCombined();
  TestLinearSeparate();
  TestLinearErrors();
  TestPleConvWidening();
  TestExpertFormats();
  TestRealHeader();
  if (failures != 0) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
