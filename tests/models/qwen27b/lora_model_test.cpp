// Model-level per-session LoRA checks on a real Qwen3.8-27B artifact (GGUF or
// native EXL3), with synthetic random adapters written as llama.cpp LoRA
// GGUFs:
//   - one adapter per hooked target kind (head; full attention q/k/v/o;
//     Gated DeltaNet qkv/gate/alpha/beta/out; FFN gate/up/down): the GPU's
//     logit change (adapted minus base session; prompt pass and two decode
//     steps) against the CPU reference's change with the merged weight
//     W + s B A, so quantisation drift common to both cancels;
//   - stacking two adapters (one at scale 0.5, both on one matrix) on one
//     session against both merged;
//   - the scale: a strong change's logit projection on the merged-weight
//     change lies in (0.75, 1.5), nearer s than 2s or s/2;
//   - when the session's prompt batch reaches the FP16 prefill (1024+
//     rows): each kind's change after one 1100-token FP16 prefill against
//     its change after the same tokens in two FP32 chunks (the deltas read
//     F16 input rows and add to the fused writers' residual rows there);
//   - an unadapted session batched with an adapted one (decode batch and a
//     verification batch; FFN adapters run their own groups, head adapters
//     share the pass) bit-identical to the same session batched with an
//     unadapted peer;
//   - the no-adapter path: a session after ConfigureLora(nullptr)
//     bit-identical to one never configured;
//   - with --mtp MTP_GGUF (unrotated heads; a rotated one skips): the MTP
//     draft head (the target's head) takes the
//     session's head delta: its logit change on one draft step equals
//     s B (A x) of its own plain head row x (CPU, FP64).
// The reference is the CPU Qwen forward (src/models/qwen/forward.cpp) on an
// unrotated GGUF: --model itself when it is one, else --reference (an EXL3
// model needs the GGUF qwen27b_exl3_to_gguf writes from its checkpoint).
// Build: cmake --build --preset gpu-test --target qwen27b_lora_model_test
// Run:   build/gpu-test/tests/models/qwen27b/qwen27b_lora_model_test
//          --model MODEL [--reference GGUF] [--prompt-tokens N]
//          [--mtp MTP_GGUF]
// The CPU reference is slow: expect minutes per target kind.

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/adapt/session_adaptation.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/core/text/model_artifact.hpp"
#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/ssm.hpp"
#include "src/models/qwen/state.hpp"

namespace {

namespace qwen = gufo::models::qwen;
using gufo::adapt::kGlobalLayer;
using gufo::adapt::LoraChoice;
using gufo::adapt::MatrixId;
using gufo::adapt::MatrixRole;
using gufo::core::GgmlType;
using gufo::hip::QwenGpuExecutor;
using gufo::models::QwenModelWeights;
using gufo::models::QwenTensorRef;
using TokenId = gufo::tokenization::TokenId;

int failures = 0;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Expect(bool ok, const std::string& what) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << '\n';
  if (!ok)
    ++failures;
}

// --- Synthetic adapters ----------------------------------------------------

struct Pair {
  std::string base;  ///< the model tensor, e.g. "blk.3.attn_v.weight"
  MatrixId id;
  std::uint32_t in, rank, out;
  std::vector<float> a;  ///< [rank][in]
  std::vector<float> b;  ///< [out][rank]
};

// A llama.cpp LoRA GGUF: F32 <base>.lora_a ne [in, rank] and <base>.lora_b
// ne [rank, out], no alpha (scale 1).
void WriteAdapter(const std::filesystem::path& path,
                  const std::vector<const Pair*>& pairs) {
  std::string out;
  const auto append = [&out](const void* data, std::size_t size) {
    out.append(static_cast<const char*>(data), size);
  };
  const auto pod = [&append](auto value) { append(&value, sizeof(value)); };
  const auto string = [&](std::string_view value) {
    pod(static_cast<std::uint64_t>(value.size()));
    append(value.data(), value.size());
  };
  const std::array<std::pair<std::string_view, std::string_view>, 3> meta = {{
      {"general.architecture", "qwen35"},
      {"general.type", "adapter"},
      {"adapter.type", "lora"},
  }};
  append("GGUF", 4);
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(pairs.size() * 2));
  pod(static_cast<std::uint64_t>(meta.size()));
  for (const auto& [key, value] : meta) {
    string(key);
    pod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kString));
    string(value);
  }
  std::vector<const std::vector<float>*> payloads;
  std::uint64_t offset = 0;
  for (const auto* p : pairs) {
    for (const bool is_a : {true, false}) {
      string(p->base + (is_a ? ".lora_a" : ".lora_b"));
      pod(std::uint32_t{2});
      pod(static_cast<std::uint64_t>(is_a ? p->in : p->rank));
      pod(static_cast<std::uint64_t>(is_a ? p->rank : p->out));
      pod(static_cast<std::uint32_t>(GgmlType::kF32));
      pod(offset);
      const auto& values = is_a ? p->a : p->b;
      payloads.push_back(&values);
      offset += (values.size() * 4 + 31) / 32 * 32;
    }
  }
  while (out.size() % 32)
    out.push_back('\0');
  for (const auto* values : payloads) {
    append(values->data(), values->size() * sizeof(float));
    while (out.size() % 32)
      out.push_back('\0');
  }
  std::ofstream(path, std::ios::binary)
      .write(out.data(), static_cast<std::streamsize>(out.size()));
}

// --- Reference weights -----------------------------------------------------

QwenTensorRef* Ref(QwenModelWeights& w, MatrixId id) {
  if (id.role == MatrixRole::kOutputHead)
    return &w.output;
  auto& l = w.layers.at(id.layer);
  switch (id.role) {
    case MatrixRole::kAttnQ:
      return &l.attn_q;
    case MatrixRole::kAttnK:
      return &l.attn_k;
    case MatrixRole::kAttnV:
      return &l.attn_v;
    case MatrixRole::kAttnOut:
      return &l.attn_output;
    case MatrixRole::kAttnQkv:
      return &l.attn_qkv;
    case MatrixRole::kAttnGate:
      return &l.attn_gate;
    case MatrixRole::kSsmAlpha:
      return &l.ssm_alpha;
    case MatrixRole::kSsmBeta:
      return &l.ssm_beta;
    case MatrixRole::kSsmOut:
      return &l.ssm_out;
    case MatrixRole::kFfnGate:
      return &l.ffn_gate;
    case MatrixRole::kFfnUp:
      return &l.ffn_up;
    case MatrixRole::kFfnDown:
      return &l.ffn_down;
    default:
      throw std::logic_error("no reference tensor for the role");
  }
}

std::size_t RowBytes(GgmlType type, std::size_t cols) {
  switch (type) {
    case GgmlType::kF32:
      return cols * 4;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return cols * 2;
    default:
      return gufo::quant::QuantizedRowBytes(type, cols);
  }
}

// Rows [first, first + count) of a [rows][cols] reference matrix, in F32.
std::vector<float> DenseRows(const QwenTensorRef& t, std::uint32_t cols,
                             std::uint32_t first, std::uint32_t count) {
  Require(t.exl3 == nullptr && !t.empty(), "the reference must be a GGUF");
  const auto row_bytes = RowBytes(t.type, cols);
  Require(row_bytes != 0, "unsupported reference tensor type");
  std::vector<float> w(std::size_t{count} * cols);
  for (std::uint32_t r = 0; r < count; ++r)
    gufo::quant::Dequantize(
        t.type,
        static_cast<const std::uint8_t*>(t.data) + (first + r) * row_bytes,
        w.data() + std::size_t{r} * cols, cols);
  return w;
}

// One merged matrix: owns the F32 storage `Ref` points to.
struct Merged {
  MatrixId id;
  std::vector<float> w;
};

// Adds scale * B A of `p` into `merged` (created from the base on first use).
void Merge(const QwenModelWeights& base, std::vector<Merged>& merged,
           const Pair& p, float scale) {
  auto it = std::find_if(merged.begin(), merged.end(),
                         [&](const Merged& m) { return m.id == p.id; });
  if (it == merged.end()) {
    auto copy = base;
    merged.push_back({p.id, DenseRows(*Ref(copy, p.id), p.in, 0, p.out)});
    it = merged.end() - 1;
  }
  for (std::uint32_t o = 0; o < p.out; ++o) {
    auto* row = it->w.data() + std::size_t{o} * p.in;
    for (std::uint32_t r = 0; r < p.rank; ++r) {
      const float bo = scale * p.b[std::size_t{o} * p.rank + r];
      const float* a = p.a.data() + std::size_t{r} * p.in;
      for (std::uint32_t i = 0; i < p.in; ++i)
        row[i] += bo * a[i];
    }
  }
}

// The reference logits after each of `tokens`' last `rows` tokens.
std::vector<std::vector<float>> ReferenceLogits(
    QwenModelWeights weights, const std::vector<Merged>& merged,
    std::span<const TokenId> tokens, std::size_t rows) {
  for (const auto& m : merged) {
    auto* ref = Ref(weights, m.id);
    ref->data = m.w.data();
    ref->type = GgmlType::kF32;
    ref->num_elements = m.w.size();
    ref->available_bytes = m.w.size() * sizeof(float);
  }
  const auto& c = weights.config;
  gufo::models::QwenKvCache kv(
      c.FullAttentionLayerCount(), c.num_key_value_heads,
      static_cast<std::uint32_t>(tokens.size()), c.head_dim);
  gufo::models::QwenSsmCache ssm(c.num_layers, c.SsmQkvSize(),
                                 c.ssm_conv_kernel, c.ssm_time_step_rank,
                                 c.ssm_state_size, c.SsmValueSize());
  gufo::models::QwenScratchArena arena(c);
  std::vector<std::vector<float>> out;
  std::vector<float> logits(c.vocab_size);
  for (std::size_t p = 0; p < tokens.size(); ++p) {
    gufo::models::ForwardModel(tokens[p], static_cast<std::uint32_t>(p),
                               weights, kv, ssm, arena, logits);
    if (p + rows >= tokens.size())
      out.push_back(logits);
  }
  return out;
}

// --- GPU runs --------------------------------------------------------------

// Logits after the prompt pass and two decode steps with fixed tokens.
std::vector<std::vector<float>> GpuLogits(QwenGpuExecutor& e,
                                          std::span<const TokenId> tokens,
                                          std::size_t vocab) {
  const auto prompt = tokens.first(tokens.size() - 2);
  e.Reset();
  std::vector<std::vector<float>> out;
  const auto keep = [&] {
    const auto l = e.CopyLastLogits();
    out.emplace_back(l.begin(), l.begin() + std::min(vocab, l.size()));
  };
  (void)e.ForwardPromptBatch(prompt);
  keep();
  for (std::size_t i = prompt.size(); i < tokens.size(); ++i) {
    (void)e.ForwardToken(tokens[i], static_cast<std::uint32_t>(i));
    keep();
  }
  return out;
}

// The GPU change against the reference change, row by row.
// KL(p || q) of two logit rows' softmaxes.
double Kl(std::span<const float> p, std::span<const float> q) {
  const double mp = *std::ranges::max_element(p);
  const double mq = *std::ranges::max_element(q);
  double zp = 0, zq = 0;
  for (std::size_t v = 0; v < p.size(); ++v) {
    zp += std::exp(double{p[v]} - mp);
    zq += std::exp(double{q[v]} - mq);
  }
  double sum = 0;
  for (std::size_t v = 0; v < p.size(); ++v) {
    const double lp = double{p[v]} - mp - std::log(zp);
    const double lq = double{q[v]} - mq - std::log(zq);
    sum += std::exp(lp) * (lp - lq);
  }
  return sum;
}

// The GPU's change against the F32 reference's on every row. The GPU base
// (quantized activations) and the reference base disagree by a KL of their
// own; the adapted GPU must be as close to the adapted reference as the
// bases are, within 30 % of the adapter's own effect (a wrong sign or a
// doubled scale costs about 4x or 1x the effect), and point the same way
// once the effect is large. Rows below the judging floor are not judged; at
// least one row must be.
bool CompareChange(const std::string& what,
                   const std::vector<std::vector<float>>& gpu_base,
                   const std::vector<std::vector<float>>& gpu,
                   const std::vector<std::vector<float>>& ref_base,
                   const std::vector<std::vector<float>>& ref) {
  bool ok = gpu.size() == ref.size() && gpu.size() == gpu_base.size();
  std::size_t judged = 0;
  for (std::size_t row = 0; ok && row < gpu.size(); ++row) {
    const std::size_t n = std::min(gpu[row].size(), ref[row].size());
    double gr = 0, gg = 0, rr = 0, err = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double g = gpu[row][i] - gpu_base[row][i];
      const double r = ref[row][i] - ref_base[row][i];
      gr += g * r;
      gg += g * g;
      rr += r * r;
      err += (g - r) * (g - r);
    }
    const double cosine = gr / std::sqrt(std::max(gg * rr, 1e-300));
    const double relative = std::sqrt(err / std::max(rr, 1e-300));
    const auto span = [n](const std::vector<float>& v) {
      return std::span<const float>(v.data(), n);
    };
    const double kl_adapted = Kl(span(ref[row]), span(gpu[row]));
    const double kl_base = Kl(span(ref_base[row]), span(gpu_base[row]));
    const double kl_effect = Kl(span(ref[row]), span(ref_base[row]));
    // An effect below half the bases' own disagreement cannot be judged.
    const double floor = std::max(1e-5, 0.5 * kl_base);
    std::printf(
        "     %s row %zu: cos %.4f rel %.4f | KL adapted %.6f base "
        "%.6f effect %.6f gpu-effect %.6f%s\n",
        what.c_str(), row, cosine, relative, kl_adapted, kl_base, kl_effect,
        Kl(span(gpu[row]), span(gpu_base[row])),
        kl_effect < floor ? " (below the floor)" : "");
    if (kl_effect < floor)
      continue;
    ++judged;
    // The GPU's own change must exist and be of the reference's size (a
    // dropped adapter gives 0, a doubled scale about 4x); a wide band while
    // the effect is near the bases' disagreement.
    const double kl_gpu_effect = Kl(span(gpu[row]), span(gpu_base[row]));
    const bool strong = kl_effect >= 4 * (kl_base + 2e-5);
    const double lo = strong ? 0.5 : 0.2, hi = strong ? 2.0 : 5.0;
    // The scale: a strong change must lie nearer the merged-weight change at
    // s than at 2s or s/2 (projection in (0.75, 1.5)); the KL band admits a
    // doubled scale at its edge.
    const double beta = gr / std::max(rr, 1e-300);
    if (strong)
      std::printf("     %s row %zu: scale projection %.3f\n", what.c_str(), row,
                  beta);
    ok = kl_adapted <= kl_base + 0.3 * kl_effect + 2e-5 &&
         kl_gpu_effect >= lo * kl_effect && kl_gpu_effect <= hi * kl_effect &&
         (!strong || (cosine >= 0.9 && beta > 0.75 && beta < 1.5));
  }
  return ok && judged != 0;
}

struct Options {
  std::string model;
  std::string reference;
  std::string mtp;
  std::size_t prompt_tokens = 6;
  /// Trunk adapters aim at gain x 10% of W x: at 1 a single matrix of the
  /// 64 layers moves the logits less than the GPU and the F32 reference
  /// disagree on the base.
  /// 20: the FP16-prefill check needs the linear kinds' changes well above
  /// the FP16 and FP32 routes' disagreement (5.3e-3 of the logits).
  double trunk_gain = 20.0;
};

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto value = [&]() -> std::string {
      Require(i + 1 < argc, std::string(arg) + " needs a value");
      return argv[++i];
    };
    if (arg == "--model")
      o.model = value();
    else if (arg == "--reference")
      o.reference = value();
    else if (arg == "--mtp")
      o.mtp = value();
    else if (arg == "--trunk-gain")
      o.trunk_gain = std::stod(value());
    else if (arg == "--prompt-tokens")
      o.prompt_tokens = std::stoul(value());
    else
      throw std::invalid_argument("unknown option " + std::string(arg));
  }
  return o;
}

// Rank-8 random pair for `id`: B scaled so B A x is about `gain` x 10% of
// W x.
Pair MakePair(const QwenModelWeights& ref, const qwen::ModelConfig& c,
              const gufo::adapt::AdaptationSchema& schema, MatrixId id,
              std::uint32_t seed, double gain = 1.0) {
  const gufo::adapt::SchemaMatrix* m = nullptr;
  for (const auto& candidate : schema.matrices())
    if (candidate.id == id)
      m = &candidate;
  Require(m != nullptr, "the schema has no such matrix");
  Pair p{m->tensor, id, m->in, 8, m->out, {}, {}};
  auto copy = ref;
  const auto sample =
      DenseRows(*Ref(copy, id), p.in, 0, std::min<std::uint32_t>(p.out, 64));
  double sum = 0;
  for (float v : sample)
    sum += double{v} * v;
  const double rms_w = std::sqrt(sum / std::max<std::size_t>(sample.size(), 1));
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  const float a_scale = 1.0f / std::sqrt(static_cast<float>(p.in));
  const float b_scale =
      static_cast<float>(gain * 0.3 * std::sqrt(static_cast<double>(p.in)) *
                         rms_w / std::sqrt(static_cast<double>(p.rank)));
  p.a.resize(std::size_t{p.rank} * p.in);
  p.b.resize(std::size_t{p.out} * p.rank);
  for (auto& v : p.a)
    v = unit(rng) * a_scale;
  for (auto& v : p.b)
    v = unit(rng) * b_scale;
  (void)c;
  return p;
}

int Run(const Options& opt) {
  std::string error;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::cli::OpenModelArtifact(opt.model, &error);
  Require(reader != nullptr, "cannot open the model: " + error);
  std::shared_ptr<const gufo::core::GgufReader> ref_reader = reader;
  if (!opt.reference.empty()) {
    ref_reader = gufo::cli::OpenModelArtifact(opt.reference, &error);
    Require(ref_reader != nullptr, "cannot open the reference: " + error);
  }
  auto ref_weights = QwenModelWeights::LoadFromGguf(*ref_reader, &error);
  Require(ref_weights.has_value(), "reference weights: " + error);
  Require(!ref_weights->IsRotated() && !ref_weights->exl3_storage,
          "the reference must be an unrotated GGUF (--reference)");
  const auto& c = ref_weights->config;
  const auto schema = qwen::AdaptationSchemaFor(c);

  std::uint32_t full = 0;
  while (!qwen::IsFullAttentionLayer(c, full))
    ++full;
  const std::uint32_t linear = qwen::IsFullAttentionLayer(c, 0) ? 1 : 0;
  const std::uint32_t ffn = c.num_layers / 2;
  struct Kind {
    std::string name;
    MatrixId id;
  };
  const std::vector<Kind> kinds = {
      {"head", {MatrixRole::kOutputHead, kGlobalLayer}},
      {"attn_q", {MatrixRole::kAttnQ, static_cast<std::uint16_t>(full)}},
      {"attn_k", {MatrixRole::kAttnK, static_cast<std::uint16_t>(full)}},
      {"attn_v", {MatrixRole::kAttnV, static_cast<std::uint16_t>(full)}},
      {"attn_o", {MatrixRole::kAttnOut, static_cast<std::uint16_t>(full)}},
      {"ssm_qkv", {MatrixRole::kAttnQkv, static_cast<std::uint16_t>(linear)}},
      {"ssm_z", {MatrixRole::kAttnGate, static_cast<std::uint16_t>(linear)}},
      {"ssm_alpha",
       {MatrixRole::kSsmAlpha, static_cast<std::uint16_t>(linear)}},
      {"ssm_beta", {MatrixRole::kSsmBeta, static_cast<std::uint16_t>(linear)}},
      {"ssm_out", {MatrixRole::kSsmOut, static_cast<std::uint16_t>(linear)}},
      {"ffn_gate", {MatrixRole::kFfnGate, static_cast<std::uint16_t>(ffn)}},
      {"ffn_up", {MatrixRole::kFfnUp, static_cast<std::uint16_t>(ffn)}},
      {"ffn_down", {MatrixRole::kFfnDown, static_cast<std::uint16_t>(ffn)}},
  };
  std::vector<Pair> pairs;
  pairs.reserve(kinds.size() + 2);
  for (std::size_t k = 0; k < kinds.size(); ++k)
    pairs.push_back(
        MakePair(*ref_weights, c, *schema, kinds[k].id,
                 static_cast<std::uint32_t>(101 + 7 * k),
                 kinds[k].id.role == MatrixRole::kOutputHead ? 1.0
                 // The decay and write gates go through a softplus/sigmoid: 4x
                 // more to lift their effect above the bases' disagreement.
                 : kinds[k].id.role == MatrixRole::kSsmAlpha ||
                         kinds[k].id.role == MatrixRole::kSsmBeta
                     ? 4 * opt.trunk_gain
                     : opt.trunk_gain));
  // Stacking: X adapts ffn_up and attn_q, Y the same ffn_up and the head.
  const Pair stack_x_up =
      MakePair(*ref_weights, c, *schema, kinds[11].id, 901, opt.trunk_gain);
  const Pair stack_y_up =
      MakePair(*ref_weights, c, *schema, kinds[11].id, 903, opt.trunk_gain);

  char dir_template[] = "/tmp/qwen27b_lora_XXXXXX";
  Require(mkdtemp(dir_template) != nullptr, "mkdtemp");
  const std::filesystem::path dir = dir_template;
  std::vector<gufo::adapt::LoraSpec> specs;
  for (std::size_t k = 0; k < kinds.size(); ++k) {
    const auto path = dir / (kinds[k].name + ".gguf");
    WriteAdapter(path, {&pairs[k]});
    specs.push_back({kinds[k].name, path.string(), 1.0f});
  }
  WriteAdapter(dir / "stack_x.gguf", {&stack_x_up, &pairs[1]});
  WriteAdapter(dir / "stack_y.gguf", {&stack_y_up, &pairs[0]});
  specs.push_back({"stack_x", (dir / "stack_x.gguf").string(), 1.0f});
  specs.push_back({"stack_y", (dir / "stack_y.gguf").string(), 1.0f});

  auto model =
      gufo::hip::QwenGpuModel::CreateFromGguf(reader, &error, {}, {}, specs);
  Require(model != nullptr, "GPU model: " + error);
  const auto registry = model->Loras();
  Require(registry != nullptr, "the adapters did not load");
  const auto select = [&](std::vector<LoraChoice> choices) {
    return std::make_shared<const gufo::adapt::SessionLoras>(
        registry->Select(choices));
  };
  const std::uint32_t context =
      static_cast<std::uint32_t>(opt.prompt_tokens + 8);
  auto session = QwenGpuExecutor::Create(model, &error, context);
  Require(session != nullptr, "GPU session: " + error);

  // Prompt then two fixed decode tokens.
  std::vector<TokenId> tokens;
  std::mt19937 rng(17);
  for (std::size_t i = 0; i < opt.prompt_tokens + 2; ++i)
    tokens.push_back(static_cast<TokenId>(1000 + rng() % 50000));
  const std::size_t vocab = c.vocab_size;

  const auto gpu_base = GpuLogits(*session, tokens, vocab);
  const auto ref_base = ReferenceLogits(*ref_weights, {}, tokens, 3);
  {
    // Every merged-weight criterion is relative to this agreement.
    const std::size_t n = std::min(gpu_base[0].size(), ref_base[0].size());
    Expect(Kl(std::span<const float>(ref_base[0].data(), n),
              std::span<const float>(gpu_base[0].data(), n)) < 1e-3,
           "base prompt row: the GPU agrees with the reference (KL < 1e-3)");
  }

  // No-adapter path: configured then cleared is the never-configured session.
  {
    session->ConfigureLora(select({{"ffn_up", std::nullopt}}));
    (void)GpuLogits(*session, tokens, vocab);
    session->ConfigureLora(nullptr);
    Expect(GpuLogits(*session, tokens, vocab) == gpu_base,
           "ConfigureLora(nullptr) is bit-identical to the base session");
  }

  for (std::size_t k = 0; k < kinds.size(); ++k) {
    session->ConfigureLora(select({{kinds[k].name, std::nullopt}}));
    const auto gpu = GpuLogits(*session, tokens, vocab);
    std::vector<Merged> merged;
    Merge(*ref_weights, merged, pairs[k], 1.0f);
    const auto ref = ReferenceLogits(*ref_weights, merged, tokens, 3);
    Expect(CompareChange(kinds[k].name, gpu_base, gpu, ref_base, ref),
           "target " + kinds[k].name + " matches the merged weight");
  }

  // The FP16 prefill (UseQwen27bFp16Prefill: one chunk of 1024+ rows) keeps
  // its route with adapters: each kind's change there against its change
  // over the same tokens in two FP32 chunks. Only where the session's
  // prompt batch reaches it.
  {
    constexpr std::size_t kLong = 1100;
    auto wide = QwenGpuExecutor::Create(model, &error, kLong + 8);
    Require(wide != nullptr, "GPU session: " + error);
    if (wide->GetMaxPromptBatch() < kLong || !wide->UsesFp16Prefill(kLong)) {
      std::cout << "skip the FP16 prefill check (this model's " << kLong
                << "-row chunk does not take the FP16 route)\n";
    } else {
      std::vector<TokenId> long_tokens;
      std::mt19937 long_rng(23);
      for (std::size_t i = 0; i < kLong; ++i)
        long_tokens.push_back(static_cast<TokenId>(1000 + long_rng() % 50000));
      const auto last = [&](bool one_chunk) {
        wide->Reset();
        const std::span<const TokenId> all(long_tokens);
        if (one_chunk) {
          (void)wide->ForwardPromptBatch(all);
        } else {
          const std::size_t half = kLong / 2;
          (void)wide->ForwardPromptBatch(all.first(half), 0, false);
          (void)wide->ForwardPromptBatch(all.subspan(half),
                                         static_cast<std::uint32_t>(half));
        }
        const auto l = wide->CopyLastLogits();
        return std::vector<float>(l.begin(),
                                  l.begin() + std::min(vocab, l.size()));
      };
      wide->ConfigureLora(nullptr);
      const auto base_half = last(true);
      const auto base_f32 = last(false);
      // The routes' own disagreement, in the measure of the effect below.
      double apart = 0, base_norm = 0;
      for (std::size_t v = 0; v < base_half.size(); ++v) {
        const double d = double{base_half[v]} - base_f32[v];
        apart += d * d;
        base_norm += double{base_f32[v]} * base_f32[v];
      }
      const double disagreement =
          std::sqrt(apart / std::max(base_norm, 1e-300));
      std::printf("     FP16 prefill vs FP32 bases: disagreement %.2e\n",
                  disagreement);
      for (std::size_t k = 0; k < kinds.size(); ++k) {
        wide->ConfigureLora(select({{kinds[k].name, std::nullopt}}));
        const auto adapted_half = last(true);
        const auto adapted_f32 = last(false);
        double hr = 0, hh = 0, rr = 0, bb = 0;
        for (std::size_t v = 0; v < base_half.size(); ++v) {
          const double h = double{adapted_half[v]} - base_half[v];
          const double r = double{adapted_f32[v]} - base_f32[v];
          hr += h * r;
          hh += h * h;
          rr += r * r;
          bb += double{base_f32[v]} * base_f32[v];
        }
        const double effect = std::sqrt(rr / std::max(bb, 1e-300));
        const double cosine = hr / std::sqrt(std::max(hh * rr, 1e-300));
        const double beta = hr / std::max(rr, 1e-300);
        std::printf(
            "     %s FP16 prefill vs FP32: effect %.2e cos %.4f "
            "projection %.3f\n",
            kinds[k].name.c_str(), effect, cosine, beta);
        // Every kind's FP16 route must change the logits at all: a hook the
        // FP16 route skips leaves them bit-identical.
        Expect(rr == 0 || hh > 0,
               "FP16 prefill applies the adapter: " + kinds[k].name);
        // A change not well above the routes' own disagreement D takes its
        // direction from their nonlinear difference (small changes also
        // show projections below 1, cause not established): the noise in
        // the change is about D (at
        // --trunk-gain 5 attn_q, attn_o, ffn_* with effect 6-9e-3 gave cos
        // 0.68-0.87; at 20, effect 2-7e-2, cos 0.97-0.997 and projection
        // 0.91-1.03), and cos >= 0.9 needs about 2.1 D. The saturating
        // attn_k and DeltaNet gates (3.5e-3 to 7.8e-3 at gain 5, 5.5e-3 to
        // 1.2e-2 at 20, cos 0.10-0.88) are never judged on direction: a
        // more accurate FP16 route (smaller D) must not fail them.
        const bool steady = kinds[k].name != "attn_k" &&
                            kinds[k].name != "ssm_alpha" &&
                            kinds[k].name != "ssm_beta";
        if (!steady || effect < std::max(1e-3, 3 * disagreement)) {
          // The linear kinds must clear it at the test's gain, so the
          // check never empties.
          if (steady)
            Expect(false, "FP16 prefill: " + kinds[k].name +
                              "'s change stands above the routes' "
                              "disagreement (raise --trunk-gain)");
          continue;
        }
        Expect(cosine >= 0.9 && beta > 0.75 && beta < 1.5,
               "FP16 prefill change matches FP32: " + kinds[k].name);
      }
      wide->ConfigureLora(nullptr);
    }
  }

  {
    session->ConfigureLora(select({{"stack_x", 1.0f}, {"stack_y", 0.5f}}));
    const auto gpu = GpuLogits(*session, tokens, vocab);
    std::vector<Merged> merged;
    Merge(*ref_weights, merged, stack_x_up, 1.0f);
    Merge(*ref_weights, merged, pairs[1], 1.0f);
    Merge(*ref_weights, merged, stack_y_up, 0.5f);
    Merge(*ref_weights, merged, pairs[0], 0.5f);
    const auto ref = ReferenceLogits(*ref_weights, merged, tokens, 3);
    Expect(CompareChange("stack", gpu_base, gpu, ref_base, ref),
           "stacked adapters match both merged");
  }

  // Mixed batches: the unadapted row is bit-identical whatever its peer runs.
  {
    auto plain = QwenGpuExecutor::Create(model, &error, context);
    auto peer = QwenGpuExecutor::Create(model, &error, context);
    Require(plain && peer, "batch sessions: " + error);
    const auto prompt =
        std::span<const TokenId>(tokens).first(opt.prompt_tokens);
    const auto pos = static_cast<std::uint32_t>(opt.prompt_tokens);
    const auto decode = [&](const std::string& adapter) {
      peer->ConfigureLora(adapter.empty() ? nullptr
                                          : select({{adapter, std::nullopt}}));
      for (auto* e : {plain.get(), peer.get()}) {
        e->Reset();
        (void)e->ForwardPromptBatch(prompt);
      }
      const std::array<gufo::hip::QwenGpuBatchItem, 2> items = {{
          {plain.get(), tokens[pos], pos},
          {peer.get(), tokens[pos], pos},
      }};
      (void)QwenGpuExecutor::ForwardTokenBatch(items);
      const auto l = plain->CopyLastLogits();
      return std::vector<float>(l.begin(), l.end());
    };
    const auto verify = [&](const std::string& adapter) {
      peer->ConfigureLora(adapter.empty() ? nullptr
                                          : select({{adapter, std::nullopt}}));
      for (auto* e : {plain.get(), peer.get()}) {
        e->Reset();
        (void)e->ForwardPromptBatch(prompt);
      }
      const auto chunk = std::span<const TokenId>(tokens).subspan(pos, 2);
      const std::array<gufo::hip::QwenGpuVerificationItem, 2> items = {{
          {plain.get(), chunk, pos, true},
          {peer.get(), chunk, pos, true},
      }};
      const auto predictions = QwenGpuExecutor::ForwardVerificationBatch(items);
      const auto l = plain->GetVerificationLogits();
      return std::make_pair(predictions.front(),
                            std::vector<float>(l.begin(), l.end()));
    };
    const auto decode_base = decode("");
    const auto verify_base = verify("");
    for (const char* adapter : {"ffn_down", "head", "attn_q", "ssm_out"}) {
      Expect(decode(adapter) == decode_base,
             std::string("decode batch with a ") + adapter +
                 " peer leaves the unadapted row bit-identical");
      Expect(verify(adapter) == verify_base,
             std::string("verification batch with a ") + adapter +
                 " peer leaves the unadapted row bit-identical");
    }
  }

  // The MTP draft head takes the target session's head delta.
  // (The MTP head refuses a rotated target head: nothing to check there.)
  if (!opt.mtp.empty() && model->GetWeights().head_in_rotation != nullptr)
    std::cout << "SKIP --mtp: the model's head is rotated; MTP refuses it\n";
  else if (!opt.mtp.empty()) {
    auto mtp_reader = gufo::cli::OpenModelArtifact(opt.mtp, &error);
    Require(mtp_reader != nullptr, "cannot open the MTP head: " + error);
    auto mtp_model = gufo::hip::QwenMtpGpuModel::Create(
        std::shared_ptr<const gufo::core::GgufReader>(std::move(mtp_reader)),
        model, &error);
    Require(mtp_model != nullptr, "MTP model: " + error);
    auto mtp = gufo::hip::QwenMtpGpuExecutor::Create(mtp_model, 16, &error);
    Require(mtp != nullptr, "MTP executor: " + error);
    std::vector<float> hidden(c.hidden_size);
    for (std::size_t i = 0; i < hidden.size(); ++i)
      hidden[i] = 0.05F * std::sin(0.37F * static_cast<float>(i));
    const auto step = [&] {
      mtp->Reset();
      (void)mtp->ForwardTargetHidden(tokens[0], hidden, 0);
      const auto l = mtp->CopyLastLogits();
      const auto h = mtp->CopyLastHidden();
      return std::make_pair(std::vector<float>(l.begin(), l.end()),
                            std::vector<float>(h.begin(), h.end()));
    };
    session->ConfigureLora(select({{"head", std::nullopt}}));
    const auto [base_logits, x] = step();
    mtp->SetHeadDelta(
        [&](const float* rows, float* logits, std::uint32_t n,
            hipStream_t stream) {
          session->AddDraftHeadLora(rows, logits, n, stream);
        },
        [&] { return session->AdaptsHead(); });
    const auto adapted = step().first;
    const Pair& head = pairs[0];
    std::vector<double> ax(head.rank);
    for (std::uint32_t r = 0; r < head.rank; ++r)
      for (std::uint32_t i = 0; i < head.in; ++i)
        ax[r] += double{head.a[std::size_t{r} * head.in + i]} * x[i];
    double err = 0, norm = 0;
    for (std::uint32_t o = 0; o < head.out; ++o) {
      double want = 0;
      for (std::uint32_t r = 0; r < head.rank; ++r)
        want += double{head.b[std::size_t{o} * head.rank + r]} * ax[r];
      const double got = double{adapted[o]} - base_logits[o];
      err += (got - want) * (got - want);
      norm += want * want;
    }
    std::printf("     mtp head delta: rel %.5f\n",
                std::sqrt(err / std::max(norm, 1e-300)));
    Expect(norm > 0 && err <= 1e-4 * norm,
           "the MTP draft head takes the session's head delta");
    session->ConfigureLora(nullptr);
    Expect(step().first == base_logits,
           "the MTP draft head without a head adapter keeps its logits");
  }

  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::cout << (failures == 0 ? "PASS" : "FAIL") << " qwen27b_lora_model_test ("
            << failures << " failure(s))\n";
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto opt = Parse(argc, argv);
    if (opt.model.empty()) {
      std::cerr << "usage: qwen27b_lora_model_test --model MODEL "
                   "[--reference GGUF] [--prompt-tokens N]\n";
      return 77;
    }
    return Run(opt);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
