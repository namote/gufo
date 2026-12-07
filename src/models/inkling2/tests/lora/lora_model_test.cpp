// Per-session LoRA on a real Inkling 2 Mini GGUF (GPU), with synthetic random
// adapters written as llama.cpp LoRA GGUFs:
//   - one adapter per hooked target kind (head; attention q, k, v, gate and
//     output on the coda's window and global layers; the routed experts' fused
//     gate|up and down): the logit change of an adapted session (prompt pass,
//     two decode steps and a two-row verification) against the change a
//     merged-weight engine gives (W + s B A written into a copy of the model
//     file, --scratch; BF16, F32 and Q8_0 tensors), so quantisation common
//     to both cancels;
//   - stacking two adapters (one at scale 0.5, both on one matrix) against
//     both merged;
//   - mixed batches: an unadapted session batched with an adapted one
//     (DecodeBatch and VerifyBatch) bit-identical to the same session batched
//     with an unadapted peer;
//   - the no-adapter path: a session after ConfigureLora(nullptr)
//     bit-identical to one never configured;
//   - with --dspark: greedy speculative decoding of a head-adapted session
//     equals its plain greedy decoding (acceptance printed).
// Build: cmake --build --preset gpu-test --target inkling2_lora_model_test
// Run:   inkling2_lora_model_test --model GGUF --scratch DIR [--dspark GGUF]
//          [--prompt-tokens N]
// The scratch copy is the size of the model; each kind reloads an engine.
// Exit 0 on success, 1 on a mismatch, 77 (skip) without a model or when a
// check cannot run on it (an unmergeable tensor type, no batching).
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/models/inkling2/adaptation.hpp"
#include "src/models/inkling2/engine.hpp"

namespace {

namespace ink = gufo::models::inkling2;
using gufo::adapt::LoraChoice;
using gufo::adapt::MatrixRole;
using gufo::core::GgmlType;
using ink::Engine;
using ink::Session;

int failures = 0;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
  if (!ok)
    ++failures;
}

// --- synthetic adapters ----------------------------------------------------

struct Pair {
  std::string base;  ///< the model tensor
  std::uint32_t in, rank, out, experts;
  std::vector<float> a;  ///< [max(experts, 1)][rank][in]
  std::vector<float> b;  ///< [max(experts, 1)][out][rank]
};

// llama.cpp LoRA GGUF: F32 <base>.lora_a ne [in, rank(, experts)] and
// <base>.lora_b ne [rank, out(, experts)], no alpha (scale 1).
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
      {"general.architecture", ink::kLoraArchitecture},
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
      pod(std::uint32_t{p->experts != 0 ? 3U : 2U});
      pod(static_cast<std::uint64_t>(is_a ? p->in : p->rank));
      pod(static_cast<std::uint64_t>(is_a ? p->rank : p->out));
      if (p->experts != 0)
        pod(static_cast<std::uint64_t>(p->experts));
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
  std::ofstream f(path, std::ios::binary);
  f.write(out.data(), static_cast<std::streamsize>(out.size()));
  Require(static_cast<bool>(f), "cannot write " + path.string());
}

// --- tensor rows (BF16, F32, Q8_0) ------------------------------------------

bool Mergeable(GgmlType t) {
  return t == GgmlType::kBF16 || t == GgmlType::kF32 || t == GgmlType::kQ8_0;
}

std::size_t RowBytes(GgmlType t, std::size_t cols) {
  switch (t) {
    case GgmlType::kBF16:
      return cols * 2;
    case GgmlType::kF32:
      return cols * 4;
    case GgmlType::kQ8_0:
      return cols / 32 * 34;
    default:
      throw std::runtime_error("unmergeable tensor type");
  }
}

void DecodeRow(GgmlType t, const std::uint8_t* src, float* dst,
               std::size_t cols) {
  if (t == GgmlType::kF32) {
    std::memcpy(dst, src, cols * 4);
  } else if (t == GgmlType::kBF16) {
    for (std::size_t i = 0; i < cols; ++i) {
      std::uint16_t v;
      std::memcpy(&v, src + 2 * i, 2);
      dst[i] = gufo::quant::Bf16ToFloat(v);
    }
  } else {
    gufo::quant::DequantizeQ8_0(src, dst, cols);
  }
}

void EncodeRow(GgmlType t, const float* src, std::uint8_t* dst,
               std::size_t cols) {
  if (t == GgmlType::kF32) {
    std::memcpy(dst, src, cols * 4);
  } else if (t == GgmlType::kBF16) {
    for (std::size_t i = 0; i < cols; ++i) {
      const std::uint16_t v = gufo::quant::FloatToBf16Rne(src[i]);
      std::memcpy(dst + 2 * i, &v, 2);
    }
  } else {
    for (std::size_t b = 0; b < cols / 32; ++b)
      gufo::quant::EncodeQ8_0BlockRef(src + b * 32, dst + b * 34);
  }
}

const gufo::core::GgufTensorInfo& Tensor(const gufo::core::GgufReader& r,
                                         const std::string& name) {
  const auto* t = r.FindTensor(name);
  Require(t != nullptr, "no tensor " + name);
  return *t;
}

/// Rank-8 (experts: rank 4) random pair for `m`: B scaled so B A x is about
/// 10% of W x on the sampled rows.
Pair MakePair(const gufo::core::GgufReader& reader,
              const gufo::adapt::SchemaMatrix& m, std::uint32_t seed) {
  Pair p{m.tensor, m.in, m.experts != 0 ? 4U : 8U, m.out, m.experts, {}, {}};
  const auto& t = Tensor(reader, m.tensor);
  std::vector<float> row(m.in);
  double sum = 0;
  const std::size_t rb = RowBytes(t.type, m.in);
  const std::uint32_t rows = std::min<std::uint32_t>(m.out, 64);
  for (std::uint32_t r = 0; r < rows; ++r) {
    DecodeRow(t.type, static_cast<const std::uint8_t*>(t.data) + r * rb,
              row.data(), m.in);
    for (float v : row)
      sum += double{v} * v;
  }
  const double rms_w = std::sqrt(sum / (double{rows} * m.in));
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  const float a_scale = 1.0f / std::sqrt(static_cast<float>(p.in));
  const float b_scale = static_cast<float>(0.3 * std::sqrt(double{p.in}) *
                                           rms_w / std::sqrt(double{p.rank}));
  const std::size_t e = std::max<std::uint32_t>(p.experts, 1);
  p.a.resize(e * p.rank * p.in);
  p.b.resize(e * p.out * p.rank);
  for (auto& v : p.a)
    v = unit(rng) * a_scale;
  for (auto& v : p.b)
    v = unit(rng) * b_scale;
  return p;
}

/// The scratch copy of the model: merged tensors are written into it and
/// restored after each reference.
class MergedCopy {
public:
  MergedCopy(const std::filesystem::path& model,
             const std::filesystem::path& dir, const gufo::core::GgufReader& r)
      : path_(dir / "inkling2_lora_merged.gguf"), reader_(r) {
    std::filesystem::copy_file(
        model, path_, std::filesystem::copy_options::overwrite_existing);
    base_ = static_cast<const std::uint8_t*>(r.GetMappedRegions()[0].data);
  }
  ~MergedCopy() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  /// Writes W + sum scale * B A of `pairs` into the copy.
  void Merge(const std::vector<std::pair<const Pair*, float>>& pairs) {
    for (const auto& [p, scale] : pairs) {
      const auto& t = Tensor(reader_, p->base);
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      const std::size_t rb = RowBytes(t.type, p->in);
      const std::size_t e_count = std::max<std::uint32_t>(p->experts, 1);
      auto [it, fresh] = saved_.try_emplace(
          p->base, std::vector<std::uint8_t>(src, src + t.size_bytes));
      std::vector<std::uint8_t> bytes =
          merged_.count(p->base) ? merged_[p->base] : it->second;
      std::vector<float> w(p->in), ar(p->rank);
      for (std::size_t e = 0; e < e_count; ++e) {
        const float* a = p->a.data() + e * p->rank * p->in;
        const float* b = p->b.data() + e * p->out * p->rank;
        for (std::uint32_t o = 0; o < p->out; ++o) {
          std::uint8_t* row = bytes.data() + (e * p->out + o) * rb;
          DecodeRow(t.type, row, w.data(), p->in);
          for (std::uint32_t i = 0; i < p->in; ++i) {
            double d = 0;
            for (std::uint32_t r = 0; r < p->rank; ++r)
              d += double{b[std::size_t{o} * p->rank + r]} *
                   a[std::size_t{r} * p->in + i];
            w[i] = static_cast<float>(w[i] + scale * d);
          }
          EncodeRow(t.type, w.data(), row, p->in);
        }
      }
      merged_[p->base] = bytes;
      Write(t, bytes);
    }
  }
  /// The copy's original bytes again.
  void Restore() {
    for (const auto& [name, bytes] : saved_)
      Write(Tensor(reader_, name), bytes);
    merged_.clear();
  }
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  void Write(const gufo::core::GgufTensorInfo& t,
             const std::vector<std::uint8_t>& bytes) {
    std::fstream f(path_, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(static_cast<std::streamoff>(
        static_cast<const std::uint8_t*>(t.data) - base_));
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(f), "cannot write the merged copy");
  }
  std::filesystem::path path_;
  const gufo::core::GgufReader& reader_;
  const std::uint8_t* base_ = nullptr;
  std::map<std::string, std::vector<std::uint8_t>> saved_;
  std::map<std::string, std::vector<std::uint8_t>> merged_;
};

// --- runs --------------------------------------------------------------------

constexpr std::uint32_t kContext = 4096;

std::shared_ptr<const gufo::core::GgufReader> Open(
    const std::filesystem::path& path) {
  std::string error;
  gufo::core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::shared_ptr<const gufo::core::GgufReader> r =
      gufo::core::GgufReader::OpenFile(path, &error, open);
  Require(r != nullptr, "open " + path.string() + ": " + error);
  return r;
}

/// Logit rows of one session: the prompt pass, two decode steps, and the
/// two rows of a verification of the next two tokens.
std::vector<std::vector<float>> Logits(Engine& e, Session& s,
                                       const std::vector<std::int32_t>& t,
                                       std::size_t prompt) {
  e.Reset(s);
  std::vector<std::vector<float>> out;
  e.Forward(s, std::span(t).first(prompt));
  out.push_back(s.logits());
  for (std::size_t i = 0; i < 2; ++i) {
    e.Decode(s, t[prompt + i]);
    out.push_back(s.logits());
  }
  std::span<const float> rows;
  auto verification = e.Verify(s, std::span(t).subspan(prompt + 2, 2), &rows);
  const std::size_t V = e.config().n_vocab_text;
  out.emplace_back(rows.begin(), rows.begin() + V);
  out.emplace_back(rows.begin() + V, rows.begin() + 2 * V);
  e.CommitVerify(verification, s, 2, rows);
  return out;
}

/// Cosine of two rows' changes against `base`.
double ChangeCosine(const std::vector<float>& base, const std::vector<float>& x,
                    const std::vector<float>& y) {
  double dot = 0, xx = 0, yy = 0;
  for (std::size_t i = 0; i < base.size(); ++i) {
    const double a = double{x[i]} - base[i];
    const double b = double{y[i]} - base[i];
    dot += a * b;
    xx += a * a;
    yy += b * b;
  }
  return dot / std::sqrt(std::max(xx * yy, 1e-300));
}

/// `nudged`: the same adapter at scale 1.01. A row whose change turns by
/// more than that 1 % nudge (cosine below 0.99) is chaotic: top-8 routing
/// near-ties downstream of an early layer flip whole experts on a ~1 %
/// difference, and the merged reference's BF16/Q8_0 rounding of W + BA is
/// that large. Such rows are printed, not judged; at least one row must be.
bool CompareChange(const std::string& what,
                   const std::vector<std::vector<float>>& base,
                   const std::vector<std::vector<float>>& gpu,
                   const std::vector<std::vector<float>>& ref,
                   const std::vector<std::vector<float>>& nudged) {
  bool ok = true;
  std::size_t judged = 0;
  for (std::size_t row = 0; row < base.size(); ++row) {
    double dot = 0, gg = 0, rr = 0, err = 0;
    for (std::size_t i = 0; i < base[row].size(); ++i) {
      const double g = double{gpu[row][i]} - base[row][i];
      const double r = double{ref[row][i]} - base[row][i];
      dot += g * r;
      gg += g * g;
      rr += r * r;
      err += (g - r) * (g - r);
    }
    const double cosine = dot / std::sqrt(std::max(gg * rr, 1e-300));
    const double relative = std::sqrt(err / std::max(rr, 1e-300));
    const double effect = std::sqrt(rr / base[row].size());
    const double stable = ChangeCosine(base[row], gpu[row], nudged[row]);
    std::printf(
        "     %s row %zu: effect %.4f cos %.4f rel %.4f | 1%% nudge "
        "cos %.4f%s\n",
        what.c_str(), row, effect, cosine, relative, stable,
        stable < 0.99 ? " (chaotic, not judged)" : "");
    if (stable < 0.99)
      continue;
    ++judged;
    // An adapter with no visible effect checks nothing.
    ok = ok && effect > 1e-3 && cosine >= 0.95 && relative <= 0.35;
  }
  return ok && judged != 0;
}

struct Options {
  std::string model;
  std::string scratch;
  std::string dspark;
  std::size_t prompt_tokens = 300;
};

int Run(const Options& opt) {
  int skipped = 0;  // checks this model cannot run
  const auto reader = Open(opt.model);
  std::string error;
  auto probe = Engine::Create(reader, kContext, &error);
  Require(probe != nullptr, "engine: " + error);
  // A copy: the probe engine (and its config) is released next.
  const auto c = probe->config();
  probe.reset();
  const auto schema = ink::AdaptationSchemaFor(c);
  struct Kind {
    std::string name;
    std::string tensor;
  };
  // The coda (layers 18-23, visited once, after the loop): window layers
  // 21 and 22 (the F32 window-input route of an adapted k/v) and the global
  // layer 23. Earlier targets feed the 24 routed visits that follow them,
  // whose top-8 near-ties turn the merged copy's rounding of W + BA into
  // whole-expert flips (a 1 % nudge of an adapter on layer 0 or 2 already
  // turns its change by cos -0.9); the hooks are the same code on every
  // layer of a kind.
  const std::vector<Kind> all = {
      {"head", "output.weight"},
      {"attn_q", "blk.23.attn_q.weight"},
      {"attn_k", "blk.22.attn_k.weight"},
      {"attn_v", "blk.23.attn_v.weight"},
      {"attn_gate", "blk.22.attn_gate.weight"},
      {"attn_o", "blk.21.attn_output.weight"},
      {"exp_gate_up", "blk.21.ffn_gate_up_exps.weight"},
      {"exp_down", "blk.20.ffn_down_exps.weight"},
  };
  std::vector<Kind> kinds;
  std::vector<Pair> pairs;
  for (std::size_t k = 0; k < all.size(); ++k) {
    const auto* m = schema->FindTensor(all[k].tensor);
    Require(m != nullptr, "schema lacks " + all[k].tensor);
    const auto type = Tensor(*reader, all[k].tensor).type;
    if (!Mergeable(type)) {
      ++skipped;
      std::printf(
          "  SKIP %s: %s is not BF16, F32 or Q8_0 (no merged "
          "reference)\n",
          all[k].name.c_str(), all[k].tensor.c_str());
      continue;
    }
    kinds.push_back(all[k]);
    pairs.push_back(
        MakePair(*reader, *m, static_cast<std::uint32_t>(101 + 7 * k)));
  }
  Require(!kinds.empty(), "no mergeable target");

  char dir_template[] = "/tmp/inkling2_lora_XXXXXX";
  Require(mkdtemp(dir_template) != nullptr, "mkdtemp");
  const std::filesystem::path dir = dir_template;
  std::vector<gufo::adapt::LoraSpec> specs;
  for (std::size_t k = 0; k < kinds.size(); ++k) {
    const auto path = dir / (kinds[k].name + ".gguf");
    WriteAdapter(path, {&pairs[k]});
    specs.push_back({kinds[k].name, path.string(), 1.0f});
  }
  // Stacking: X adapts the first and last kinds, Y the last kind again (a
  // second pair on one matrix) at scale 0.5.
  const auto* last = schema->FindTensor(kinds.back().tensor);
  const Pair stack_y_last = MakePair(*reader, *last, 903);
  WriteAdapter(dir / "stack_x.gguf", {&pairs.front(), &pairs.back()});
  WriteAdapter(dir / "stack_y.gguf", {&stack_y_last});
  specs.push_back({"stack_x", (dir / "stack_x.gguf").string(), 1.0f});
  specs.push_back({"stack_y", (dir / "stack_y.gguf").string(), 1.0f});

  auto engine = Engine::Create(reader, kContext, &error);
  Require(engine != nullptr, "engine: " + error);
  if (!opt.dspark.empty())
    Require(engine->AttachDrafter(opt.dspark, &error), "dspark: " + error);
  Require(engine->AttachLoras(specs, &error), "adapters: " + error);
  const auto registry = engine->loras();
  Require(registry != nullptr, "the adapters did not load");
  const auto select = [&](std::vector<LoraChoice> choices) {
    return std::make_shared<const gufo::adapt::SessionLoras>(
        registry->Select(choices));
  };
  std::vector<std::int32_t> tokens;
  std::mt19937 rng(17);
  for (std::size_t i = 0; i < opt.prompt_tokens + 4; ++i)
    tokens.push_back(static_cast<std::int32_t>(1000 + rng() % 50000));
  const std::size_t prompt = opt.prompt_tokens;
  auto session = engine->NewSession();
  const auto base = Logits(*engine, *session, tokens, prompt);

  // No-adapter path.
  {
    engine->ConfigureLora(*session,
                          select({{kinds.front().name, std::nullopt}}));
    (void)Logits(*engine, *session, tokens, prompt);
    engine->ConfigureLora(*session, nullptr);
    Expect(Logits(*engine, *session, tokens, prompt) == base,
           "ConfigureLora(nullptr) is bit-identical to the base session");
  }

  // Every target kind, and the stack, against the merged copy.
  std::vector<std::vector<std::vector<float>>> adapted(kinds.size()),
      nudged(kinds.size());
  for (std::size_t k = 0; k < kinds.size(); ++k) {
    engine->ConfigureLora(*session, select({{kinds[k].name, std::nullopt}}));
    adapted[k] = Logits(*engine, *session, tokens, prompt);
    engine->ConfigureLora(*session, select({{kinds[k].name, 1.01f}}));
    nudged[k] = Logits(*engine, *session, tokens, prompt);
  }
  engine->ConfigureLora(*session,
                        select({{"stack_x", 1.0f}, {"stack_y", 0.5f}}));
  const auto stacked = Logits(*engine, *session, tokens, prompt);
  engine->ConfigureLora(*session,
                        select({{"stack_x", 1.01f}, {"stack_y", 0.505f}}));
  const auto stacked_nudged = Logits(*engine, *session, tokens, prompt);
  engine->ConfigureLora(*session, nullptr);

  // Mixed batches: the unadapted row keeps its bits whatever its peer runs,
  // while the peer's own rows change.
  if (!engine->batch_capable()) {
    std::printf("  SKIP mixed batches: this engine does not batch\n");
    ++skipped;
  } else {
    auto plain = engine->NewSession();
    auto peer = engine->NewSession();
    const auto step = [&](const std::string& adapter) {
      engine->ConfigureLora(
          *peer, adapter.empty() ? nullptr : select({{adapter, std::nullopt}}));
      std::vector<std::vector<float>> out, own;
      for (Session* s : {plain.get(), peer.get()}) {
        engine->Reset(*s);
        engine->Forward(*s, std::span(tokens).first(prompt));
      }
      Session* both[2] = {plain.get(), peer.get()};
      const std::int32_t next[2] = {tokens[prompt], tokens[prompt]};
      engine->DecodeBatch(both, next);
      out.push_back(plain->logits());
      own.push_back(peer->logits());
      const std::size_t counts[2] = {2, 2};
      const std::int32_t rows[4] = {tokens[prompt + 1], tokens[prompt + 2],
                                    tokens[prompt + 1], tokens[prompt + 2]};
      std::span<const float> logits;
      auto verification =
          engine->VerifyBatch(both, counts, rows, &logits, nullptr);
      const std::size_t V = c.n_vocab_text;
      out.emplace_back(logits.begin(), logits.begin() + 2 * V);
      own.emplace_back(logits.begin() + 2 * V, logits.begin() + 4 * V);
      return std::pair(out, own);
    };
    const auto [unadapted, peer_plain] = step("");
    for (const auto& k : kinds) {
      const auto [rows, peer_rows] = step(k.name);
      Expect(rows == unadapted,
             "decode and verification batches with a " + k.name +
                 " peer leave the unadapted rows bit-identical");
      Expect(peer_rows[0] != peer_plain[0] && peer_rows[1] != peer_plain[1],
             "the " + k.name + " peer's own batched rows are adapted");
    }
  }

  // DSpark: the drafter's proposals for a head-adapted session read its
  // head delta; speculative greedy output equals plain greedy output.
  // (Acceptance is printed, not checked: verification hides a missing delta.)
  if (!opt.dspark.empty() && kinds.front().name != "head") {
    std::printf("  SKIP dspark: the head is not mergeable\n");
    ++skipped;
  }
  if (!opt.dspark.empty() && kinds.front().name == "head") {
    const auto greedy = [&](bool speculative, int* accepted, int* proposed) {
      auto s = engine->NewSession();
      engine->ConfigureLora(*s, select({{"head", std::nullopt}}));
      engine->Forward(*s, std::span(tokens).first(prompt));
      const auto argmax = [](std::span<const float> l) {
        return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) -
                                         l.begin());
      };
      std::vector<std::int32_t> out{argmax(s->logits())};
      while (out.size() < 32) {
        if (!speculative || !engine->DraftReady(*s)) {
          engine->Decode(*s, out.back());
          out.push_back(argmax(s->logits()));
          continue;
        }
        std::int32_t drafts[Engine::kMaxVerifyRows];
        const int n = engine->Propose(*s, out.back(), 7, drafts);
        std::vector<std::int32_t> rows{out.back()};
        rows.insert(rows.end(), drafts, drafts + n);
        std::span<const float> logits;
        auto verification = engine->Verify(*s, rows, &logits);
        const std::size_t V = c.n_vocab_text;
        std::size_t keep = 0;
        while (keep < rows.size()) {
          const auto t = argmax(logits.subspan(keep * V, V));
          out.push_back(t);
          ++keep;
          if (keep >= rows.size() || rows[keep] != t)
            break;
        }
        *proposed += n;
        *accepted += static_cast<int>(keep) - 1;
        engine->CommitVerify(verification, *s, keep, logits);
      }
      out.resize(32);
      return out;
    };
    int accepted = 0, proposed = 0, unused = 0;
    const auto plain = greedy(false, &unused, &unused);
    const auto spec = greedy(true, &accepted, &proposed);
    std::printf("     dspark with a head adapter: %d of %d drafts accepted\n",
                accepted, proposed);
    Expect(spec == plain,
           "DSpark greedy decoding of a head-adapted session "
           "equals its plain greedy decoding");
  }
  engine.reset();

  // The merged references.
  MergedCopy copy(opt.model, opt.scratch, *reader);
  const auto reference =
      [&](const std::vector<std::pair<const Pair*, float>>& merge) {
        copy.Merge(merge);
        auto merged = Engine::Create(Open(copy.path()), kContext, &error);
        Require(merged != nullptr, "merged engine: " + error);
        auto s = merged->NewSession();
        auto out = Logits(*merged, *s, tokens, prompt);
        copy.Restore();
        return out;
      };
  for (std::size_t k = 0; k < kinds.size(); ++k)
    Expect(CompareChange(kinds[k].name, base, adapted[k],
                         reference({{&pairs[k], 1.0f}}), nudged[k]),
           "target " + kinds[k].name + " matches the merged weight");
  Expect(CompareChange("stack", base, stacked,
                       reference({{&pairs.front(), 1.0f},
                                  {&pairs.back(), 1.0f},
                                  {&stack_y_last, 0.5f}}),
                       stacked_nudged),
         "stacked adapters match both merged");

  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  // A skipped hook kind is not a pass: report it as a skip (77).
  std::cout << (failures != 0  ? "FAIL"
                : skipped != 0 ? "SKIP"
                               : "PASS")
            << " inkling2_lora_model_test (" << failures << " failure(s), "
            << skipped << " skipped check(s))\n";
  return failures != 0 ? 1 : skipped != 0 ? 77 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto value = [&]() -> std::string {
      Require(i + 1 < argc, std::string(arg) + " needs a value");
      return argv[++i];
    };
    if (arg == "--model")
      opt.model = value();
    else if (arg == "--scratch")
      opt.scratch = value();
    else if (arg == "--dspark")
      opt.dspark = value();
    else if (arg == "--prompt-tokens")
      opt.prompt_tokens = std::stoul(value());
    else {
      std::fprintf(stderr, "unknown option %s\n", argv[i]);
      return 2;
    }
  }
  if (opt.model.empty() || opt.scratch.empty()) {
    std::fprintf(stderr, "SKIP: --model and --scratch are required\n");
    return 77;
  }
  try {
    return Run(opt);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
