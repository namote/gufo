// LoRA loading (llama.cpp GGUF and PEFT safetensors), schema mapping and the
// FP32 merged-weight reference of every target kind.

#include "src/core/adapt/lora_adapter.hpp"

#include <stdlib.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "src/core/adapt/lora_reference.hpp"
#include "src/core/adapt/output_basis.hpp"
#include "src/core/adapt/schema.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/quant/exl3/format.hpp"

namespace {

using gufo::adapt::AdaptationSchema;
using gufo::adapt::ExpertGate;
using gufo::adapt::kGlobalLayer;
using gufo::adapt::LoraTarget;
using gufo::adapt::MatrixRole;
using gufo::adapt::MatrixRule;
using gufo::core::GgmlType;
using gufo::core::GgufValueType;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> ne;
  std::vector<float> values;
  GgmlType type = GgmlType::kF32;
};

using Value = std::variant<std::string, float>;

// Binary16 bits of a value exactly representable in binary16 (normal).
std::uint16_t Half(float value) {
  if (value == 0.0f)
    return 0;
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  const std::uint32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
  return static_cast<std::uint16_t>(((bits >> 16) & 0x8000) | (exp << 10) |
                                    ((bits >> 13) & 0x3ff));
}

std::uint16_t Bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<std::uint8_t> BuildGguf(
    const std::vector<std::pair<std::string, Value>>& metadata,
    const std::vector<Tensor>& tensors) {
  std::vector<std::uint8_t> out;
  auto append = [&out](const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    out.insert(out.end(), bytes, bytes + size);
  };
  auto pod = [&append](auto value) { append(&value, sizeof(value)); };
  auto string = [&](std::string_view value) {
    pod(static_cast<std::uint64_t>(value.size()));
    append(value.data(), value.size());
  };
  append("GGUF", 4);
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(tensors.size()));
  pod(static_cast<std::uint64_t>(metadata.size()));
  for (const auto& [key, value] : metadata) {
    string(key);
    if (const auto* s = std::get_if<std::string>(&value)) {
      pod(static_cast<std::uint32_t>(GgufValueType::kString));
      string(*s);
    } else {
      pod(static_cast<std::uint32_t>(GgufValueType::kFloat32));
      pod(std::get<float>(value));
    }
  }
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    string(t.name);
    pod(static_cast<std::uint32_t>(t.ne.size()));
    for (auto d : t.ne)
      pod(d);
    pod(static_cast<std::uint32_t>(t.type));
    pod(offset);
    const std::size_t width = t.type == GgmlType::kF32 ? 4 : 2;
    offset += (t.values.size() * width + 31) / 32 * 32;
  }
  while (out.size() % 32)
    out.push_back(0);
  for (const auto& t : tensors) {
    if (t.type == GgmlType::kF16) {
      for (float v : t.values)
        pod(Half(v));
    } else if (t.type == GgmlType::kBF16) {
      for (float v : t.values)
        pod(Bf16(v));
    } else {
      append(t.values.data(), t.values.size() * sizeof(float));
    }
    while (out.size() % 32)
      out.push_back(0);
  }
  return out;
}

std::vector<std::pair<std::string, Value>> Metadata(
    std::string arch = "toy", std::string type = "lora",
    std::optional<float> alpha = 8.0f) {
  std::vector<std::pair<std::string, Value>> m = {
      {"general.architecture", arch},
      {"general.type", std::string("adapter")},
      {"adapter.type", type}};
  if (alpha)
    m.push_back({"adapter.lora.alpha", *alpha});
  return m;
}

std::vector<float> Ramp(std::size_t n, float base) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = base + static_cast<float>(i);
  return v;
}

std::vector<float> Random(std::size_t n, std::mt19937& rng, float scale) {
  std::uniform_real_distribution<float> d(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v)
    x = d(rng);
  return v;
}

std::filesystem::path WriteFile(const std::filesystem::path& path,
                                std::string_view bytes) {
  std::ofstream(path, std::ios::binary)
      .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return path;
}

std::filesystem::path WriteGguf(const std::filesystem::path& dir,
                                const std::vector<std::uint8_t>& image) {
  static int counter = 0;
  const auto path = dir / ("adapter" + std::to_string(counter++) + ".gguf");
  return WriteFile(path,
                   std::string_view(reinterpret_cast<const char*>(image.data()),
                                    image.size()));
}

// A toy model: hidden 6, two layers, a head of 5 rows, a fused QKV, and a
// routed bank of 2 experts [3][4] plus a shared expert.
constexpr MatrixRule kHead{
    "output.weight", MatrixRole::kOutputHead, ExpertGate::kNone, {"lm_head"}};
constexpr MatrixRule kQkv{"blk.{L}.attn_qkv.weight",
                          MatrixRole::kAttnQkv,
                          ExpertGate::kNone,
                          {"model.layers.{L}.self_attn.qkv_proj"}};
constexpr MatrixRule kOut{"blk.{L}.out.weight",
                          MatrixRole::kAttnOut,
                          ExpertGate::kNone,
                          {"model.layers.{L}.self_attn.o_proj",
                           "model.language_model.layers.{L}.self_attn.o_proj"}};
constexpr MatrixRule kDownExps{"blk.{L}.down_exps.weight",
                               MatrixRole::kExpertDown,
                               ExpertGate::kWeightAfterDown,
                               {"model.layers.{L}.mlp.experts.{E}.down_proj"}};
constexpr MatrixRule kSharedDown{
    "blk.{L}.ffn_down_shexp.weight",
    MatrixRole::kSharedDown,
    ExpertGate::kSharedScalarGate,
    {"model.layers.{L}.mlp.shared_expert.down_proj"}};
constexpr MatrixRule kUnhooked{"blk.{L}.router.weight",
                               MatrixRole::kRouter,
                               ExpertGate::kNone,
                               {"model.layers.{L}.mlp.gate"}};

AdaptationSchema ToySchema() {
  AdaptationSchema s("toy", 6, 2);
  s.Add(kHead, kGlobalLayer, 6, 5, 0, gufo::adapt::InputBasis::kPlain, true);
  for (std::uint16_t l = 0; l < 2; ++l) {
    s.Add(kQkv, l, 6, 9, 0, gufo::adapt::InputBasis::kPlain, true);
    s.Add(kOut, l, 6, 5, 0, gufo::adapt::InputBasis::kHadamard, true);
    s.Add(kDownExps, l, 4, 3, 2, gufo::adapt::InputBasis::kPlain, true);
    s.Add(kSharedDown, l, 4, 6, 0, gufo::adapt::InputBasis::kPlain, true);
    s.Add(kUnhooked, l, 6, 2);
  }
  return s;
}

// --- PEFT fixtures ---------------------------------------------------------

struct SafeEntry {
  std::string name;
  std::vector<std::uint64_t> shape;
  std::vector<float> values;
  std::string dtype = "F32";
};

std::string BuildSafetensors(const std::vector<SafeEntry>& entries) {
  std::string header = "{";
  std::string data;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    const std::size_t begin = data.size();
    for (float v : e.values) {
      if (e.dtype == "F32") {
        data.append(reinterpret_cast<const char*>(&v), 4);
      } else {
        const std::uint16_t h = e.dtype == "F16" ? Half(v) : Bf16(v);
        data.append(reinterpret_cast<const char*>(&h), 2);
      }
    }
    header += (i ? "," : "") + std::string("\"") + e.name + "\":{\"dtype\":\"" +
              e.dtype + "\",\"shape\":[";
    for (std::size_t d = 0; d < e.shape.size(); ++d)
      header += (d ? "," : "") + std::to_string(e.shape[d]);
    header += "],\"data_offsets\":[" + std::to_string(begin) + "," +
              std::to_string(data.size()) + "]}";
  }
  header += ",\"__metadata__\":{\"format\":\"pt\"}}";
  const std::uint64_t size = header.size();
  std::string out(reinterpret_cast<const char*>(&size), 8);
  return out + header + data;
}

std::filesystem::path WritePeft(const std::filesystem::path& root,
                                const std::string& config,
                                const std::vector<SafeEntry>& entries) {
  static int counter = 0;
  const auto dir = root / ("peft" + std::to_string(counter++));
  std::filesystem::create_directories(dir);
  WriteFile(dir / "adapter_config.json", config);
  WriteFile(dir / "adapter_model.safetensors", BuildSafetensors(entries));
  return dir;
}

std::string Config(std::string targets, int r = 2, double alpha = 4,
                   std::string extra = "") {
  return "{\"peft_type\":\"LORA\",\"r\":" + std::to_string(r) +
         ",\"lora_alpha\":" + std::to_string(alpha) +
         ",\"target_modules\":" + targets +
         ",\"bias\":\"none\",\"fan_in_fan_out\":false" + extra + "}";
}

void GgufCases(const std::filesystem::path& dir) {
  // Dense: in 6, rank 2, out 5. Experts: in 4, rank 4, out 3, 2 experts.
  const Tensor dense_a{"blk.1.out.weight.lora_a", {6, 2}, Ramp(12, -6.0f)};
  const Tensor dense_b{
      "blk.1.out.weight.lora_b", {2, 5}, Ramp(10, 1.0f), GgmlType::kF16};
  const Tensor exps_a{
      "blk.0.down_exps.weight.lora_a", {4, 4, 2}, Ramp(32, 0.0f)};
  const Tensor exps_b{"blk.0.down_exps.weight.lora_b",
                      {4, 3, 2},
                      Ramp(24, -12.0f),
                      GgmlType::kBF16};
  const auto load = [&](const std::vector<std::uint8_t>& image,
                        std::string* error) {
    return gufo::adapt::LoadGgufLora(WriteGguf(dir, image), "toy", error);
  };
  {
    std::string error;
    const auto adapter =
        load(BuildGguf(Metadata(), {dense_a, exps_a, dense_b, exps_b}), &error);
    Expect(adapter.has_value(), "valid GGUF adapter loads: " + error);
    Expect(adapter->identity.size() == 64, "identity is a SHA-256 digest");
    Expect(adapter->format == gufo::adapt::LoraFormat::kGguf, "GGUF format");
    Expect(adapter->targets.size() == 2, "one target per lora_a/lora_b pair");
    const auto& dense = adapter->targets[0];
    Expect(dense.tensor == "blk.1.out.weight" && dense.in == 6 &&
               dense.rank == 2 && dense.out == 5 && dense.experts == 0,
           "dense shape");
    Expect(dense.scale == 4.0f, "scale is alpha / rank");
    Expect(dense.a == dense_a.values && dense.b == dense_b.values,
           "F32 and F16 halves load as F32");
    const auto& exps = adapter->targets[1];
    Expect(exps.tensor == "blk.0.down_exps.weight" && exps.in == 4 &&
               exps.rank == 4 && exps.out == 3 && exps.experts == 2 &&
               exps.scale == 2.0f && exps.a == exps_a.values &&
               exps.b == exps_b.values,
           "per-expert shape, BF16 halves");
    const auto schema = ToySchema();
    const auto resolved = gufo::adapt::ResolveLora(*adapter, schema, &error);
    Expect(resolved && resolved->size() == 2 &&
               (*resolved)[0].matrix->id.role == MatrixRole::kAttnOut &&
               (*resolved)[0].matrix->id.layer == 1 &&
               (*resolved)[1].matrix->id.role == MatrixRole::kExpertDown,
           "GGUF targets resolve onto the schema: " + error);
  }
  for (const std::optional<float> alpha :
       {std::optional<float>(), std::optional<float>(0.0f)}) {
    std::string error;
    const auto adapter = load(
        BuildGguf(Metadata("toy", "lora", alpha), {dense_a, dense_b}), &error);
    Expect(adapter && adapter->targets[0].scale == 1.0f,
           "no alpha or alpha 0 scales by 1: " + error);
  }
  {
    auto metadata = Metadata();
    metadata.push_back(
        {"adapter.alora.invocation_tokens", std::string("unused")});
    std::string error;
    Expect(!load(BuildGguf(metadata, {dense_a, dense_b}), &error) &&
               error.find("aLoRA") != std::string::npos,
           "an activated LoRA is refused: " + error);
  }
  const auto rejected = [&](const std::vector<std::uint8_t>& image,
                            std::string_view what, std::string_view needle) {
    std::string error;
    Expect(!load(image, &error), std::string(what) + " is rejected");
    Expect(error.find(needle) != std::string::npos,
           std::string(what) + ": error names the cause: " + error);
  };
  rejected(BuildGguf(Metadata("other"), {dense_a, dense_b}), "another model",
           "not toy");
  rejected(BuildGguf(Metadata("toy", "direction"), {dense_a, dense_b}),
           "a direction adapter", "not a LoRA adapter");
  rejected(BuildGguf(Metadata(), {dense_a}), "a missing half",
           "lacks its lora_b");
  rejected(
      BuildGguf(Metadata(),
                {dense_a, {"blk.1.out.weight.lora_b", {3, 5}, Ramp(15, 1)}}),
      "mismatched ranks", "ne = [in, rank");
  rejected(BuildGguf(Metadata(), {{"blk.1.out.weight", {6}, Ramp(6, 1.0f)}}),
           "a stray tensor", "unexpected tensor");
  rejected(BuildGguf(Metadata(), {}), "no tensors", "no LoRA tensors");
  {
    auto nan_b = dense_b;
    nan_b.type = GgmlType::kF32;
    nan_b.values[3] = std::nanf("");
    rejected(BuildGguf(Metadata(), {dense_a, nan_b}), "non-finite values",
             "non-finite");
  }

  // Resolution refuses unknown tensors, wrong shapes and unhooked matrices.
  const auto schema = ToySchema();
  const auto refuse = [&](const Tensor& a, const Tensor& b,
                          std::string_view needle) {
    std::string error;
    const auto adapter = load(BuildGguf(Metadata(), {a, b}), &error);
    Expect(adapter.has_value(), "loads before resolution: " + error);
    Expect(!gufo::adapt::ResolveLora(*adapter, schema, &error) &&
               error.find(needle) != std::string::npos,
           "resolution refuses: " + error);
  };
  refuse({"blk.7.out.weight.lora_a", {6, 2}, Ramp(12, 0)},
         {"blk.7.out.weight.lora_b", {2, 5}, Ramp(10, 0)}, "not a tensor");
  refuse({"blk.0.out.weight.lora_a", {6, 2}, Ramp(12, 0)},
         {"blk.0.out.weight.lora_b", {2, 4}, Ramp(8, 0)}, "the model's");
  refuse({"blk.0.router.weight.lora_a", {6, 1}, Ramp(6, 0)},
         {"blk.0.router.weight.lora_b", {1, 2}, Ramp(2, 0)}, "no runtime hook");
  std::string error;
  const auto wide =
      load(BuildGguf(Metadata(),
                     {{"blk.0.out.weight.lora_a", {6, 129}, Ramp(6 * 129, 0)},
                      {"blk.0.out.weight.lora_b", {129, 5}, Ramp(129 * 5, 0)}}),
           &error);
  Expect(wide && gufo::adapt::ResolveLora(*wide, schema, &error),
         "rank 129 resolves against the model shape: " + error);
}

void PeftCases(const std::filesystem::path& dir) {
  const auto schema = ToySchema();
  std::mt19937 rng(7);
  // lm_head (BF16, like the real multilingual adapter) onto output.weight.
  {
    const auto a = Random(2 * 6, rng, 1), b = Random(5 * 2, rng, 1);
    std::vector<float> a16, b16;
    for (float v : a)
      a16.push_back(gufo::adapt::Bf16BitsToFloat(Bf16(v)));
    for (float v : b)
      b16.push_back(gufo::adapt::Bf16BitsToFloat(Bf16(v)));
    const auto path = WritePeft(
        dir, Config("[\"lm_head\"]", 2, 2),
        {{"base_model.model.lm_head.lora_A.weight", {2, 6}, a, "BF16"},
         {"base_model.model.lm_head.lora_B.weight", {5, 2}, b, "BF16"}});
    std::string error;
    const auto adapter = gufo::adapt::LoadLora(path, schema, &error);
    Expect(adapter.has_value(), "PEFT lm_head loads: " + error);
    Expect(adapter->format == gufo::adapt::LoraFormat::kPeft &&
               adapter->identity.size() == 64,
           "PEFT identity");
    const auto& t = adapter->targets.at(0);
    Expect(t.tensor == "output.weight" && t.rank == 2 && t.in == 6 &&
               t.out == 5 && t.scale == 1.0f && t.a == a16 && t.b == b16,
           "lm_head maps onto output.weight with alpha / r");
    const auto again = gufo::adapt::LoadLora(path / "adapter_model.safetensors",
                                             schema, &error);
    Expect(again && again->identity == adapter->identity,
           "the safetensors path loads the same adapter");
    Expect(gufo::adapt::ResolveLora(*adapter, schema, &error).has_value(),
           "lm_head resolves: " + error);
    // As PEFT's LoraConfig: no lora_alpha is 8; alpha 0 scales by 0.
    const std::vector<SafeEntry> entries{
        {"base_model.model.lm_head.lora_A.weight", {2, 6}, a, "BF16"},
        {"base_model.model.lm_head.lora_B.weight", {5, 2}, b, "BF16"}};
    const auto no_alpha =
        WritePeft(dir,
                  "{\"peft_type\":\"LORA\",\"r\":2,\"target_modules\":"
                  "[\"lm_head\"]}",
                  entries);
    const auto zero = WritePeft(dir, Config("[\"lm_head\"]", 2, 0), entries);
    const auto defaulted = gufo::adapt::LoadLora(no_alpha, schema, &error);
    Expect(defaulted && defaulted->targets.at(0).scale == 4.0f,
           "PEFT without lora_alpha uses 8 / r: " + error);
    const auto zeroed = gufo::adapt::LoadLora(zero, schema, &error);
    Expect(zeroed && zeroed->targets.at(0).scale == 0.0f,
           "PEFT lora_alpha 0 scales by 0: " + error);
  }
  // Per-expert modules stack; a missing expert is zero; alpha_pattern and
  // rsLoRA set each module's scale; the second layer's prefix variant maps.
  {
    const auto a0 = Random(2 * 4, rng, 1), b0 = Random(3 * 2, rng, 1);
    const auto ao = Random(2 * 6, rng, 1), bo = Random(5 * 2, rng, 1);
    const auto path = WritePeft(
        dir,
        Config("[\"down_proj\", \"o_proj\"]", 2, 4,
               ",\"use_rslora\":true,\"alpha_pattern\":{\"experts.0."
               "down_proj\":8}"),
        {{"base_model.model.model.layers.1.mlp.experts.0.down_proj.lora_A."
          "weight",
          {2, 4},
          a0},
         {"base_model.model.model.layers.1.mlp.experts.0.down_proj.lora_B."
          "weight",
          {3, 2},
          b0},
         {"base_model.model.model.language_model.layers.0.self_attn.o_proj."
          "lora_A.weight",
          {2, 6},
          ao},
         {"base_model.model.model.language_model.layers.0.self_attn.o_proj."
          "lora_B.weight",
          {5, 2},
          bo}});
    std::string error;
    const auto adapter = gufo::adapt::LoadLora(path, schema, &error);
    Expect(adapter.has_value(), "PEFT experts load: " + error);
    const auto* exps = adapter->Find("blk.1.down_exps.weight");
    const auto* out = adapter->Find("blk.0.out.weight");
    Expect(exps && out, "both targets present");
    const float expert_scale = static_cast<float>(8 / std::sqrt(2.0));
    Expect(exps->experts == 2 && exps->rank == 2 && exps->scale == 1.0f,
           "experts stack, scale folded into B");
    for (std::size_t i = 0; i < a0.size(); ++i)
      Expect(exps->a[i] == a0[i] && exps->a[a0.size() + i] == 0,
             "expert 0's A, expert 1 zero");
    for (std::size_t i = 0; i < b0.size(); ++i)
      Expect(exps->b[i] == b0[i] * expert_scale && exps->b[b0.size() + i] == 0,
             "expert 0's B carries its alpha_pattern rsLoRA scale");
    Expect(out->scale == static_cast<float>(4 / std::sqrt(2.0)),
           "rsLoRA: alpha / sqrt(r)");
  }
  const auto rejected = [&](const std::string& config,
                            const std::vector<SafeEntry>& entries,
                            std::string_view needle) {
    std::string error;
    Expect(!gufo::adapt::LoadLora(WritePeft(dir, config, entries), schema,
                                  &error) &&
               error.find(needle) != std::string::npos,
           std::string("PEFT refusal '") + std::string(needle) + "': " + error);
  };
  const std::vector<SafeEntry> head = {
      {"base_model.model.lm_head.lora_A.weight", {2, 6}, Ramp(12, 0)},
      {"base_model.model.lm_head.lora_B.weight", {5, 2}, Ramp(10, 0)}};
  rejected(Config("[\"lm_head\"]", 2, 4, ",\"use_dora\":true"), head, "DoRA");
  rejected(Config("[\"q_proj\"]"), head, "not in target_modules");
  rejected(Config("[\"lm_head\"]", 2, 4, ",\"modules_to_save\":[\"x\"]"), head,
           "modules_to_save");
  rejected(Config("[\"embed_tokens\"]"),
           {{"base_model.model.model.embed_tokens.lora_embedding_A",
             {2, 9},
             Ramp(18, 0)},
            {"base_model.model.model.embed_tokens.lora_embedding_B",
             {6, 2},
             Ramp(12, 0)}},
           "embedding LoRA");
  rejected(Config("[\"lm_head\"]"),
           {{"base_model.model.lm_head.lora_A.weight", {2, 7}, Ramp(14, 0)},
            {"base_model.model.lm_head.lora_B.weight", {5, 2}, Ramp(10, 0)}},
           "do not fit");
  rejected(Config("[\"mystery\"]"),
           {{"base_model.model.mystery.lora_A.weight", {2, 6}, Ramp(12, 0)},
            {"base_model.model.mystery.lora_B.weight", {5, 2}, Ramp(10, 0)}},
           "has no tensor");
  rejected(Config("[\"lm_head\"]"), {head[0]}, "lacks its lora_B");
}

// Each target kind: the runtime's unmerged delta equals the merged weight's
// product (FP32 reference), to FP32 rounding.
void ReferenceCases() {
  std::mt19937 rng(11);
  const auto close = [](const std::vector<float>& a,
                        const std::vector<float>& b, std::string_view what) {
    Expect(a.size() == b.size(), what);
    for (std::size_t i = 0; i < a.size(); ++i)
      Expect(std::fabs(a[i] - b[i]) <= 1e-4f * (1 + std::fabs(b[i])),
             std::string(what) + " differs at " + std::to_string(i));
  };
  struct Kind {
    std::string_view name;
    std::uint32_t in, out, rank, experts;
  };
  for (const Kind k :
       {Kind{"head", 64, 300, 24, 0}, Kind{"attention q", 64, 96, 8, 0},
        Kind{"fused qkv", 64, 160, 16, 0}, Kind{"ffn down", 96, 64, 4, 0},
        Kind{"shared expert down", 48, 64, 8, 0},
        Kind{"routed experts", 32, 40, 8, 6}}) {
    LoraTarget t;
    t.tensor = std::string(k.name);
    t.in = k.in;
    t.out = k.out;
    t.rank = k.rank;
    t.experts = k.experts;
    t.scale = 0.75f;
    const auto pairs = std::max(k.experts, 1u);
    t.a = Random(std::size_t{pairs} * k.rank * k.in, rng, 0.5f);
    t.b = Random(std::size_t{pairs} * k.out * k.rank, rng, 0.5f);
    const auto w = Random(std::size_t{pairs} * k.out * k.in, rng, 1);
    const auto x = Random(std::size_t{3} * k.in, rng, 1);
    const float scale = -1.25f;
    if (k.experts == 0) {
      const auto merged = gufo::adapt::MergedWeight(t, scale, w);
      for (std::uint32_t row = 0; row < 3; ++row) {
        const auto xr = std::span(x).subspan(row * k.in, k.in);
        auto y = gufo::adapt::MatVec(w, xr, k.out, k.in);
        gufo::adapt::LoraDeltaRows(t, scale, xr, y, 1);
        close(y, gufo::adapt::MatVec(merged, xr, k.out, k.in), k.name);
      }
      continue;
    }
    // Routed: three experts in the model's routing order, both gates.
    const std::vector<std::uint32_t> ids = {4, 1, 5};
    const std::vector<float> weights = {0.5f, 0.3f, 0.2f};
    std::vector<float> merged_bank;
    for (std::uint32_t e = 0; e < k.experts; ++e) {
      const auto slice = std::span(w).subspan(std::size_t{e} * k.out * k.in,
                                              std::size_t{k.out} * k.in);
      const auto merged = gufo::adapt::MergedWeight(t, scale, slice, e);
      merged_bank.insert(merged_bank.end(), merged.begin(), merged.end());
    }
    for (const auto gate :
         {ExpertGate::kWeightAfterDown, ExpertGate::kWeightBeforeDown}) {
      const auto xr = std::span(x).subspan(0, k.in);
      close(gufo::adapt::RoutedExpertsReference(w, k.out, k.in, ids, weights,
                                                gate, xr, &t, scale),
            gufo::adapt::RoutedExpertsReference(merged_bank, k.out, k.in, ids,
                                                weights, gate, xr),
            "routed experts with their deltas in routing order");
    }
  }
}

// The EXL3 output fold: a delta added to the raw dots through the folded B
// restores (svh * H, per 128-row block) to the plain delta B (A x), per
// expert; refused shapes and zero scales leave an error.
void OutputBasisCases() {
  namespace ex = gufo::quant::exl3;
  std::mt19937 rng(23);
  constexpr std::uint32_t kOut = 256, kRank = 5, kExperts = 3;
  auto b = Random(std::size_t{kExperts} * kOut * kRank, rng, 0.5f);
  std::vector<std::uint16_t> svh(std::size_t{kExperts} * kOut);
  std::uniform_real_distribution<double> scale(0.02, 0.2);
  for (auto& v : svh)
    v = ex::HalfFromDouble((rng() & 1 ? -1 : 1) * scale(rng));
  auto folded = b;
  std::string error;
  Expect(gufo::adapt::FoldExl3OutputBasis(folded, kRank, kOut, kExperts, svh,
                                          &error),
         "EXL3 output fold: " + error);
  const auto t = Random(kRank, rng, 1);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    std::vector<double> raw(kOut), plain(kOut);
    for (std::uint32_t o = 0; o < kOut; ++o)
      for (std::uint32_t r = 0; r < kRank; ++r) {
        const auto at = (std::size_t{e} * kOut + o) * kRank + r;
        raw[o] += double{folded[at]} * t[r];
        plain[o] += double{b[at]} * t[r];
      }
    ex::HadamardBlocks(std::span<double>(raw));
    for (std::uint32_t o = 0; o < kOut; ++o) {
      const double restored =
          raw[o] * ex::HalfToDouble(svh[std::size_t{e} * kOut + o]);
      Expect(std::fabs(restored - plain[o]) <= 1e-4 * (1 + std::fabs(plain[o])),
             "EXL3 output fold restores the plain delta");
    }
  }
  auto copy = b;
  Expect(!gufo::adapt::FoldExl3OutputBasis(copy, kRank, 200, kExperts,
                                           std::span(svh).first(600)),
         "EXL3 output fold refuses a partial Hadamard block");
  svh[7] = 0;
  Expect(!gufo::adapt::FoldExl3OutputBasis(copy, kRank, kOut, kExperts, svh,
                                           &error) &&
             !error.empty(),
         "EXL3 output fold refuses a zero scale");
}

void SchemaCases() {
  const auto s = ToySchema();
  Expect(s.matrices().size() == 1 + 2 * 5, "schema size");
  const auto* qkv = s.FindTensor("blk.1.attn_qkv.weight");
  Expect(qkv && qkv->id.role == MatrixRole::kAttnQkv && qkv->id.layer == 1 &&
             qkv->out == 9,
         "tensor lookup");
  Expect(s.Find({MatrixRole::kOutputHead, kGlobalLayer}) ==
             s.FindTensor("output.weight"),
         "id lookup");
  const auto expert =
      s.FindPeftModule("model.layers.0.mlp.experts.1.down_proj");
  Expect(expert && expert->expert == 1u &&
             s.matrices()[expert->matrix].tensor == "blk.0.down_exps.weight",
         "expert module");
  Expect(!s.FindPeftModule("model.layers.0.mlp.experts.01.down_proj") &&
             !s.FindPeftModule("model.layers.0.mlp.experts.-1.down_proj") &&
             !s.FindPeftModule("model.layers.0.mlp.experts..down_proj"),
         "malformed expert indices do not match");
  Expect(s.FindPeftModule("lm_head") &&
             !s.FindPeftModule("model.layers.2.self_attn.o_proj"),
         "module lookup");
  Expect(gufo::adapt::ExpandLayer("blk.{L}.x.{L}", 12) == "blk.12.x.12",
         "layer expansion");
  bool threw = false;
  try {
    auto copy = s;
    copy.Add(kHead, kGlobalLayer, 6, 5);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "duplicate tensors are refused");
  Expect(gufo::adapt::HalfBitsToFloat(0x3c00) == 1.0f &&
             gufo::adapt::HalfBitsToFloat(0x0001) == std::ldexp(1.0f, -24) &&
             std::isinf(gufo::adapt::HalfBitsToFloat(0x7c00)),
         "binary16 conversion");
}

}  // namespace

int main() {
  char temp[] = "/tmp/gufo-lora-XXXXXX";
  Expect(mkdtemp(temp) != nullptr, "create test directory");
  const std::filesystem::path dir(temp);
  gufo::platform::SetEnv("XDG_CACHE_HOME", temp);
  SchemaCases();
  GgufCases(dir);
  PeftCases(dir);
  ReferenceCases();
  OutputBasisCases();
  std::filesystem::remove_all(dir);
  std::cout << "lora adapter tests passed\n";
  return 0;
}
