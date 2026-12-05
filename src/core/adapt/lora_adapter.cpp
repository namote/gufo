#include "src/core/adapt/lora_adapter.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <utility>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"

namespace gufo::adapt {
namespace {

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

bool Fail(std::string* error_msg, std::string message) {
  if (error_msg)
    *error_msg = std::move(message);
  return false;
}

bool AllFinite(const std::vector<float>& v) {
  for (const float x : v)
    if (!std::isfinite(x))
      return false;
  return true;
}

bool GgufToFloat(const GgufTensorInfo& t, std::vector<float>* out) {
  const std::uint64_t n = t.ElementCount();
  out->resize(n);
  const auto* p = static_cast<const std::uint8_t*>(t.data);
  switch (t.type) {
    case GgmlType::kF32:
      if (t.size_bytes != n * 4)
        return false;
      std::memcpy(out->data(), p, n * 4);
      return true;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      if (t.size_bytes != n * 2)
        return false;
      for (std::uint64_t i = 0; i < n; ++i) {
        std::uint16_t h;
        std::memcpy(&h, p + 2 * i, 2);
        (*out)[i] =
            t.type == GgmlType::kF16 ? HalfBitsToFloat(h) : Bf16BitsToFloat(h);
      }
      return true;
    default:
      return false;
  }
}

std::optional<std::string> ReadFile(const std::filesystem::path& path,
                                    std::string* error_msg) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail(error_msg, path.string() + ": cannot open");
    return std::nullopt;
  }
  std::string bytes((std::istreambuf_iterator<char>(in)),
                    std::istreambuf_iterator<char>());
  if (in.bad()) {
    Fail(error_msg, path.string() + ": read failed");
    return std::nullopt;
  }
  return bytes;
}

std::span<const std::uint8_t> Bytes(std::string_view s) {
  return {reinterpret_cast<const std::uint8_t*>(s.data()), s.size()};
}

/// PEFT's pattern-key rule (rank_pattern, alpha_pattern, target_modules):
/// `key` names the module or its trailing dotted components.
bool ModuleMatches(std::string_view module, std::string_view key) {
  return module == key ||
         (module.size() > key.size() && module.ends_with(key) &&
          module[module.size() - key.size() - 1] == '.');
}

struct SafeTensor {
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

bool SafeToFloat(const SafeTensor& t, const std::string& data, std::size_t base,
                 std::vector<float>* out) {
  const std::uint64_t width = t.dtype == "F32" ? 4 : 2;
  std::uint64_t n = 1;
  for (const auto d : t.shape) {
    if (d != 0 && n > std::numeric_limits<std::uint64_t>::max() / width / d)
      return false;
    n *= d;
  }
  if (t.begin > t.end || base > data.size() || t.end > data.size() - base ||
      t.end - t.begin != n * width)
    return false;
  const auto* p =
      reinterpret_cast<const std::uint8_t*>(data.data()) + base + t.begin;
  out->resize(n);
  if (t.dtype == "F32") {
    std::memcpy(out->data(), p, n * 4);
    return true;
  }
  if (t.dtype != "F16" && t.dtype != "BF16")
    return false;
  for (std::uint64_t i = 0; i < n; ++i) {
    std::uint16_t h;
    std::memcpy(&h, p + 2 * i, 2);
    (*out)[i] = t.dtype == "F16" ? HalfBitsToFloat(h) : Bf16BitsToFloat(h);
  }
  return true;
}

}  // namespace

float HalfBitsToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  std::uint32_t exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while (!(mant & 0x400)) {
        mant <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((mant & 0x3ff) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

float Bf16BitsToFloat(std::uint16_t h) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

const LoraTarget* LoraAdapter::Find(std::string_view tensor) const {
  for (const auto& t : targets)
    if (t.tensor == tensor)
      return &t;
  return nullptr;
}

std::optional<LoraAdapter> LoadGgufLora(const std::filesystem::path& path,
                                        std::string_view architecture,
                                        std::string* error_msg) {
  const std::string file = path.string();
  std::string open_error;
  const auto reader = GgufReader::OpenFile(path, &open_error);
  if (!reader) {
    Fail(error_msg, file + ": " + open_error);
    return std::nullopt;
  }
  if (reader->GetMetadataString("general.type") != "adapter" ||
      reader->GetMetadataString("adapter.type") != "lora") {
    Fail(error_msg, file +
                        " is not a LoRA adapter (general.type = adapter, "
                        "adapter.type = lora)");
    return std::nullopt;
  }
  const auto arch = reader->GetMetadataString("general.architecture");
  if (arch != architecture) {
    Fail(error_msg, file + " is an adapter for " +
                        std::string(arch.value_or("an unnamed model")) +
                        ", not " + std::string(architecture));
    return std::nullopt;
  }
  // An activated LoRA (aLoRA) applies only after its invocation tokens;
  // applied everywhere it would change every token.
  if (reader->FindMetadata("adapter.alora.invocation_tokens")) {
    Fail(error_msg, file + " is an activated LoRA (aLoRA); not supported");
    return std::nullopt;
  }
  std::optional<float> alpha;
  if (reader->FindMetadata("adapter.lora.alpha")) {
    alpha = reader->GetMetadataFloat32("adapter.lora.alpha");
    if (!alpha || !std::isfinite(*alpha)) {
      Fail(error_msg, file + ": adapter.lora.alpha must be a finite float32");
      return std::nullopt;
    }
  }
  struct Pair {
    const GgufTensorInfo* a = nullptr;
    const GgufTensorInfo* b = nullptr;
  };
  std::map<std::string, Pair> pairs;
  std::vector<std::string> order;
  for (const auto& t : reader->GetTensors()) {
    const std::string_view name = t.name;
    const bool is_a = name.ends_with(".lora_a"),
               is_b = name.ends_with(".lora_b");
    if (!is_a && !is_b) {
      Fail(error_msg, file + ": unexpected tensor " + std::string(name));
      return std::nullopt;
    }
    const std::string base(name.substr(0, name.size() - 7));
    auto [it, inserted] = pairs.try_emplace(base);
    if (inserted)
      order.push_back(base);
    auto& slot = is_a ? it->second.a : it->second.b;
    if (slot) {
      Fail(error_msg, file + ": duplicate tensor " + std::string(name));
      return std::nullopt;
    }
    slot = &t;
  }
  LoraAdapter adapter;
  adapter.format = LoraFormat::kGguf;
  for (const auto& base : order) {
    const Pair& p = pairs[base];
    if (!p.a || !p.b) {
      Fail(error_msg,
           file + ": " + base + " lacks its lora_" + (p.a ? "b" : "a"));
      return std::nullopt;
    }
    const auto& da = p.a->dimensions;
    const auto& db = p.b->dimensions;
    const bool experts = da.size() == 3;
    if (da.size() < 2 || da.size() > 3 || db.size() != da.size() ||
        da[1] == 0 || db[0] != da[1] || da[0] == 0 || db[1] == 0 ||
        (experts && (db[2] != da[2] || da[2] == 0))) {
      Fail(error_msg, file + ": " + base +
                          " halves are not ne = [in, rank(, experts)] and "
                          "[rank, out(, experts)]");
      return std::nullopt;
    }
    LoraTarget target;
    target.tensor = base;
    target.in = static_cast<std::uint32_t>(da[0]);
    target.rank = static_cast<std::uint32_t>(da[1]);
    target.out = static_cast<std::uint32_t>(db[1]);
    target.experts = experts ? static_cast<std::uint32_t>(da[2]) : 0;
    target.scale = alpha && *alpha != 0.0f
                       ? *alpha / static_cast<float>(target.rank)
                       : 1.0f;
    if (!GgufToFloat(*p.a, &target.a) || !GgufToFloat(*p.b, &target.b)) {
      Fail(error_msg, file + ": " + base + " halves must be F32, F16 or BF16");
      return std::nullopt;
    }
    if (!AllFinite(target.a) || !AllFinite(target.b)) {
      Fail(error_msg, file + ": " + base + " has non-finite values");
      return std::nullopt;
    }
    adapter.targets.push_back(std::move(target));
  }
  if (adapter.targets.empty()) {
    Fail(error_msg, file + " has no LoRA tensors");
    return std::nullopt;
  }
  try {
    adapter.identity = core::GgufIdentityHex(*reader);
  } catch (const std::exception& e) {
    Fail(error_msg, file + ": " + e.what());
    return std::nullopt;
  }
  return adapter;
}

std::optional<LoraAdapter> LoadPeftLora(const std::filesystem::path& path,
                                        const AdaptationSchema& schema,
                                        std::string* error_msg) {
  std::error_code ec;
  const bool directory = std::filesystem::is_directory(path, ec);
  const auto dir = directory ? path : path.parent_path();
  const auto weights_path =
      directory ? dir / "adapter_model.safetensors" : path;
  const auto config_path = dir / "adapter_config.json";
  const std::string where = weights_path.string();
  const auto config_text = ReadFile(config_path, error_msg);
  if (!config_text)
    return std::nullopt;
  const auto data = ReadFile(weights_path, error_msg);
  if (!data)
    return std::nullopt;
  json::Value config;
  try {
    config = json::parse(*config_text);
  } catch (const std::exception& e) {
    Fail(error_msg, config_path.string() + ": " + e.what());
    return std::nullopt;
  }
  const auto refuse = [&](const std::string& why) {
    Fail(error_msg, config_path.string() + ": " + why);
    return std::nullopt;
  };
  if (!config.is_object())
    return refuse("not a JSON object");
  if (const auto* type = config.find("peft_type");
      type && type->str() != "LORA")
    return refuse("peft_type must be LORA");
  if (const auto* v = config.find("use_dora"); v && v->as_bool())
    return refuse("DoRA adapters are not additive deltas");
  if (const auto* v = config.find("fan_in_fan_out"); v && v->as_bool())
    return refuse("fan_in_fan_out (transposed) adapters are not supported");
  if (const auto* v = config.find("bias");
      v && v->is_string() && v->str() != "none")
    return refuse("trained biases (bias != none) are not supported");
  if (const auto* v = config.find("modules_to_save");
      v && !v->is_null() && !v->empty())
    return refuse("modules_to_save replaces whole modules; not a LoRA delta");
  // PEFT's LoraConfig default.
  const double base_alpha = config.member_double("lora_alpha", 8.0);
  const bool rslora =
      config.find("use_rslora") && config.find("use_rslora")->as_bool();
  const json::Value* alpha_pattern = config.find("alpha_pattern");
  const json::Value* targets = config.find("target_modules");

  // safetensors: u64 header size, JSON header, data.
  if (data->size() < 8)
    return Fail(error_msg, where + ": truncated safetensors"), std::nullopt;
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, data->data(), 8);
  if (header_size > data->size() - 8)
    return Fail(error_msg, where + ": bad safetensors header"), std::nullopt;
  json::Value header;
  try {
    header = json::parse(std::string_view(*data).substr(8, header_size));
  } catch (const std::exception& e) {
    Fail(error_msg, where + ": " + e.what());
    return std::nullopt;
  }
  if (!header.is_object())
    return Fail(error_msg, where + ": bad safetensors header"), std::nullopt;
  const std::size_t base = 8 + header_size;

  struct Module {
    std::optional<SafeTensor> a, b;
  };
  std::map<std::string, Module> modules;
  std::vector<std::string> order;
  for (const auto& [key, value] : header.members()) {
    if (key == "__metadata__")
      continue;
    std::string_view name = key;
    if (name.starts_with("base_model.model."))
      name.remove_prefix(17);
    if (name.find("lora_embedding_") != std::string_view::npos)
      return Fail(error_msg,
                  where + ": embedding LoRA (" + key + ") is not supported"),
             std::nullopt;
    if (name.find("lora_magnitude_vector") != std::string_view::npos)
      return Fail(error_msg, where + ": DoRA tensor " + key), std::nullopt;
    bool is_a = false;
    if (name.ends_with(".lora_A.weight"))
      is_a = true;
    else if (!name.ends_with(".lora_B.weight"))
      return Fail(error_msg, where + ": unexpected tensor " + key),
             std::nullopt;
    const std::string module(name.substr(0, name.size() - 14));
    SafeTensor t;
    t.dtype = value.member_str("dtype");
    if (const auto* shape = value.find("shape"); shape && shape->is_array())
      for (const auto& d : shape->items())
        t.shape.push_back(d.as_size());
    const auto* offsets = value.find("data_offsets");
    if (!offsets || !offsets->is_array() || offsets->size() != 2 ||
        t.shape.size() != 2)
      return Fail(error_msg, where + ": " + key + " is not a 2-D tensor"),
             std::nullopt;
    t.begin = offsets->items()[0].as_size();
    t.end = offsets->items()[1].as_size();
    auto [it, inserted] = modules.try_emplace(module);
    if (inserted)
      order.push_back(module);
    auto& slot = is_a ? it->second.a : it->second.b;
    if (slot)
      return Fail(error_msg, where + ": duplicate tensor " + key), std::nullopt;
    slot = std::move(t);
  }

  LoraAdapter adapter;
  adapter.format = LoraFormat::kPeft;
  // Per schema matrix: its target, filled module by module.
  std::map<std::size_t, std::size_t> target_of;
  std::vector<std::vector<bool>> seen_experts;
  for (const auto& module : order) {
    const auto& m = modules[module];
    if (!m.a || !m.b)
      return Fail(error_msg, where + ": " + module + " lacks its lora_" +
                                 (m.a ? "B" : "A")),
             std::nullopt;
    if (targets && targets->is_array()) {
      bool listed = false;
      for (const auto& t : targets->items())
        listed = listed || ModuleMatches(module, t.str());
      if (!listed)
        return Fail(error_msg,
                    where + ": module " + module + " is not in target_modules"),
               std::nullopt;
    }
    const auto mapped = schema.FindPeftModule(module);
    if (!mapped)
      return Fail(error_msg, where + ": module " + module +
                                 " has no tensor in the " +
                                 schema.architecture() + " schema"),
             std::nullopt;
    const SchemaMatrix& matrix = schema.matrices()[mapped->matrix];
    const auto rank = static_cast<std::uint32_t>(m.a->shape[0]);
    if (rank == 0 || m.a->shape[0] != rank || m.a->shape[1] != matrix.in ||
        m.b->shape[1] != rank || m.b->shape[0] != matrix.out)
      return Fail(error_msg, where + ": " + module + " shapes A [" +
                                 std::to_string(m.a->shape[0]) + ", " +
                                 std::to_string(m.a->shape[1]) + "], B [" +
                                 std::to_string(m.b->shape[0]) + ", " +
                                 std::to_string(m.b->shape[1]) +
                                 "] do not fit " + matrix.tensor + " [" +
                                 std::to_string(matrix.out) + ", " +
                                 std::to_string(matrix.in) + "]"),
             std::nullopt;
    double alpha = base_alpha;
    // The first matching key, as PEFT's get_pattern_key.
    if (alpha_pattern && alpha_pattern->is_object())
      for (const auto& [key, value] : alpha_pattern->members())
        if (ModuleMatches(module, key) && value.is_number()) {
          alpha = value.as_double();
          break;
        }
    // As PEFT: alpha / rank (rsLoRA: / sqrt(rank)); alpha 0 scales by 0.
    const float scale = static_cast<float>(
        alpha / (rslora ? std::sqrt(double(rank)) : double(rank)));
    std::vector<float> a, b;
    if (!SafeToFloat(*m.a, *data, base, &a) ||
        !SafeToFloat(*m.b, *data, base, &b))
      return Fail(error_msg,
                  where + ": " + module + " halves must be F32, F16 or BF16"),
             std::nullopt;
    if (!AllFinite(a) || !AllFinite(b))
      return Fail(error_msg, where + ": " + module + " has non-finite values"),
             std::nullopt;
    if (!mapped->expert) {
      if (target_of.contains(mapped->matrix))
        return Fail(error_msg,
                    where + ": two modules map onto " + matrix.tensor),
               std::nullopt;
      LoraTarget t;
      t.tensor = matrix.tensor;
      t.rank = rank;
      t.in = matrix.in;
      t.out = matrix.out;
      t.experts = matrix.experts;
      t.scale = scale;
      if (matrix.experts != 0) {
        // One pair for every expert: replicate.
        t.a.reserve(a.size() * matrix.experts);
        t.b.reserve(b.size() * matrix.experts);
        for (std::uint32_t e = 0; e < matrix.experts; ++e) {
          t.a.insert(t.a.end(), a.begin(), a.end());
          t.b.insert(t.b.end(), b.begin(), b.end());
        }
      } else {
        t.a = std::move(a);
        t.b = std::move(b);
      }
      target_of[mapped->matrix] = adapter.targets.size();
      seen_experts.emplace_back();
      adapter.targets.push_back(std::move(t));
      continue;
    }
    const auto expert = *mapped->expert;
    if (expert >= matrix.experts)
      return Fail(error_msg, where + ": " + module + " names expert " +
                                 std::to_string(expert) + " of " +
                                 std::to_string(matrix.experts)),
             std::nullopt;
    auto it = target_of.find(mapped->matrix);
    if (it == target_of.end()) {
      LoraTarget t;
      t.tensor = matrix.tensor;
      t.rank = rank;
      t.in = matrix.in;
      t.out = matrix.out;
      t.experts = matrix.experts;
      // Experts may differ in alpha: each expert's scale goes into its B.
      t.scale = 1.0f;
      t.a.assign(std::size_t{matrix.experts} * rank * matrix.in, 0.0f);
      t.b.assign(std::size_t{matrix.experts} * matrix.out * rank, 0.0f);
      it = target_of.emplace(mapped->matrix, adapter.targets.size()).first;
      seen_experts.emplace_back(matrix.experts, false);
      adapter.targets.push_back(std::move(t));
    }
    auto& t = adapter.targets[it->second];
    auto& seen = seen_experts[it->second];
    if (seen.empty() || t.rank != rank)
      return Fail(error_msg, where + ": " + module +
                                 " conflicts with another module of " +
                                 matrix.tensor +
                                 " (dense and per-expert, "
                                 "or a different rank)"),
             std::nullopt;
    if (seen[expert])
      return Fail(error_msg, where + ": two modules map onto expert " +
                                 std::to_string(expert) + " of " +
                                 matrix.tensor),
             std::nullopt;
    seen[expert] = true;
    std::copy(a.begin(), a.end(),
              t.a.begin() + std::size_t{expert} * rank * matrix.in);
    for (std::size_t i = 0; i < b.size(); ++i)
      t.b[std::size_t{expert} * matrix.out * rank + i] = b[i] * scale;
  }
  if (adapter.targets.empty()) {
    Fail(error_msg, where + " has no LoRA tensors");
    return std::nullopt;
  }
  crypto::Sha256Hasher hash;
  const std::string_view tag = "gufo-peft-lora-v1\n";
  hash.Update(Bytes(tag));
  const auto config_digest = crypto::Sha256Hex(Bytes(*config_text));
  const auto data_digest = crypto::Sha256Hex(Bytes(*data));
  hash.Update(Bytes(config_digest));
  hash.Update(Bytes("\n"));
  hash.Update(Bytes(data_digest));
  adapter.identity = hash.FinishHex();
  return adapter;
}

std::optional<LoraAdapter> LoadLora(const std::filesystem::path& path,
                                    const AdaptationSchema& schema,
                                    std::string* error_msg) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec) ||
      path.extension() == ".safetensors")
    return LoadPeftLora(path, schema, error_msg);
  return LoadGgufLora(path, schema.architecture(), error_msg);
}

std::optional<std::vector<ResolvedTarget>> ResolveLora(
    const LoraAdapter& adapter, const AdaptationSchema& schema,
    std::string* error_msg) {
  std::vector<ResolvedTarget> out;
  for (const auto& t : adapter.targets) {
    const auto* m = schema.FindTensor(t.tensor);
    if (!m) {
      Fail(error_msg, "LoRA target " + t.tensor + " is not a tensor of " +
                          schema.architecture());
      return std::nullopt;
    }
    if (t.in != m->in || t.out != m->out || t.experts != m->experts) {
      Fail(error_msg,
           "LoRA target " + t.tensor + " is [" + std::to_string(t.experts) +
               "][" + std::to_string(t.out) + "][" + std::to_string(t.in) +
               "], the model's [" + std::to_string(m->experts) + "][" +
               std::to_string(m->out) + "][" + std::to_string(m->in) + "]");
      return std::nullopt;
    }
    if (!m->adaptable) {
      Fail(error_msg, "LoRA target " + t.tensor + " (" +
                          std::string(RoleName(m->id.role)) +
                          ") has no runtime hook in " + schema.architecture());
      return std::nullopt;
    }
    if (t.rank == 0 || t.rank > kMaxLoraRank) {
      Fail(error_msg, "LoRA target " + t.tensor + " has rank " +
                          std::to_string(t.rank) + "; at most " +
                          std::to_string(kMaxLoraRank) + " is supported");
      return std::nullopt;
    }
    out.push_back({&t, m});
  }
  return out;
}

}  // namespace gufo::adapt
