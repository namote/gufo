#ifndef GUFO_CORE_ADAPT_LORA_ADAPTER_HPP_
#define GUFO_CORE_ADAPT_LORA_ADAPTER_HPP_

// LoRA adapters for the per-session additive layer (plan/shared/survey/host.md
// section 3.2.1). Two file formats load into one in-memory form keyed by the
// model's GGUF tensor names:
//  - llama.cpp GGUF LoRA (`general.type = adapter`, `adapter.type = lora`),
//    started from the ds41 branch's core/lora_adapter (b8973ccb0);
//  - PEFT safetensors (`adapter_config.json` + `adapter_model.safetensors`),
//    whose module paths map onto tensor names through the model's
//    AdaptationSchema.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/schema.hpp"

namespace gufo::adapt {

/// One LoRA target. For base tensor W ([out][in], or [experts][out][in])
/// the delta is scale * B (A x) with A [rank][in] and B [out][rank] (one
/// pair per expert), scale = alpha / rank (alpha / sqrt(rank) for rsLoRA;
/// 1 when a GGUF file has no alpha, as llama.cpp). The run-time scale of a
/// request multiplies it.
struct LoraTarget {
  std::string tensor;  ///< the base tensor, e.g. "blk.3.attn_output.weight"
  std::uint32_t rank = 0;
  std::uint32_t in = 0;
  std::uint32_t out = 0;
  std::uint32_t experts = 0;  ///< 0 for a dense matrix
  float scale = 1.0f;
  std::vector<float> a;  ///< [max(experts, 1)][rank][in]
  std::vector<float> b;  ///< [max(experts, 1)][out][rank]
};

enum class LoraFormat : std::uint8_t { kGguf, kPeft };

struct LoraAdapter {
  /// SHA-256 over the file bytes (GGUF: core::GgufIdentityHex; PEFT: the
  /// config and the safetensors file), 64 hex characters.
  std::string identity;
  LoraFormat format = LoraFormat::kGguf;
  std::vector<LoraTarget> targets;  ///< file order; one per base tensor
  [[nodiscard]] const LoraTarget* Find(std::string_view tensor) const;
};

/// Largest rank the device kernels accept (src/kernels/rocm/adapt/lora.hpp).
inline constexpr std::uint32_t kMaxLoraRank = 128;

/// Loads a llama.cpp GGUF LoRA for `architecture` (its
/// general.architecture must match): F32, F16 or BF16 halves, as F32.
[[nodiscard]] std::optional<LoraAdapter> LoadGgufLora(
    const std::filesystem::path& path, std::string_view architecture,
    std::string* error_msg = nullptr);

/// Loads a PEFT LoRA from `path`: a directory holding adapter_config.json and
/// adapter_model.safetensors, or the safetensors file itself (the config
/// beside it). Every module maps onto `schema` (FindPeftModule); per-expert
/// modules stack into the expert dimension with zero halves for experts the
/// file omits. Refuses DoRA, fan_in_fan_out, bias training, modules_to_save
/// and embedding LoRA, which are not additive matrix deltas.
[[nodiscard]] std::optional<LoraAdapter> LoadPeftLora(
    const std::filesystem::path& path, const AdaptationSchema& schema,
    std::string* error_msg = nullptr);

/// GGUF (a `.gguf` file) or PEFT (a directory or a `.safetensors` file).
[[nodiscard]] std::optional<LoraAdapter> LoadLora(
    const std::filesystem::path& path, const AdaptationSchema& schema,
    std::string* error_msg = nullptr);

/// A target resolved onto the schema.
struct ResolvedTarget {
  const LoraTarget* target = nullptr;
  const SchemaMatrix* matrix = nullptr;
};

/// Maps every target of `adapter` onto `schema`: the tensor must exist with
/// the same in/out/experts, be adaptable (have a runtime hook) and have rank
/// at most kMaxLoraRank. Returns nullopt with *error_msg set otherwise. The
/// result points into `adapter` and `schema`.
[[nodiscard]] std::optional<std::vector<ResolvedTarget>> ResolveLora(
    const LoraAdapter& adapter, const AdaptationSchema& schema,
    std::string* error_msg = nullptr);

/// IEEE binary16 / bfloat16 bits to float (host).
[[nodiscard]] float HalfBitsToFloat(std::uint16_t h) noexcept;
[[nodiscard]] float Bf16BitsToFloat(std::uint16_t h) noexcept;

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_LORA_ADAPTER_HPP_
