#ifndef GUFO_MODELS_QWEN4EXP_NATIVE_WEIGHTS_HPP_
#define GUFO_MODELS_QWEN4EXP_NATIVE_WEIGHTS_HPP_

#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/quant/exl3/checkpoint.hpp"
#include "src/core/quant/exl3/weight_storage.hpp"
#include "src/models/qwen4exp/weights.hpp"

namespace gufo::models::qwen4exp {

struct Exl3Storage : quant::exl3::WeightStorage {
  std::shared_ptr<quant::exl3::Checkpoint> hc_q8;
};

using quant::exl3::BindExl3LinearBank;
using quant::exl3::Exl3MatVec;

/// Load optional hc_q8/ only when complete and bound to this pack.
void PrepareExl3HcQ8(Exl3Storage& storage, const Config& config,
                     const std::filesystem::path& model);
/// Applies `mode` to the pack's calibrated HC sidecar: q8-calibrated loads it
/// through PrepareExl3HcQ8 and throws when it is absent or invalid; fp16 and
/// q8 never read it, present or not.
void ApplyExl3HcMode(Exl3Storage& storage, const Config& config,
                     const std::filesystem::path& model, HcMode mode);

/// Prefer in-shard MTP mixer operands. A patch supplies missing tensors;
/// overlapping operands must have identical dtype, shape and payload bytes.
void PrepareExl3MtpMixer(Exl3Storage& storage, const Config& config,
                         const std::filesystem::path& patch = {});

/// Binds the native EXL3 pack directory `path` whose metadata
/// OpenArtifactMetadata built. Header/metadata validation only; projection
/// payloads remain demand mapped.
/// `hc_mode` selects the mixers' weights (ApplyExl3HcMode).
[[nodiscard]] std::optional<ModelWeights> LoadExl3Model(
    const std::filesystem::path& path, const core::GgufReader& metadata,
    HcMode hc_mode, std::string* error);
/// The MTP block of the same native pack as `trunk`.
[[nodiscard]] std::optional<MtpWeights> LoadExl3Mtp(
    const std::filesystem::path& path, const core::GgufReader& metadata,
    const ModelWeights& trunk, std::string* error);

/// Grouped Hugging Face V head -> tiled runtime head.
[[nodiscard]] std::uint32_t Exl3VHeadDestination(std::uint32_t index,
                                                 std::uint32_t head_dim,
                                                 const Config& config);
}  // namespace gufo::models::qwen4exp
#endif
