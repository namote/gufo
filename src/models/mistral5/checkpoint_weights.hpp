#ifndef GUFO_MODELS_MISTRAL5_CHECKPOINT_WEIGHTS_HPP_
#define GUFO_MODELS_MISTRAL5_CHECKPOINT_WEIGHTS_HPP_

// The checkpoint mapped read-only and bound through the weight map: every
// logical tensor as a view of its mapped bytes. The F32 reference reads it
// in place; the device upload encodes each view into its resident format.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/core/mapped_safetensors.hpp"
#include "src/core/weights/safetensors_index.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5 {

/// One mapped weight matrix [rows, cols]: BF16 or F32 values, optionally
/// with an MXFP8 `qscale` (F32 [rows, cols / block]), or packed MXFP4 (U8
/// [rows, cols / 2] with U8 E8M0 `block_scale` [rows, cols / 32]).
struct Linear {
  core::weights::DType dtype{core::weights::DType::kUnknown};
  std::uint64_t rows{}, cols{};
  const std::byte* data{};
  const std::byte* qscale{};
  const std::byte* block_scale{};
};

/// Read/norm/write vectors of one residual connection.
struct Connection {
  std::vector<float> norm, read, write, retention;
};

struct GdpWeights {
  Linear q, k, v, gate, decay, beta, out;
  std::vector<float> conv;  ///< [q|k|v channels][kernel]
  std::vector<float> a_log, dt_bias, norm;
};

struct AttentionWeights {
  Linear q, k, v, out;
  Linear index_q, index_k, index_weights;
  std::vector<float> index_q_norm, index_q_bias, index_k_norm, index_k_bias;
};

struct MoeWeights {
  std::vector<float> shortcut_norm, router_bias, latent_norm;
  Linear router, latent_down, latent_up, shared_up, shared_down;
  std::vector<Linear> expert_up, expert_down;
};

struct BlockWeights {
  Connection mixer, ffn;
  std::vector<float> shortcut_read;  ///< MoE blocks only.
  GdpWeights gdp;
  AttentionWeights attention;
  Linear dense_up, dense_down;
  MoeWeights moe;
};

struct MtpWeights {
  Linear input;
  std::vector<float> norm, norm_embedding, norm_hidden;
  std::vector<float> attention_norm, ffn_norm;
  AttentionWeights attention;
  MoeWeights moe;
};

struct VisionBlockWeights {
  std::vector<float> attention_norm, ffn_norm;
  Linear q, k, v, out, gate, up, down;
};

struct VisionWeights {
  Linear patch, merge, adapter_in, adapter_out;
  std::vector<float> pre_norm, merge_norm;
  std::vector<VisionBlockWeights> layers;
};

/// Whether every shard named by the index holds the payload its header
/// declares (a checkpoint still downloading does not). `why` names the
/// first short shard.
bool CheckpointComplete(const std::filesystem::path& directory,
                        std::string* why = nullptr);

/// The checkpoint mapped read-only and bound through the weight map.
class CheckpointWeights {
public:
  /// Throws std::runtime_error when the directory is not a complete
  /// checkpoint matching this package's weight map.
  static std::unique_ptr<CheckpointWeights> Open(
      const std::filesystem::path& directory);

  Config config;
  Linear embedding, output;
  std::vector<float> final_norm, readout;
  std::vector<BlockWeights> blocks;
  std::unique_ptr<MtpWeights> mtp;
  std::unique_ptr<VisionWeights> vision;

private:
  std::vector<core::MappedSafetensors> shards_;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CHECKPOINT_WEIGHTS_HPP_
