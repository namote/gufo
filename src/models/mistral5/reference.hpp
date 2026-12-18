#ifndef GUFO_MODELS_MISTRAL5_REFERENCE_HPP_
#define GUFO_MODELS_MISTRAL5_REFERENCE_HPP_

// F32 CPU reference of Mistral 5 (NemoChonk), built from the model's own
// definition: wide residual, GDP, sparse MQA with its indexer, latent
// shortcut MoE, dense FFN, output head and the MTP module. It reads the
// mapped checkpoint in place and decodes each weight row when a product
// needs it. Accuracy oracle for every later path; not a serving path.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/mapped_safetensors.hpp"
#include "src/core/weights/safetensors_index.hpp"
#include "src/models/mistral5/config.hpp"
#include "src/models/mistral5/reference_ops.hpp"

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

/// Whether every shard named by the index holds the payload its header
/// declares (a checkpoint still downloading does not). `why` names the
/// first short shard.
bool CheckpointComplete(const std::filesystem::path& directory,
                        std::string* why = nullptr);

/// The checkpoint mapped read-only and bound through the weight map.
class ReferenceWeights {
public:
  /// Throws std::runtime_error when the directory is not a complete
  /// checkpoint matching this package's weight map.
  static std::unique_ptr<ReferenceWeights> Open(
      const std::filesystem::path& directory);

  Config config;
  Linear embedding, output;
  std::vector<float> final_norm, readout;
  std::vector<BlockWeights> blocks;
  std::unique_ptr<MtpWeights> mtp;

private:
  std::vector<core::MappedSafetensors> shards_;
};

struct ReferenceOptions {
  /// Quantize "MXFP8" weights to e4m3 with their qscale (definition); off
  /// uses the stored BF16 values.
  bool mxfp8_weights{true};
  /// Dynamic MXFP8 on the inputs of the "MXFP8" linears.
  bool mxfp8_activations{false};
  cpu::NibbleOrder nibbles{cpu::NibbleOrder::kLowFirst};
  /// Round each residual read to BF16 before its RMSNorm (definition).
  bool bf16_read_mix{true};
  /// Round the residual streams to BF16 after every write (vLLM storage).
  bool bf16_streams{false};
  /// Where the config asks for an FP8 KV cache, round each cached K and V
  /// to e4m3 with a power-of-two scale per 128 values (the rule of the
  /// MXFP8 activations); off keeps F32.
  bool fp8_kv_cache{false};
  unsigned threads{0};  ///< 0: every hardware thread.
};

/// One session of the reference: Step consumes the next token.
class Reference {
public:
  Reference(const ReferenceWeights& weights, ReferenceOptions options);

  /// Runs `token` at the next position; `logits` (vocab floats) receives the
  /// next-token logits.
  void Step(std::int32_t token, std::span<float> logits);
  /// The final post-norm hidden of the last Step (MTP depth-1 input).
  [[nodiscard]] std::span<const float> Hidden() const noexcept {
    return hidden_;
  }

  /// One MTP application: `token` with `h_prev` (the target's Hidden() at
  /// depth 1, the previous h_out after). Appends to the MTP caches.
  void MtpStep(std::int32_t token, std::span<const float> h_prev,
               std::span<float> logits, std::span<float> h_out);

  [[nodiscard]] std::size_t Position() const noexcept { return position_; }
  [[nodiscard]] std::size_t MtpPosition() const noexcept {
    return mtp_cache_.positions;
  }
  /// Drops MTP cache entries past `length` (rejected drafts).
  void TruncateMtp(std::size_t length);
  void Reset();

private:
  struct AttentionCache {
    std::size_t positions{};
    std::vector<float> k, v, index_k;  ///< [pos][kv], [pos][kv], [pos][dim]
  };
  struct GdpState {
    std::vector<float> history;  ///< [kernel - 1][channels], oldest first
    std::vector<float> state;    ///< [heads][dv][dk]
  };

  void MatVec(const Linear& m, std::span<const float> x, std::span<float> y);
  void Embed(std::int32_t token, std::span<float> out);
  void Read(std::span<const float> logits, std::span<const float> norm,
            std::span<float> out);
  void Write(const Connection& c, std::span<const float> u);
  void Gdp(const GdpWeights& w, GdpState& s, std::span<const float> x,
           std::span<float> out);
  void Attention(const AttentionWeights& w, const Indexer& indexer,
                 AttentionCache& cache, std::span<const float> x,
                 std::span<float> out);
  void Routed(const MoeWeights& w, std::span<const float> x,
              std::span<float> out);
  void Mlp(const Linear& up, const Linear& down, std::span<const float> x,
           std::span<float> out);

  const ReferenceWeights& w_;
  const Config& c_;
  ReferenceOptions options_;
  std::size_t position_{};
  std::vector<float> streams_, hidden_;
  std::vector<GdpState> gdp_;              ///< Per block; empty if not GDP.
  std::vector<AttentionCache> attention_;  ///< Per block.
  AttentionCache mtp_cache_;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_REFERENCE_HPP_
