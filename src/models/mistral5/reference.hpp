#ifndef GUFO_MODELS_MISTRAL5_REFERENCE_HPP_
#define GUFO_MODELS_MISTRAL5_REFERENCE_HPP_

// F32 CPU reference of Mistral 5 (NemoChonk), built from the model's own
// definition: wide residual, GDP, sparse MQA with its indexer, latent
// shortcut MoE, dense FFN, output head and the MTP module. It reads the
// mapped checkpoint (CheckpointWeights) in place and decodes each weight row
// when a product needs it. Accuracy oracle for every later path; not a serving
// path.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/mistral5/checkpoint_weights.hpp"
#include "src/models/mistral5/config.hpp"
#include "src/models/mistral5/reference_ops.hpp"

namespace gufo::models::mistral5 {

struct ImagePixels;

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
  Reference(const CheckpointWeights& weights, ReferenceOptions options);

  /// Normalized pixels to one text-width embedding per merged cell.
  [[nodiscard]] std::vector<float> EncodeImage(const ImagePixels& image);

  /// Runs `token` at the next position; `logits` (vocab floats) receives the
  /// next-token logits.
  void Step(std::int32_t token, std::span<float> logits,
            std::span<const float> image_row = {});
  /// The final post-norm hidden of the last Step (MTP depth-1 input).
  [[nodiscard]] std::span<const float> Hidden() const noexcept {
    return hidden_;
  }

  /// One MTP application: `token` with `h_prev` (the target's Hidden() at
  /// depth 1, the previous h_out after). Appends to the MTP caches.
  void MtpStep(std::int32_t token, std::span<const float> h_prev,
               std::span<float> logits, std::span<float> h_out,
               std::span<const float> image_row = {});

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
  void Embed(std::int32_t token, std::span<float> out,
             std::span<const float> image_row);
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

  const CheckpointWeights& w_;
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
