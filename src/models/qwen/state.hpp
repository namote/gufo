#ifndef GUFO_MODELS_QWEN_STATE_HPP_
#define GUFO_MODELS_QWEN_STATE_HPP_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/model_config.hpp"

namespace gufo::models {

/// Host copy of an EXL3 projection in the GGUF layout (block-permuted).
struct QwenExl3HostLinear {
  std::string gguf_name;
  std::vector<std::uint16_t> trellis;
  std::vector<std::uint16_t> suh;
  std::vector<std::uint16_t> svh;
  quant::exl3::DeviceLinear view;  // pointers into the vectors above
};

/// Owner of the EXL3 projections the layer refs' `exl3` descriptors point
/// into: the host copies after loading, then one device allocation after
/// upload (which replaces the host storage). Neither vector is resized after
/// the refs are bound.
struct QwenExl3Storage {
  std::vector<QwenExl3HostLinear> host;
  std::vector<quant::exl3::DeviceLinear> device;
  /// The device allocation `device` points into; its deleter frees it.
  std::shared_ptr<void> device_buffer;
  std::size_t device_bytes = 0;
};

/// Non-owning reference to a mapped tensor. Consumers validate the exact
/// formats supported for each tensor role.
struct QwenTensorRef {
  const void* data = nullptr;
  core::GgmlType type = core::GgmlType::kF32;
  std::size_t num_elements = 0;
  /// Bytes available from `data` to the end of its mapped storage region.
  /// Synthetic/in-process tensors default to unbounded trusted storage.
  std::size_t available_bytes = std::numeric_limits<std::size_t>::max();
  /// Set for an EXL3 projection (src/models/qwen/exl3_weights.hpp): `data`
  /// is then its trellis and `type` carries no meaning; consumers branch on
  /// this before looking at `type`.
  const quant::exl3::DeviceLinear* exl3 = nullptr;

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr || num_elements == 0;
  }

  [[nodiscard]] std::size_t EncodedSizeBytes() const noexcept {
    return gufo::quant::EncodedSizeBytes(type, num_elements);
  }

  [[nodiscard]] bool FitsAvailableStorage() const noexcept {
    const std::size_t encoded_bytes = EncodedSizeBytes();
    return encoded_bytes != 0 && encoded_bytes <= available_bytes;
  }

  [[nodiscard]] float Get(std::size_t index) const noexcept {
    if (type == core::GgmlType::kF32) {
      return static_cast<const float*>(data)[index];
    }
    if (type == core::GgmlType::kBF16) {
      const auto u16 = static_cast<const std::uint16_t*>(data)[index];
      const std::uint32_t u32 = static_cast<std::uint32_t>(u16) << 16;
      float f = 0.0F;
      std::memcpy(&f, &u32, sizeof(float));
      return f;
    }
    if (type == core::GgmlType::kF16) {
      return gufo::quant::Fp16ToFloat(
          static_cast<const std::uint16_t*>(data)[index]);
    }
    if (type == core::GgmlType::kQ8_K) {
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const gufo::quant::block_q8_K*>(data) + block_idx;
      return block->d * static_cast<float>(block->qs[pos]);
    }
    if (type == core::GgmlType::kQ8_0) {
      // Q8_0 block: fp16 scale + 32 int8 values (QK=32, 34 bytes).
      constexpr std::size_t kBlockSize = 32;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const gufo::quant::block_q8_0*>(data) + block_idx;
      return gufo::quant::Fp16ToFloat(block->d) *
             static_cast<float>(block->qs[pos]);
    }
    if (type == core::GgmlType::kQ3_K || type == core::GgmlType::kQ4_K ||
        type == core::GgmlType::kQ5_K || type == core::GgmlType::kQ6_K) {
      // QK=256 block-packed matmul weights. Dequantize the containing block via
      // the canonical (parity-tested) full-row dequant helpers, then index into
      // it. Previously this fell through to a silent 0.0F.
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const std::size_t block_bytes =
          type == core::GgmlType::kQ3_K   ? sizeof(gufo::quant::block_q3_K)
          : type == core::GgmlType::kQ4_K ? sizeof(gufo::quant::block_q4_K)
          : type == core::GgmlType::kQ5_K ? sizeof(gufo::quant::block_q5_K)
                                          : sizeof(gufo::quant::block_q6_K);
      const auto* block_ptr =
          static_cast<const std::uint8_t*>(data) + block_idx * block_bytes;
      float block_buf[kBlockSize];
      switch (type) {
        case core::GgmlType::kQ3_K:
          gufo::quant::DequantizeQ3_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ4_K:
          gufo::quant::DequantizeQ4_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ5_K:
          gufo::quant::DequantizeQ5_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ6_K:
          gufo::quant::DequantizeQ6_K(block_ptr, block_buf, kBlockSize);
          break;
        default:
          break;
      }
      return block_buf[pos];
    }
    // Unsupported (or non-block-aligned) type: fail loudly instead of silently
    // returning 0.0F.
    assert(false && "QwenTensorRef::Get: unsupported GgmlType");
    std::abort();
  }

  [[nodiscard]] std::span<const float> AsFloatSpan() const noexcept {
    if (type == core::GgmlType::kF32 && data != nullptr) {
      return {static_cast<const float*>(data), num_elements};
    }
    return {};
  }
};

/// Sign vectors of one layer's rotated input groups. Bit j of word w set
/// means element 32·w + j of the group input is negated before the 128-point
/// Hadamard transform. Null means the group is not rotated.
struct QwenLayerRotation {
  const std::uint32_t* attn_in = nullptr;      // attn_norm output
  const std::uint32_t* ssm_out_in = nullptr;   // SSM norm + gate output
  const std::uint32_t* attn_out_in = nullptr;  // gated attention output
  const std::uint32_t* ffn_in = nullptr;       // post_attention_norm output
  const std::uint32_t* ffn_down_in = nullptr;  // SwiGLU output
};

/// Tensor weight references for a single transformer layer block (Linear SSM or
/// Full Attention).
struct QwenLayerWeights {
  bool is_full_attention = false;

  // Common Layer Norms
  QwenTensorRef attn_norm;
  QwenTensorRef ffn_norm;

  // Full Attention Weights (every 4th block)
  QwenTensorRef attn_q;
  QwenTensorRef attn_k;
  QwenTensorRef attn_v;
  QwenTensorRef attn_output;
  QwenTensorRef attn_q_norm;
  QwenTensorRef attn_k_norm;

  // Linear Attention / SSM Weights (3 of 4 blocks)
  QwenTensorRef attn_qkv;
  QwenTensorRef attn_gate;
  QwenTensorRef ssm_a;
  QwenTensorRef ssm_conv1d;
  QwenTensorRef ssm_dt;
  QwenTensorRef ssm_alpha;
  QwenTensorRef ssm_beta;
  QwenTensorRef ssm_norm;
  QwenTensorRef ssm_out;

  // Feed Forward Network
  QwenTensorRef ffn_gate;
  QwenTensorRef ffn_up;
  QwenTensorRef ffn_down;

  // Packed input-rotation signs per input group (src/core/quant/rotation.hpp),
  // null when the group is not rotated. Groups of the same input width share
  // one vector (prism.hadamard). Host pointers after LoadFromGguf; the HIP
  // model rebinds them to its device copy.
  QwenLayerRotation rotation;
};

/// Full model tensor references mapped directly from GGUF storage.
struct QwenModelWeights {
  models::qwen::ModelConfig config;
  QwenTensorRef token_embd;
  std::vector<QwenLayerWeights> layers;
  QwenTensorRef output_norm;
  QwenTensorRef output;
  /// Rotation signs of the output head input (output_norm output), or null.
  const std::uint32_t* head_in_rotation = nullptr;
  /// Owns the host copy of every packed sign vector the layer pointers use.
  std::shared_ptr<const std::vector<std::uint32_t>> rotation_signs;
  /// Rotated input groups, e.g. "attn_in, ffn_in"; empty when unrotated.
  std::string rotated_groups;
  /// Host copies of ssm_alpha/ssm_beta folded into the rotated attn_in basis
  /// at load (the file keeps them unrotated); the layer refs point into it.
  std::shared_ptr<const std::vector<std::uint8_t>> folded_weights;
  std::size_t folded_bytes = 0;
  /// Owns the EXL3 projections the layer refs' `exl3` pointers use (null for
  /// GGUF checkpoints).
  std::shared_ptr<const QwenExl3Storage> exl3_storage;
  double fold_seconds = 0.0;

  [[nodiscard]] bool IsRotated() const noexcept {
    return !rotated_groups.empty();
  }

  /// Loads and binds weights from a GgufReader. `projections` (EXL3 loading)
  /// supplies tensors the reader does not hold, by GGUF name.
  [[nodiscard]] static std::optional<QwenModelWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr,
      const std::vector<std::pair<std::string, QwenTensorRef>>* projections =
          nullptr);
};

/// Contiguous Key-Value Cache for auto-regressive generation.
class QwenKvCache {
public:
  QwenKvCache(std::uint32_t num_layers, std::uint32_t num_kv_heads,
              std::uint32_t max_context, std::uint32_t head_dim);

  void Reset() noexcept { current_pos_ = 0; }
  [[nodiscard]] std::uint32_t GetCurrentPos() const noexcept {
    return current_pos_;
  }
  void AdvancePos() noexcept { ++current_pos_; }

  [[nodiscard]] std::span<float> GetKeySlice(std::uint32_t layer,
                                             std::uint32_t kv_head,
                                             std::uint32_t pos) noexcept;
  [[nodiscard]] std::span<const float> GetKeySlice(
      std::uint32_t layer, std::uint32_t kv_head,
      std::uint32_t pos) const noexcept;

  [[nodiscard]] std::span<float> GetValueSlice(std::uint32_t layer,
                                               std::uint32_t kv_head,
                                               std::uint32_t pos) noexcept;
  [[nodiscard]] std::span<const float> GetValueSlice(
      std::uint32_t layer, std::uint32_t kv_head,
      std::uint32_t pos) const noexcept;

private:
  std::uint32_t num_layers_;
  std::uint32_t num_kv_heads_;
  std::uint32_t max_context_;
  std::uint32_t head_dim_;
  std::uint32_t current_pos_{0};
  std::vector<float> k_data_;
  std::vector<float> v_data_;
};

/// Preallocated activation scratch arena for zero-heap-allocation decode
/// passes.
struct QwenScratchArena {
  explicit QwenScratchArena(const models::qwen::ModelConfig& config);

  std::vector<float> buffer;
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> attn_scores;
  std::span<float> attn_out;
  std::span<float> mlp_gate;
  std::span<float> mlp_up;
  std::span<float> mlp_act;
  std::span<float> mlp_out;
  std::span<float> ssm_qkv;
  std::span<float> ssm_gate;
  std::span<float> ssm_out_buf;
  std::span<float> logits;
};

}  // namespace gufo::models

#endif  // GUFO_MODELS_QWEN_STATE_HPP_
