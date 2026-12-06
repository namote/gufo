#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_DEVICE_MODEL_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/device.hpp"
#include "src/models/qwen4exp/weights.hpp"

namespace gufo::models::qwen4exp::rocm {

/// One resident GGUF weight or compressed EXL3 descriptor bank.
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};

  const quant::exl3::DeviceLinear* exl3{nullptr};  ///< Stable host descriptors.
  const quant::exl3::DeviceLinear* device_exl3{nullptr};
  std::uint32_t output_begin{0};

  const quant::exl3::ExpertFormat* exl3_format{nullptr};

  operator quant::exl3::ExpertBank() const noexcept {
    return {exl3, device_exl3, cols, rows, experts, exl3_format};
  }

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
};

struct DeviceMixer {
  DeviceTensor norm;
  DeviceTensor down;
  DeviceTensor up;
  DeviceTensor inject;
  /// The Q8_0 down weights of the EXL3 W8A8 / Q8_0 GEMV down projections:
  /// under --hc-mode q8 the F16 `down` quantized at load (ggml's Q8_0
  /// rounding), and `up` replaced by its Q8_0 quantization the same way;
  /// under q8-calibrated the sidecar's pair. Empty under fp16, where `down`
  /// and `up` stay F16.
  DeviceTensor down_q8;
};

struct DeviceLayer {
  bool linear{false};
  DeviceMixer hc_attn;
  DeviceMixer hc_ffn;

  DeviceTensor ssm_qkv, ssm_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  /// qkv and gate rows stacked ([hidden -> conv channels + value dim]) when
  /// both are Q8_0; then ssm_qkv/ssm_gate are empty.
  DeviceTensor ssm_in;
  /// alpha and beta rows stacked: [hidden -> 2 * v_heads] F16.
  DeviceTensor ssm_alpha_beta;
  DeviceTensor attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm,
      indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  /// [q|gate ; k ; v] rows stacked when all are Q8_0; then attn_q/k/v are
  /// empty.
  DeviceTensor attn_qkv;
  DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  /// Router rows followed by the shared-expert gate row:
  /// [hidden -> num_experts + 1] F16.
  DeviceTensor router;
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps, shexp_gate, shexp_up,
      shexp_down;
  DeviceTensor nextn_enorm, nextn_hnorm, nextn_fc_embedding, nextn_fc_hidden;
  DeviceMixer nextn_head;

  operator quant::exl3::ExpertMlp() const noexcept {
    return {ffn_gate_exps, ffn_up_exps, ffn_down_exps};
  }
};

/// The trunk (and optionally the MTP draft block) uploaded to the GPU. The
/// n-gram table is never uploaded: it is read from disk per token.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Streams tensors from the same open files used to bind their metadata.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const core::GgufReader& reader,
      const MtpWeights* mtp, const core::GgufReader* mtp_reader,
      std::string* error_msg = nullptr);

  const Config& config() const noexcept { return config_; }
  const DeviceTensor& token_embd() const noexcept { return token_embd_; }
  const DeviceTensor& output() const noexcept { return output_; }
  /// The output head as stored when it is Q6_K and the native Q6_K kernel
  /// reads it (route::UploadEncoding::kNativeQ6K). Every target-logit path
  /// reads this tensor. With an MTP head loaded
  /// (route::NeedsQ8DraftHeadCopy), output() is a separate Q8_0 re-encoding
  /// for the draft tables and the Q4_K draft copy; without one, output() is
  /// this same tensor. Empty for any other head format.
  const DeviceTensor& output_q6k() const noexcept { return output_q6k_; }
  /// The leading output() rows the MTP draft head scores (see
  /// draft_vocab.hpp): a Q4_K copy of an EXL3 or Q8_0 head
  /// (has_draft_copy()), else those rows in place; empty when the draft
  /// projects the full vocabulary.
  const DeviceTensor& draft_output() const noexcept { return draft_output_; }
  /// Whether draft_output() is the Q4_K copy (SetDraftVocab).
  [[nodiscard]] bool has_draft_copy() const noexcept {
    return draft_copy_bytes_ != 0;
  }
  /// A two-bit sketch of the Q4_K copy (SketchQ4K, 2.25 bits per weight),
  /// read by the greedy drafts that only need the rows near the argmax
  /// exact (Executor::DraftLogits); codes == nullptr without one.
  struct DraftSketch {
    const void* codes{nullptr};  ///< DraftSketchGroup (kernels.hpp)
    const std::uint8_t* scales{nullptr};
    const float* row_scales{nullptr};
  };
  const DraftSketch& draft_sketch() const noexcept { return draft_sketch_; }
  /// Special tokens above the prefix: the first rows of each session's
  /// draft table.
  std::span<const std::int32_t> draft_specials() const noexcept {
    return draft_specials_;
  }
  /// Bytes of one output() row.
  std::size_t output_row_bytes() const noexcept {
    return output_.rows == 0 ? 0 : output_bytes_ / output_.rows;
  }
  /// Drafts score output() rows [0, prefix_rows) plus a per-session table
  /// that starts with `specials`. The prefix rows of an EXL3 or Q8_0 head
  /// are converted to a GGML Q4_K copy once, here (draft_output() then has
  /// type kQ4_K and no EXL3 descriptor), with its two-bit sketch beside it;
  /// the table rows keep the head; other heads are scored in place. Draft
  /// proposals only
  /// steer speculation: the target still verifies every token, so greedy
  /// text is unchanged. Sampled text can differ: a smaller head changes
  /// acceptance, and so the later random draws.
  [[nodiscard]] bool SetDraftVocab(std::uint32_t prefix_rows,
                                   std::vector<std::int32_t> specials,
                                   std::string* error_msg);
  /// Frees the Q4_K draft head copy and its sketch, so drafts read the
  /// head's prefix in place, when the sessions would not fit beside them.
  /// Only before any executor pass or session uses them. Returns the bytes
  /// freed.
  std::size_t ReleaseDraftHeadCopy() noexcept;
  /// Bytes ReleaseDraftHeadCopy would free (copy and sketch), or 0 without
  /// a copy.
  [[nodiscard]] std::size_t DraftHeadCopyBytes() const noexcept;
  const DeviceMixer& hc_head() const noexcept { return hc_head_; }
  const std::vector<DeviceLayer>& layers() const noexcept { return layers_; }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  const DeviceLayer& mtp() const noexcept { return mtp_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// Widest K among the BF16/F16 matrices (activation staging for hipBLAS).
  [[nodiscard]] std::size_t max_half_cols() const noexcept {
    return max_half_cols_;
  }
  /// Widest K among the Q8_0 matrices (decode activation quantization).
  [[nodiscard]] std::size_t max_q8_cols() const noexcept {
    return max_q8_cols_;
  }

private:
  DeviceModel() = default;
  friend struct ExecutorTestAccess;
  /// Sketches the Q4_K draft copy (draft_sketch()); skipped on failure.
  void BuildDraftSketch() noexcept;

  Config config_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  DeviceTensor output_q6k_;
  std::size_t output_bytes_{0};
  DeviceTensor draft_output_;
  std::size_t draft_copy_bytes_{0};  ///< draft_output_.data's allocation
  DraftSketch draft_sketch_;
  std::size_t draft_sketch_bytes_{0};  ///< draft_sketch_.codes' allocation
  std::vector<std::int32_t> draft_specials_;
  DeviceMixer hc_head_;
  std::vector<DeviceLayer> layers_;
  DeviceLayer mtp_;
  bool has_mtp_{false};
  std::vector<void*> allocations_;
  std::deque<std::vector<quant::exl3::DeviceLinear>> exl3_linears_;
  std::size_t bytes_{0};
  std::size_t max_half_cols_{1};
  std::size_t max_q8_cols_{32};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_RUNTIME_DEVICE_MODEL_HPP_
