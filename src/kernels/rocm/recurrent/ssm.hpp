#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/recurrent/storage.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/replay.hpp"
namespace gufo::hip {
inline constexpr std::size_t kDefaultSsmReplayRows = 16;

struct SsmReplayCapture {
  float* qkv{nullptr};
  float* alpha{nullptr};
  float* beta{nullptr};
  const std::uint32_t* position{nullptr};
  const std::uint32_t* enabled{nullptr};
  std::size_t capacity{kDefaultSsmReplayRows};
};

/// Source and destination of one recurrent-state pass. The pass that follows a
/// rollback pin reads the pinned buffers and writes the other pair; every
/// other pass updates in place, so `*_in == *_out`. Each kernel loads its
/// state tile before writing the destination.
struct RecurrentStateIo {
  const float* conv_in{nullptr};
  float* conv_out{nullptr};
  const void* recurrent_in{nullptr};
  void* recurrent_out{nullptr};

  [[nodiscard]] static constexpr RecurrentStateIo InPlace(
      float* conv, void* recurrent) noexcept {
    return {conv, conv, recurrent, recurrent};
  }
  /// The in-place view for further launches of the same pass once the first
  /// has written `*_out`.
  [[nodiscard]] constexpr RecurrentStateIo Continued() const noexcept {
    return InPlace(conv_out, recurrent_out);
  }
  [[nodiscard]] constexpr bool Diverges() const noexcept {
    return conv_in != conv_out || recurrent_in != recurrent_out;
  }
};

// Device row ranges and per-session state for a packed decode or verification.
struct RecurrentSequence {
  RecurrentStateIo state;
  SsmReplayCapture replay;
  std::uint32_t row_offset{0};
  std::uint32_t rows{0};
  const float* writer_settings{};
  const float* residual_settings{};
};

/// Captures the raw recurrent inputs for every row in a verification batch so
/// a rejected speculative suffix can restore the checkpoint and replay only
/// the committed SSM transitions.
void LaunchCaptureBatchedSsmReplay(
    const float* qkv, const float* alpha, const float* beta,
    SsmReplayCapture replay_capture, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::size_t qkv_size,
    std::size_t time_step_rank, hipStream_t stream = nullptr);

/// Runs `rows` consecutive verification rows through the conv and DeltaNet
/// recurrence in a single pair of launches. The state advances in token
/// order while keeping its tile resident. A null `out_buf` updates only the
/// recurrent/conv state for replay, omitting query normalization, output dot
/// products and output normalization. `state` names the pass's source and
/// destination buffers; see RecurrentStateIo.
void LaunchSSMConvRecurrenceRows(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, std::uint32_t rows,
    std::size_t projection_row_stride, std::size_t inner_row_stride,
    hipStream_t stream = nullptr, SsmReplayCapture replay_capture = {},
    RecurrentStateStorage state_storage = RecurrentStateStorage::kFp32);

/// Runs independent request states in one pair of launches. Row offsets index
/// the shared projection buffers; each sequence retains its own causal order
/// and replay positions. A single sequence uses the direct rows launcher.
void LaunchSSMConvRecurrenceBatch(
    const float* qkv_in, const float* conv_weights, float* conv_out,
    const float* alpha_buf, const float* beta_buf, const float* ssm_a,
    const float* ssm_dt, const float* ssm_norm, const float* gate,
    float* out_buf, std::span<const RecurrentSequence> sequences,
    const RecurrentSequence* device_sequences, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim,
    std::size_t projection_row_stride, std::size_t inner_row_stride,
    hipStream_t stream = nullptr,
    RecurrentStateStorage state_storage = RecurrentStateStorage::kFp32);

void LaunchSSMConvRecurrence(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, hipStream_t stream = nullptr,
    SsmReplayCapture replay_capture = {},
    RecurrentStateStorage state_storage = RecurrentStateStorage::kFp32);

/// Batched Causal SSM Conv1D + DeltaNet Recurrence for B tokens
void LaunchBatchedSSMConvRecurrence(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t batch_size, std::size_t qkv_size, std::uint32_t num_key_heads,
    std::uint32_t num_heads, std::uint32_t key_dim, std::uint32_t val_dim,
    hipStream_t stream = nullptr,
    RecurrentStateStorage state_storage = RecurrentStateStorage::kFp32);

/// True when the row-split DeltaNet recurrence supports this state shape. Its
/// register tile is built for key_dim == val_dim == 128.
[[nodiscard]] bool IsDeltaNetRowSplitSupported(std::uint32_t key_dim,
                                               std::uint32_t val_dim) noexcept;

/// Batched Causal SSM Conv1D + row-split DeltaNet recurrence + per-head
/// post-RMSNorm/SiLU gate (opt-c170-deltanet-rowsplit). `kq_scales` holds
/// 3 floats per (token, key head) and `alpha_beta` 2 floats per (token, value
/// head); both are pure scratch. `out_buf` carries the recurrence output and is
/// then normalized and gated in place. When `q8_out` is non-null the epilogue
/// writes the tiled Q8_1 activation there instead of the FP32 row, which is
/// valid only when nothing else reads the FP32 form. Alternatively, `fp16_out`
/// receives the gated row as FP16 in `fp16_layout`. Only one activation
/// destination may be set.
/// Non-null `out_signs` (val_dim 128) rotates the gated row for a rotated
/// ssm_out input before it reaches any destination.
void LaunchBatchedSSMConvRecurrenceRowSplit(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, void* q8_out, float* kq_scales,
    float* alpha_beta, std::uint32_t layer_idx, std::size_t batch_size,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, hipStream_t stream = nullptr,
    RecurrentStateStorage state_storage = RecurrentStateStorage::kFp32,
    void* fp16_out = nullptr, const std::uint32_t* out_signs = nullptr,
    HalfLayout fp16_layout = HalfLayout::kRowMajor);

namespace recurrent {
struct DeltaRowsOutput {
  void* rows{};
  void* packed{};
  const float* weight{};
  const float* gate{};
  HeadGate math;
  HeadOutput format{};
  bool tiled_sums{};
  const float* history_input{};
  float* history{};
  unsigned history_stride{};
  const float* boundary_taps{};
  float* boundary_out{};
  bool raw_conv{};
};
}  // namespace recurrent

/// Register-tiled gated delta rule, using three Q/K scale floats per key
/// head and token as scratch. With decay weights, gates holds raw projected
/// [token, 2, heads] alpha/beta; otherwise [token, heads, 2] activated gates.
/// Optionally captures the state after exactly checkpoint_rows tokens.
void LaunchDeltaRows(const float* conv_out, float* kq_scales,
                     const float* gates, RecurrentStateIo state, float* raw,
                     unsigned layer, unsigned tokens, unsigned key_heads,
                     unsigned heads, RecurrentStateStorage storage,
                     hipStream_t stream, float eps = 1e-6F,
                     const float* decay_weights = nullptr,
                     const float* time_bias = nullptr,
                     void* checkpoint = nullptr, unsigned checkpoint_rows = 0,
                     std::size_t conv_stride = 0,
                     recurrent::DeltaRowsOutput output = {});
}  // namespace gufo::hip
#endif
