#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/kernels/rocm/recurrent/conv.hpp"
#include "src/kernels/rocm/recurrent/delta_decode.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/kernels/rocm/recurrent/ssm.hpp"

namespace gufo::hip {

__global__ void CaptureBatchedSsmReplayKernel(
    const float* __restrict__ qkv, const float* __restrict__ alpha,
    const float* __restrict__ beta, SsmReplayCapture replay_capture,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::size_t qkv_size, std::size_t time_step_rank) {
  if (replay_capture.qkv == nullptr || replay_capture.alpha == nullptr ||
      replay_capture.beta == nullptr || replay_capture.enabled == nullptr ||
      replay_capture.enabled[0] == 0U) {
    return;
  }

  const std::size_t row_width = qkv_size + (2 * time_step_rank);
  const std::size_t flat_index =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x)) + threadIdx.x;
  if (flat_index >= batch_size * row_width) {
    return;
  }

  const std::size_t row = flat_index / row_width;
  const std::size_t element = flat_index - (row * row_width);
  const auto layer_slot = recurrent::ReplaySlot(
      layer_idx, replay_capture.capacity, std::size_t{start_pos} + row);

  if (element < qkv_size) {
    replay_capture.qkv[(layer_slot * qkv_size) + element] =
        qkv[(row * qkv_size) + element];
    return;
  }

  const std::size_t projection_element = element - qkv_size;
  if (projection_element < time_step_rank) {
    replay_capture.alpha[(layer_slot * time_step_rank) + projection_element] =
        alpha[(row * time_step_rank) + projection_element];
  } else {
    const std::size_t beta_element = projection_element - time_step_rank;
    replay_capture.beta[(layer_slot * time_step_rank) + beta_element] =
        beta[(row * time_step_rank) + beta_element];
  }
}

void LaunchCaptureBatchedSsmReplay(
    const float* qkv, const float* alpha, const float* beta,
    SsmReplayCapture replay_capture, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::size_t qkv_size,
    std::size_t time_step_rank, hipStream_t stream) {
  if (batch_size == 0 || qkv_size == 0 || time_step_rank == 0 ||
      replay_capture.qkv == nullptr) {
    return;
  }
  const std::size_t elements = batch_size * (qkv_size + (2 * time_step_rank));
  constexpr unsigned int kBlockSize = 256;
  const auto grid_size =
      static_cast<unsigned int>((elements + kBlockSize - 1) / kBlockSize);
  CaptureBatchedSsmReplayKernel<<<grid_size, kBlockSize, 0, stream>>>(
      qkv, alpha, beta, replay_capture, layer_idx, start_pos, batch_size,
      qkv_size, time_step_rank);
}

namespace {
__host__ __device__ recurrent::ConvRows ProjectedRows(
    const float* input, const float* history, float* output, float* next,
    std::size_t rows, std::size_t channels, SsmReplayCapture replay,
    unsigned layer) {
  return {
      input,
      history,
      output,
      next,
      rows,
      channels,
      channels,
      channels,
      true,
      nullptr,
      replay.qkv ? replay.qkv + layer * replay.capacity * channels : nullptr,
      replay.position,
      replay.enabled,
      replay.capacity};
}

struct SequenceConvRows {
  const RecurrentSequence* sequences;
  const float* input;
  float* output;
  std::size_t channels;
  unsigned layer;
  __device__ recurrent::ConvRows operator()(unsigned index) const {
    const auto& seq = sequences[index];
    const auto offset = seq.row_offset * channels;
    const auto layer_offset = layer * channels * 4;
    return ProjectedRows(input + offset, seq.state.conv_in + layer_offset,
                         output + offset, seq.state.conv_out + layer_offset,
                         seq.rows, channels, seq.replay, layer);
  }
};
}  // namespace

static void ValidateDeltaShape(std::size_t channels, unsigned keys,
                               unsigned heads, unsigned key_dim,
                               unsigned val_dim) {
  if (!keys || !heads || !key_dim || !val_dim ||
      channels < 2 * std::size_t{keys} * key_dim + std::size_t{heads} * val_dim)
    throw std::invalid_argument("invalid recurrent head geometry");
}

static void RunDeltaRows(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, std::uint32_t rows,
    std::size_t projection_row_stride, std::size_t inner_row_stride,
    hipStream_t stream, SsmReplayCapture replay_capture,
    RecurrentStateStorage state_storage, bool prefill) {
  if (rows == 0) {
    return;
  }
  ValidateDeltaShape(qkv_size, num_key_heads, num_heads, key_dim, val_dim);
  const std::size_t block_size = 256;
  const std::size_t grid_size = (qkv_size + block_size - 1) / block_size;
  const std::size_t conv_layer_offset =
      static_cast<std::size_t>(layer_idx) * qkv_size * 4;
  const float* conv_layer_in = state.conv_in + conv_layer_offset;
  float* conv_layer_state = state.conv_out + conv_layer_offset;

  const auto conv =
      ProjectedRows(qkv_in, conv_layer_in, conv_out, conv_layer_state, rows,
                    qkv_size, replay_capture, layer_idx);
  recurrent::Conv4Kernel<<<grid_size, block_size, 0, stream>>>(
      conv, conv_weights, 0, 0);
  const auto launch =
      [&]<typename StateT, bool Resident, bool WriteOutput, bool Diverge>() {
        constexpr unsigned threads = Resident ? 128 : 256;
        DeltaNetRecurrenceKernel<StateT, Resident, WriteOutput, Diverge>
            <<<num_heads, threads, 0, stream>>>(
                conv_out, static_cast<StateT*>(state.recurrent_out), alpha_buf,
                beta_buf, ssm_a, ssm_dt, ssm_norm, gate, out_buf, layer_idx,
                num_key_heads, num_heads, key_dim, val_dim, replay_capture,
                rows, qkv_size, projection_row_stride, inner_row_stride,
                static_cast<const StateT*>(state.recurrent_in));
      };
  const auto launch_diverge =
      [&]<typename StateT, bool Resident, bool WriteOutput>() {
        if (state.Diverges()) {
          launch.template operator()<StateT, Resident, WriteOutput, true>();
        } else {
          launch.template operator()<StateT, Resident, WriteOutput, false>();
        }
      };
  const auto launch_output = [&]<typename StateT, bool Resident>() {
    if (out_buf != nullptr)
      launch_diverge.template operator()<StateT, Resident, true>();
    else
      launch_diverge.template operator()<StateT, Resident, false>();
  };
  const bool resident = recurrent::ResidentDeltaShape(key_dim, val_dim);
  if (state_storage == RecurrentStateStorage::kBf16) {
    if (resident && prefill)
      launch_output.template operator()<hip_bfloat16, true>();
    else
      launch_output.template operator()<hip_bfloat16, false>();
  } else if (state_storage == RecurrentStateStorage::kFp16) {
    if (resident)
      launch_output.template operator()<__half, true>();
    else
      launch_output.template operator()<__half, false>();
  } else if (resident) {
    launch_output.template operator()<float, true>();
  } else {
    launch_output.template operator()<float, false>();
  }
}

void LaunchSSMConvRecurrenceRows(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, std::uint32_t rows,
    std::size_t projection_row_stride, std::size_t inner_row_stride,
    hipStream_t stream, SsmReplayCapture replay_capture,
    RecurrentStateStorage state_storage) {
  RunDeltaRows(qkv_in, conv_weights, state, conv_out, alpha_buf, beta_buf,
               ssm_a, ssm_dt, ssm_norm, gate, out_buf, layer_idx, qkv_size,
               num_key_heads, num_heads, key_dim, val_dim, rows,
               projection_row_stride, inner_row_stride, stream, replay_capture,
               state_storage, false);
}

void LaunchBatchedSSMConvRecurrence(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t batch_size, std::size_t qkv_size, std::uint32_t num_key_heads,
    std::uint32_t num_heads, std::uint32_t key_dim, std::uint32_t val_dim,
    hipStream_t stream, RecurrentStateStorage state_storage) {
  RunDeltaRows(qkv_in, conv_weights, state, conv_out, alpha_buf, beta_buf,
               ssm_a, ssm_dt, ssm_norm, gate, out_buf, layer_idx, qkv_size,
               num_key_heads, num_heads, key_dim, val_dim, batch_size,
               num_heads, std::size_t{num_heads} * val_dim, stream, {},
               state_storage, true);
}

void LaunchSSMConvRecurrence(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, hipStream_t stream,
    SsmReplayCapture replay_capture, RecurrentStateStorage state_storage) {
  LaunchSSMConvRecurrenceRows(
      qkv_in, conv_weights, state, conv_out, alpha_buf, beta_buf, ssm_a, ssm_dt,
      ssm_norm, gate, out_buf, layer_idx, qkv_size, num_key_heads, num_heads,
      key_dim, val_dim, 1, 0, 0, stream, replay_capture, state_storage);
}

void LaunchSSMConvRecurrenceBatch(
    const float* qkv_in, const float* conv_weights, float* conv_out,
    const float* alpha_buf, const float* beta_buf, const float* ssm_a,
    const float* ssm_dt, const float* ssm_norm, const float* gate,
    float* out_buf, std::span<const RecurrentSequence> sequences,
    const RecurrentSequence* device_sequences, std::uint32_t layer_idx,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim,
    std::size_t projection_row_stride, std::size_t inner_row_stride,
    hipStream_t stream, RecurrentStateStorage state_storage) {
  if (sequences.empty())
    return;
  ValidateDeltaShape(qkv_size, num_key_heads, num_heads, key_dim, val_dim);
  if (sequences.size() == 1) {
    const auto& sequence = sequences.front();
    const std::size_t offset = sequence.row_offset;
    LaunchSSMConvRecurrenceRows(
        qkv_in + offset * qkv_size, conv_weights, sequence.state,
        conv_out + offset * qkv_size,
        alpha_buf ? alpha_buf + offset * projection_row_stride : nullptr,
        beta_buf ? beta_buf + offset * projection_row_stride : nullptr, ssm_a,
        ssm_dt, ssm_norm, gate ? gate + offset * inner_row_stride : nullptr,
        out_buf ? out_buf + offset * inner_row_stride : nullptr, layer_idx,
        qkv_size, num_key_heads, num_heads, key_dim, val_dim, sequence.rows,
        projection_row_stride, inner_row_stride, stream, sequence.replay,
        state_storage);
    return;
  }
  // Each block takes its state pointers from its sequence; pinned and in-place
  // sequences share one launch.

  const auto count = static_cast<unsigned>(sequences.size());
  recurrent::
      Conv4Kernel<<<dim3((qkv_size + 255) / 256, 1, count), 256, 0, stream>>>(
          SequenceConvRows{device_sequences, qkv_in, conv_out, qkv_size,
                           layer_idx},
          conv_weights, 0, 0);
  const auto launch = [&]<typename StateT, bool Resident, bool WriteOutput>() {
    DeltaNetRecurrenceKernel<StateT, Resident, WriteOutput, true,
                             const RecurrentSequence*>
        <<<dim3(num_heads, count), Resident ? 128 : 256, 0, stream>>>(
            conv_out, nullptr, alpha_buf, beta_buf, ssm_a, ssm_dt, ssm_norm,
            gate, out_buf, layer_idx, num_key_heads, num_heads, key_dim,
            val_dim, {}, 0, qkv_size, projection_row_stride, inner_row_stride,
            nullptr, device_sequences);
  };
  const auto launch_output = [&]<typename StateT, bool Resident>() {
    if (out_buf)
      launch.template operator()<StateT, Resident, true>();
    else
      launch.template operator()<StateT, Resident, false>();
  };
  const bool resident = recurrent::ResidentDeltaShape(key_dim, val_dim);
  if (state_storage == RecurrentStateStorage::kBf16)
    launch_output.template operator()<hip_bfloat16, false>();
  else if (state_storage == RecurrentStateStorage::kFp16 && resident)
    launch_output.template operator()<__half, true>();
  else if (state_storage == RecurrentStateStorage::kFp16)
    launch_output.template operator()<__half, false>();
  else if (resident)
    launch_output.template operator()<float, true>();
  else
    launch_output.template operator()<float, false>();
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
