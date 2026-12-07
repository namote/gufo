#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/families/decoder/workspace.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"

namespace gufo::hip {

void QwenGpuArena::SyncLivePointers() noexcept {
  d_ssm_conv_state =
      recurrent_storage_[live_recurrent_].convolution.As<float>();
  d_ssm_deltanet_state = recurrent_storage_[live_recurrent_].delta.data();
}

void QwenGpuArena::SaveState(std::uint32_t valid_context) {
  if (valid_context > max_context_) {
    throw std::length_error("saved GPU state exceeds the context length");
  }
  AllocateRecurrentBank(1);

  // KV entries are append-only and every attention launch is bounded by its
  // explicit position. Draft entries beyond valid_context can remain in place:
  // accepted positions reuse them and rejected positions are overwritten.
  // The recurrent state is pinned where it is; BeginRecurrentWrite diverts the
  // next pass into the other buffer.
  saved_recurrent_ = live_recurrent_;
  saved_context_ = valid_context;
  replay_last_position_ = valid_context;
  replay_captured_positions_ = 0;
  has_saved_state_ = true;
}

void QwenGpuArena::RestoreState() {
  if (!has_saved_state_) {
    throw std::logic_error("GPU state has not been saved");
  }

  live_recurrent_ = saved_recurrent_;
  SyncLivePointers();
}

QwenRecurrentStateIo QwenGpuArena::BeginRecurrentWrite() {
  assert(d_ssm_conv_state ==
             recurrent_storage_[live_recurrent_].convolution.As<float>() &&
         d_ssm_deltanet_state ==
             recurrent_storage_[live_recurrent_].delta.data());
  source_recurrent_ = live_recurrent_;
  // Writing into the pinned buffer would destroy the rollback point, so the
  // first pass after SaveState or RestoreState writes the other one. Buffer 1
  // exists whenever a state has been saved.
  if (has_saved_state_ && live_recurrent_ == saved_recurrent_) {
    live_recurrent_ ^= 1U;
    SyncLivePointers();
  }
  return {
      .conv_in = recurrent_storage_[source_recurrent_].convolution.As<float>(),
      .conv_out = recurrent_storage_[live_recurrent_].convolution.As<float>(),
      .recurrent_in = recurrent_storage_[source_recurrent_].delta.data(),
      .recurrent_out = recurrent_storage_[live_recurrent_].delta.data(),
  };
}

std::uint64_t QwenGpuArena::RecurrentIoIdentity() const noexcept {
  return (static_cast<std::uint64_t>(source_recurrent_) << 1U) |
         live_recurrent_;
}

void QwenGpuArena::RequireReplayRows(std::size_t rows) {
  if (rows > replay_rows_ && replay_.qkv)
    throw std::logic_error("cannot grow an active SSM replay log");
  replay_rows_ = std::max(replay_rows_, rows);
}
bool QwenGpuArena::AllocateSsmReplayLog() {
  if (replay_.qkv != nullptr) {
    return false;
  }

  families::decoder::Workspace::AllocateRows(
      families::decoder::CheckedMultiply(config_.SsmLayerCount(), replay_rows_),
      [&](auto& slots) { replay_.Declare(slots, config_); },
      [&](std::size_t bytes) {
        replay_storage_.Reset(bytes);
        return replay_storage_.data();
      });
  return true;
}

bool QwenGpuArena::BeginSsmReplayCapture() {
  replay_ends_.resize(replay_rows_);
  const bool allocated = AllocateSsmReplayLog();
  HIP_CHECK(hipMemsetAsync(replay_.enabled, 1, sizeof(std::uint32_t), stream));
  replay_capture_active_ = true;
  replay_last_position_ = saved_context_;
  replay_captured_positions_ = 0;
  return allocated;
}

void QwenGpuArena::DisableSsmReplayCapture() {
  if (replay_.enabled != nullptr) {
    HIP_CHECK(
        hipMemsetAsync(replay_.enabled, 0, sizeof(std::uint32_t), stream));
  }
  replay_capture_active_ = false;
}

void QwenGpuArena::MarkSsmReplayPosition(std::uint32_t position,
                                         bool end_of_launch) noexcept {
  if (replay_capture_active_ && position >= saved_context_) {
    replay_ends_[position % replay_rows_] = end_of_launch;
    replay_last_position_ = std::max(replay_last_position_, position);
    replay_captured_positions_ =
        std::max(replay_captured_positions_,
                 static_cast<std::size_t>(position - saved_context_) + 1);
  }
}

bool QwenGpuArena::CanReplaySsmPosition(std::uint32_t position) const noexcept {
  if (!has_saved_state_ || replay_.qkv == nullptr ||
      replay_captured_positions_ == 0) {
    return false;
  }
  return replay_captured_positions_ <= replay_rows_ &&
         position >= saved_context_ && position <= replay_last_position_;
}

SsmReplayCapture QwenGpuArena::GetSsmReplayCapture() const noexcept {
  return {
      .qkv = replay_.qkv,
      .alpha = replay_.alpha,
      .beta = replay_.beta,
      .position = d_prompt_tokens + 1,
      .enabled = replay_.enabled,
      .capacity = replay_rows_,
  };
}

recurrent::ReplayInputs QwenGpuArena::GetReplayInputs(
    std::uint32_t layer, std::uint32_t position) const {
  if (!CanReplaySsmPosition(position))
    throw std::out_of_range("SSM replay position is outside the capture");
  const auto slot = recurrent::ReplaySlot(config_.SsmLayerIndex(layer),
                                          replay_rows_, position);
  const auto head = slot * config_.ssm_time_step_rank;
  return {replay_.qkv + slot * config_.SsmQkvSize(), replay_.alpha + head,
          replay_.beta + head};
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
