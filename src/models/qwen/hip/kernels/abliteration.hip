#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "src/kernels/rocm/session/abliteration_row.hpp"
#include "src/models/qwen/abliteration.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"

namespace gufo::hip {
namespace {

constexpr unsigned kAbliterationThreads =
    ::gufo::kernels::rocm::session::kAbliterationRowThreads;

// One block per row: the session's direction(s) projected out in place
// (AbliterateRow). No intermediate tensor. The direction rows,
// count, norm preservation and strength are read from the session's device
// settings at run time.
__launch_bounds__(kAbliterationThreads) __global__
    void AbliterateRowsKernel(float* __restrict__ rows,
                              const float* __restrict__ directions,
                              QwenAbliterationBatch batch, bool residual,
                              std::uint32_t weight_index,
                              std::uint32_t hidden) {
  const float* settings = blockIdx.x < batch.count ? batch.uniform : nullptr;
  if (batch.sequences) {
    unsigned first = 0, last = batch.count;
    while (first < last) {
      const auto mid = first + (last - first) / 2;
      const auto& seq = batch.sequences[mid];
      if (blockIdx.x >= seq.row_offset + seq.rows)
        first = mid + 1;
      else
        last = mid;
    }
    if (first < batch.count) {
      const auto& seq = batch.sequences[first];
      settings = residual ? seq.residual_settings : seq.writer_settings;
    }
  }
  if (settings == nullptr)
    return;
  ::gufo::kernels::rocm::session::AbliterateRow(
      rows + std::size_t{blockIdx.x} * hidden, directions, settings,
      weight_index, hidden);
}

void Launch(float* rows, const float* directions, QwenAbliterationBatch batch,
            std::uint32_t layer, models::qwen::AbliterationPoint point,
            std::uint32_t layers, std::uint32_t row_count, std::uint32_t hidden,
            hipStream_t stream) {
  if (layer >= layers)
    throw std::invalid_argument("abliteration layer out of range");
  if (!row_count || !batch.count)
    return;
  AbliterateRowsKernel<<<row_count, kAbliterationThreads, 0, stream>>>(
      rows, directions, batch,
      point == models::qwen::AbliterationPoint::kResidual,
      models::qwen::AbliterationWeightIndex(layers, layer, point), hidden);
}

models::qwen::AbliterationPoint Writer(bool mlp) {
  return mlp ? models::qwen::AbliterationPoint::kMlp
             : models::qwen::AbliterationPoint::kAttention;
}

}  // namespace

QwenAbliterationBatch QwenAbliterationBatch::From(
    std::span<const QwenBatchSequence> host, const QwenBatchSequence* device,
    bool residual) {
  const auto setting = [residual](const auto& seq) {
    return residual ? seq.residual_settings : seq.writer_settings;
  };
  if (std::ranges::none_of(host, setting))
    return {};
  if (host.size() == 1)
    return {nullptr, setting(host.front()), host.front().rows};
  return {device, nullptr, static_cast<std::uint32_t>(host.size())};
}

void LaunchQwenAbliterateRows(float* rows, const float* directions,
                              QwenAbliterationBatch batch, std::uint32_t layer,
                              bool mlp, std::uint32_t layers,
                              std::uint32_t row_count, std::uint32_t hidden,
                              hipStream_t stream) {
  Launch(rows, directions, batch, layer, Writer(mlp), layers, row_count, hidden,
         stream);
}

void LaunchQwenAbliterateRows(float* rows, const float* directions,
                              const float* settings, std::uint32_t layer,
                              bool mlp, std::uint32_t layers,
                              std::uint32_t row_count, std::uint32_t hidden,
                              hipStream_t stream) {
  const QwenAbliterationBatch batch{nullptr, settings,
                                    settings ? row_count : 0};
  Launch(rows, directions, batch, layer, Writer(mlp), layers, row_count, hidden,
         stream);
}

void LaunchQwenAbliterateResidualRows(float* rows, const float* directions,
                                      QwenAbliterationBatch batch,
                                      std::uint32_t layer, std::uint32_t layers,
                                      std::uint32_t row_count,
                                      std::uint32_t hidden,
                                      hipStream_t stream) {
  Launch(rows, directions, batch, layer,
         models::qwen::AbliterationPoint::kResidual, layers, row_count, hidden,
         stream);
}

void LaunchQwenAbliterateResidualRows(float* rows, const float* directions,
                                      const float* settings,
                                      std::uint32_t layer, std::uint32_t layers,
                                      std::uint32_t row_count,
                                      std::uint32_t hidden,
                                      hipStream_t stream) {
  const QwenAbliterationBatch batch{nullptr, settings,
                                    settings ? row_count : 0};
  LaunchQwenAbliterateResidualRows(rows, directions, batch, layer, layers,
                                   row_count, hidden, stream);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
