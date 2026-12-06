#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "src/core/adapt/add_term_plan.hpp"
#include "src/kernels/rocm/session/abliteration_row.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"

namespace gufo::hip {
namespace {

constexpr unsigned kAbliterationThreads =
    ::gufo::kernels::rocm::session::kAbliterationRowThreads;

struct SequenceSettings {
  QwenAbliterationBatch batch;
  bool residual;
  __device__ const float* operator()(unsigned row) const {
    const float* settings = row < batch.count ? batch.uniform : nullptr;
    if (batch.sequences) {
      unsigned first = 0, last = batch.count;
      while (first < last) {
        const auto mid = first + (last - first) / 2;
        const auto& seq = batch.sequences[mid];
        if (row >= seq.row_offset + seq.rows)
          first = mid + 1;
        else
          last = mid;
      }
      if (first < batch.count) {
        const auto& seq = batch.sequences[first];
        settings = residual ? seq.residual_settings : seq.writer_settings;
      }
    }
    return settings;
  }
};

struct Projection {
  float* y;
  const float* directions;
  QwenAbliterationBatch batch;
  bool residual;
  unsigned weight, rows, hidden;
  hipStream_t stream;
  bool run() {
    ::gufo::kernels::rocm::session::Project<false>
        <<<rows, kAbliterationThreads, 0, stream>>>(
            y, directions, SequenceSettings{batch, residual}, weight, 0, hidden,
            1);
    return true;
  }
};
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

QwenAbliterationPlan::QwenAbliterationPlan(const float* directions,
                                           unsigned layers, unsigned hidden)
    : directions_(directions),
      layers_(layers),
      hidden_(hidden),
      program_(adapt::BindAddTerm(directions != nullptr,
                                  adapt::AddTerm::kAbliteration,
                                  core::plan::FamilyKernel<&Projection::run>)) {
}
void QwenAbliterationPlan::Run(float* y, QwenAbliterationBatch batch,
                               unsigned layer, adapt::AbliterationPoint point,
                               unsigned rows, hipStream_t stream) const {
  if (layer >= layers_)
    throw std::invalid_argument("abliteration layer out of range");
  if (!rows || !batch.count)
    return;
  Projection call{y,
                  directions_,
                  batch,
                  point == adapt::AbliterationPoint::kResidual,
                  adapt::AbliterationWeightIndex(layers_, layer, point),
                  rows,
                  hidden_,
                  stream};
  adapt::RunAddTerm(program_, &call);
}
}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
