#include "src/core/adapt/abliteration.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "src/kernels/rocm/session/abliteration_row.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace site = ::gufo::kernels::rocm::session;
namespace {
struct RowSettings {
  std::array<AbliterationSpan, 8> spans;
  unsigned count;
  __device__ const float* operator()(unsigned token) const {
    for (unsigned i = 0; i < count; ++i)
      if (token < spans[i].end_row)
        return spans[i].settings;
    return nullptr;
  }
};
}  // namespace

void AbliterateSiteRows(float* output, const float* directions,
                        std::span<const AbliterationSpan> spans,
                        std::uint32_t layer, adapt::AbliterationPoint point,
                        std::uint32_t layers, std::uint32_t tokens,
                        std::uint32_t hidden, std::uint32_t streams,
                        hipStream_t stream) {
  if (spans.size() > 8)
    throw std::invalid_argument("abliteration batch exceeds eight sessions");
  if (layer >= layers)
    throw std::invalid_argument("abliteration layer out of range");
  if (streams == 0)
    throw std::invalid_argument("abliteration needs at least one stream");
  if (!tokens || std::ranges::none_of(spans, [](const auto& s) {
        return s.settings != nullptr;
      }))
    return;
  RowSettings settings{};
  settings.count = spans.size();
  std::copy(spans.begin(), spans.end(), settings.spans.begin());
  hipLaunchKernelGGL(
      (site::Project<true, RowSettings>), dim3(tokens * streams),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      output, directions, settings,
      adapt::AbliterationWeightIndex(layers, layer, point), layer, hidden,
      streams);
}

void AbliterateBatchRows(float* output, const float* directions,
                         std::span<const AbliterationSpan> spans,
                         std::uint32_t layer, bool mlp, std::uint32_t layers,
                         std::uint32_t rows, std::uint32_t hidden,
                         hipStream_t stream) {
  AbliterateSiteRows(output, directions, spans, layer,
                     mlp ? adapt::AbliterationPoint::kMlp
                         : adapt::AbliterationPoint::kAttention,
                     layers, rows, hidden, 1, stream);
}
void AbliterateRows(float* output, const float* directions,
                    const float* settings, std::uint32_t layer, bool mlp,
                    std::uint32_t layers, std::uint32_t rows,
                    std::uint32_t hidden, hipStream_t stream) {
  const AbliterationSpan span{rows, settings};
  AbliterateBatchRows(output, directions, std::span(&span, 1), layer, mlp,
                      layers, rows, hidden, stream);
}
namespace {
struct AddSettings {
  std::array<AbliterationAddSpan, 8> spans;
  unsigned count;
};
}  // namespace

void AbliterationAddBatchRows(float* output, const float* directions,
                              std::span<const AbliterationAddSpan> spans,
                              std::uint32_t layer,
                              adapt::AbliterationPoint point,
                              std::uint32_t layers, std::uint32_t tokens,
                              std::uint32_t hidden, std::uint32_t streams,
                              hipStream_t stream) {
  if (spans.size() > 8)
    throw std::invalid_argument("abliteration batch exceeds eight sessions");
  if (layer >= layers)
    throw std::invalid_argument("abliteration layer out of range");
  if (streams == 0)
    throw std::invalid_argument("abliteration needs at least one stream");
  if (!tokens || std::ranges::none_of(spans, [](const auto& s) {
        return s.adds != nullptr && s.mask != 0;
      }))
    return;
  AddSettings settings{};
  settings.count = spans.size();
  std::copy(spans.begin(), spans.end(), settings.spans.begin());
  hipLaunchKernelGGL(
      (site::AddMasked<kMaxAdditiveBlocks, AddSettings>),
      dim3(tokens * streams),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      output, directions, settings,
      adapt::AbliterationWeightIndex(layers, layer, point), layer, hidden,
      streams,
      static_cast<std::uint32_t>(adapt::AbliterationWeightedWords(layers)));
}

namespace {
struct DetectorList {
  std::array<std::uint32_t, adapt::kAbliterationMaxProfiles> detector;
  std::array<std::uint32_t, adapt::kAbliterationMaxProfiles> column;
};
}  // namespace

void AbliterationDetectorScores(const float* res, const float* directions,
                                std::span<const std::uint32_t> detectors,
                                std::span<const std::uint32_t> columns,
                                float* scores, std::uint32_t stride,
                                std::uint32_t rows, std::uint32_t hidden,
                                std::uint32_t streams, hipStream_t stream) {
  if (detectors.size() != columns.size() ||
      detectors.size() > adapt::kAbliterationMaxProfiles || streams == 0)
    throw std::invalid_argument("invalid abliteration detector list");
  if (!rows || detectors.empty())
    return;
  DetectorList list{};
  std::ranges::copy(detectors, list.detector.begin());
  std::ranges::copy(columns, list.column.begin());
  hipLaunchKernelGGL(
      site::DetectorScores<DetectorList>,
      dim3(rows, static_cast<unsigned>(detectors.size())),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      res, directions, list, scores, stride, hidden, streams);
}

void AbliterateResidualBatchRows(float* res, const float* directions,
                                 std::span<const AbliterationSpan> spans,
                                 std::uint32_t layer, std::uint32_t layers,
                                 std::uint32_t tokens, std::uint32_t hidden,
                                 std::uint32_t streams, hipStream_t stream) {
  AbliterateSiteRows(res, directions, spans, layer,
                     adapt::AbliterationPoint::kResidual, layers, tokens,
                     hidden, streams, stream);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{site::Project<true, RowSettings>};

}  // namespace gufo::models::qwen4exp::rocm
