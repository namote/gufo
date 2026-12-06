#include "src/models/qwen/abliteration.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "src/kernels/rocm/session/abliteration_row.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {
struct RowSettings {
  std::array<AbliterationSpan, 8> spans;
  unsigned count;
};
// One block per row (::gufo::kernels::rocm::session::AbliterateRow): the
// session's direction(s) projected out in place, no intermediate tensor. Each
// row reads its session's device settings at run time (direction rows, count,
// norm preservation and this site's strength), so captured graphs follow
// in-place updates. Spans count tokens; each token owns `streams` consecutive
// rows (1 for writer outputs, the HC streams for the residual), each projected
// and norm-preserved on its own. A combination's block
// (qwen::kAbliterationWeightedBit): count orthonormal rows from the packed row,
// each with its own strength at this site,
//   y -= sum_j w_j * d_j * dot(d_j, y),
// every dot from the unprojected row (FP32 per-thread sums, fixed tree
// reduction), then the norm restored when the block preserves norms.
// `partial` is the kernel's one row scratch, shared with AbliterateRowIn so
// the single-profile kernel keeps its LDS.
__device__ void WeightedRow(
    ::gufo::kernels::rocm::session::AbliterationRowPartial& partial,
    float* __restrict__ row, const float* __restrict__ directions,
    const float* __restrict__ settings, std::uint32_t weight_index,
    std::uint32_t hidden) {
  constexpr unsigned kThreads =
      ::gufo::kernels::rocm::session::kAbliterationRowThreads;
  constexpr unsigned kMax = qwen::kAbliterationMaxDirections;
  const std::uint32_t word = __float_as_uint(settings[0]);
  const std::uint32_t first = word & qwen::kAbliterationRowMask;
  const unsigned count = ((word >> qwen::kAbliterationCountShift) & 7U) + 1;
  const bool preserve = word & qwen::kAbliterationPreserveNormBit;
  const float* weights = settings + 1 + (weight_index - 1) * kMax;
  bool any = false;
  for (unsigned j = 0; j < count; ++j)
    any = any || weights[j] != 0;
  if (!any)
    return;
  float sums[kMax + 1] = {};
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float y = row[i];
    for (unsigned j = 0; j < count; ++j)
      sums[j] += y * directions[std::size_t{first + j} * hidden + i];
    sums[kMax] += y * y;
  }
  for (unsigned j = 0; j < count; ++j)
    partial[j][threadIdx.x] = sums[j];
  partial[kMax][threadIdx.x] = sums[kMax];
  __syncthreads();
  for (unsigned step = kThreads / 2; step; step >>= 1) {
    if (threadIdx.x < step) {
      for (unsigned j = 0; j < count; ++j)
        partial[j][threadIdx.x] += partial[j][threadIdx.x + step];
      partial[kMax][threadIdx.x] += partial[kMax][threadIdx.x + step];
    }
    __syncthreads();
  }
  float amounts[kMax];
  for (unsigned j = 0; j < count; ++j)
    amounts[j] = weights[j] * partial[j][0];
  const float before = partial[kMax][0];
  float after = 0;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads) {
    float y = row[i];
    for (unsigned j = 0; j < count; ++j)
      y -= amounts[j] * directions[std::size_t{first + j} * hidden + i];
    row[i] = y;
    after += y * y;
  }
  if (!preserve)
    return;
  __syncthreads();
  partial[kMax + 1][threadIdx.x] = after;
  __syncthreads();
  for (unsigned step = kThreads / 2; step; step >>= 1) {
    if (threadIdx.x < step)
      partial[kMax + 1][threadIdx.x] += partial[kMax + 1][threadIdx.x + step];
    __syncthreads();
  }
  const float total = partial[kMax + 1][0];
  if (total <= 0)
    return;
  const float scale = sqrtf(before / total);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads)
    row[i] *= scale;
}

__global__ void Project(float* output, const float* directions,
                        RowSettings rows, std::uint32_t weight_index,
                        std::uint32_t layer, std::uint32_t hidden,
                        std::uint32_t streams) {
  const unsigned token = blockIdx.x / streams;
  const float* settings = nullptr;
  for (unsigned i = 0; i < rows.count; ++i)
    if (token < rows.spans[i].end_row) {
      settings = rows.spans[i].settings;
      break;
    }
  if (settings == nullptr)
    return;
  // One scratch for every row path (AbliterateRowIn, WeightedRow).
  __shared__ ::gufo::kernels::rocm::session::AbliterationRowPartial partial;
  __shared__ ::gufo::kernels::rocm::session::AbliterationRowSingle single;
  if (__float_as_uint(settings[0]) & qwen::kAbliterationWeightedBit) {
    WeightedRow(partial, output + std::size_t{blockIdx.x} * hidden, directions,
                settings, weight_index, hidden);
    return;
  }
  const std::uint32_t word = __float_as_uint(settings[0]);
  if (word & qwen::kAbliterationAddBit) {
    // Additive (R5): y += w * d_layer, the layer's own direction row.
    const float weight = settings[weight_index];
    if (weight == 0)
      return;
    const std::uint32_t stride =
        ((word >> qwen::kAbliterationCountShift) & 7U) + 1;
    const float* direction =
        directions +
        std::size_t{(word & qwen::kAbliterationRowMask) + layer * stride} *
            hidden;
    float* row = output + std::size_t{blockIdx.x} * hidden;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
      row[i] += weight * direction[i];
    return;
  }
  ::gufo::kernels::rocm::session::AbliterateRowIn(
      partial, single, output + std::size_t{blockIdx.x} * hidden, directions,
      settings, weight_index, hidden);
}

}  // namespace

void AbliterateSiteRows(float* output, const float* directions,
                        std::span<const AbliterationSpan> spans,
                        std::uint32_t layer, qwen::AbliterationPoint point,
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
      Project, dim3(tokens * streams),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      output, directions, settings,
      qwen::AbliterationWeightIndex(layers, layer, point), layer, hidden,
      streams);
}

void AbliterateBatchRows(float* output, const float* directions,
                         std::span<const AbliterationSpan> spans,
                         std::uint32_t layer, bool mlp, std::uint32_t layers,
                         std::uint32_t rows, std::uint32_t hidden,
                         hipStream_t stream) {
  AbliterateSiteRows(
      output, directions, spans, layer,
      mlp ? qwen::AbliterationPoint::kMlp : qwen::AbliterationPoint::kAttention,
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
// Additive profiles (R5) of one site, one launch for every session: each row
// adds, for every block of its session's mask in ascending order,
// w * d_layer (the block's strength at this site and its layer's direction
// row), exactly the arithmetic of one Project launch per block.
__global__ void AddMasked(float* output, const float* directions,
                          AddSettings rows, std::uint32_t weight_index,
                          std::uint32_t layer, std::uint32_t hidden,
                          std::uint32_t streams, std::uint32_t block_words) {
  const unsigned token = blockIdx.x / streams;
  const float* adds = nullptr;
  std::uint32_t mask = 0;
  for (unsigned i = 0; i < rows.count; ++i)
    if (token < rows.spans[i].end_row) {
      adds = rows.spans[i].adds;
      mask = rows.spans[i].mask;
      break;
    }
  if (adds == nullptr)
    return;
  float* row = output + std::size_t{blockIdx.x} * hidden;
  for (unsigned a = 0; a < kMaxAdditiveBlocks; ++a) {
    if (!(mask >> a & 1U))
      continue;
    const float* settings = adds + std::size_t{a} * block_words;
    const std::uint32_t word = __float_as_uint(settings[0]);
    const float weight = settings[weight_index];
    if (weight == 0)
      continue;
    const std::uint32_t stride =
        ((word >> qwen::kAbliterationCountShift) & 7U) + 1;
    const float* direction =
        directions +
        std::size_t{(word & qwen::kAbliterationRowMask) + layer * stride} *
            hidden;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
      row[i] += weight * direction[i];
  }
}
}  // namespace

void AbliterationAddBatchRows(float* output, const float* directions,
                              std::span<const AbliterationAddSpan> spans,
                              std::uint32_t layer,
                              qwen::AbliterationPoint point,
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
      AddMasked, dim3(tokens * streams),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      output, directions, settings,
      qwen::AbliterationWeightIndex(layers, layer, point), layer, hidden,
      streams,
      static_cast<std::uint32_t>(qwen::AbliterationWeightedWords(layers)));
}

namespace {
struct DetectorList {
  std::array<std::uint32_t, qwen::kAbliterationMaxProfiles> detector;
  std::array<std::uint32_t, qwen::kAbliterationMaxProfiles> column;
};
// One block per (row, detector): the HC-stream mean's dot with the detector
// direction, as the sum over streams of each stream's dot divided by the
// stream count.
__global__ void DetectorScores(const float* __restrict__ res,
                               const float* __restrict__ directions,
                               DetectorList list, float* __restrict__ scores,
                               std::uint32_t stride, std::uint32_t hidden,
                               std::uint32_t streams) {
  constexpr unsigned kThreads =
      ::gufo::kernels::rocm::session::kAbliterationRowThreads;
  __shared__ float partial[kThreads];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t which = blockIdx.y;
  const float* direction =
      directions + std::size_t{list.detector[which]} * hidden;
  const float* x = res + std::size_t{row} * streams * hidden;
  float sum = 0;
  for (std::uint32_t s = 0; s < streams; ++s)
    for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads)
      sum += x[std::size_t{s} * hidden + i] * direction[i];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step; step >>= 1) {
    if (threadIdx.x < step)
      partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    scores[std::size_t{row} * stride + list.column[which]] =
        partial[0] / static_cast<float>(streams);
}
}  // namespace

void AbliterationDetectorScores(const float* res, const float* directions,
                                std::span<const std::uint32_t> detectors,
                                std::span<const std::uint32_t> columns,
                                float* scores, std::uint32_t stride,
                                std::uint32_t rows, std::uint32_t hidden,
                                std::uint32_t streams, hipStream_t stream) {
  if (detectors.size() != columns.size() ||
      detectors.size() > qwen::kAbliterationMaxProfiles || streams == 0)
    throw std::invalid_argument("invalid abliteration detector list");
  if (!rows || detectors.empty())
    return;
  DetectorList list{};
  std::ranges::copy(detectors, list.detector.begin());
  std::ranges::copy(columns, list.column.begin());
  hipLaunchKernelGGL(
      DetectorScores, dim3(rows, static_cast<unsigned>(detectors.size())),
      dim3(::gufo::kernels::rocm::session::kAbliterationRowThreads), 0, stream,
      res, directions, list, scores, stride, hidden, streams);
}

void AbliterateResidualBatchRows(float* res, const float* directions,
                                 std::span<const AbliterationSpan> spans,
                                 std::uint32_t layer, std::uint32_t layers,
                                 std::uint32_t tokens, std::uint32_t hidden,
                                 std::uint32_t streams, hipStream_t stream) {
  AbliterateSiteRows(res, directions, spans, layer,
                     qwen::AbliterationPoint::kResidual, layers, tokens, hidden,
                     streams, stream);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{Project};

}  // namespace gufo::models::qwen4exp::rocm
