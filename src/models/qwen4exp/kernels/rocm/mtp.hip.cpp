// MTP head glue (hidden, embedding add), greedy and penalized argmax, draft
// logit masking and gathering, and MTP/verification candidate selection.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/kernels/rocm/elementwise/branch_rows.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/sampling/argmax.hpp"
#include "src/kernels/rocm/sampling/verification.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

using namespace hip::verification;
using hip::elementwise::BroadcastAdd;
using hip::elementwise::SelectRowRange;

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(base) |
                        reinterpret_cast<std::uintptr_t>(alt) |
                        reinterpret_cast<std::uintptr_t>(dst)) %
                           16 ==
                       0;
  if (aligned && width % 4 == 0) {
    hipLaunchKernelGGL((SelectRowRange<float4>),
                       dim3(n_tokens, Blocks(width / 4)), dim3(kThreads), 0,
                       stream, reinterpret_cast<const float4*>(base),
                       reinterpret_cast<const float4*>(alt), row,
                       reinterpret_cast<float4*>(dst), width / 4);
    return;
  }
  hipLaunchKernelGGL((SelectRowRange<float>), dim3(n_tokens, Blocks(width)),
                     dim3(kThreads), 0, stream, base, alt, row, dst, width);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(embedding) |
                        reinterpret_cast<std::uintptr_t>(residual)) %
                           16 ==
                       0;
  if (aligned && hidden % 4 == 0) {
    BroadcastAdd(reinterpret_cast<const float4*>(embedding),
                 reinterpret_cast<float4*>(residual), n_tokens, hidden / 4,
                 streams, stream);
  } else {
    BroadcastAdd(embedding, residual, n_tokens, hidden, streams, stream);
  }
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream,
            std::size_t row_stride) {
  static_assert(sizeof(ArgmaxCandidate) == 2 * sizeof(float));
  hip::LaunchRowMaxElement(logits, reinterpret_cast<std::uint32_t*>(out),
                           n_tokens, vocab,
                           {reinterpret_cast<float*>(scratch),
                            std::size_t(n_tokens) * kArgmaxParts * 2},
                           stream, row_stride);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream, std::uint32_t row_stride) {
  if (!row_stride)
    row_stride = vocab;
  if (row_stride < vocab || rows == 0 || rows > kTileDrafts || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
      logits, penalties, repeat, frequency, presence, partial, vocab,
      row_stride);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           row_stride);
}

void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream) {
  hip::elementwise::Transform(n, stream, [=] __device__(size_t i) {
    if (table[i] < 0)
      logits[i] = -INFINITY;
  });
}

void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream) {
  hipLaunchKernelGGL(GatherDraftLogitsKernel, dim3(1), dim3(n), 0, stream,
                     logits, table, prefix, n);
}

void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, std::uint32_t table_rows,
                   hipStream_t stream) {
  hip::elementwise::Transform(n, stream, [=] __device__(size_t i) {
    if (ids[i] >= prefix) {
      const auto row = ids[i] - prefix;
      ids[i] = row < table_rows ? static_cast<std::uint32_t>(table[row])
                                : UINT32_MAX;
    }
  });
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = hip::CandidateTiles(vocab);
  return std::max(tiles * kMtpCandidates, kMtpCandidateStride);
}

void VerificationCandidates(const float* logits, GreedyPenaltyRows penalties,
                            std::uint32_t* ids, std::uint32_t* scratch_ids,
                            sampling::LogitCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream,
                            std::uint32_t row_stride) {
  if (!row_stride)
    row_stride = vocab;
  if (row_stride < vocab || !logits || !ids || !scratch_ids || !out || !vocab ||
      !rows || rows > kTileDrafts)
    throw std::invalid_argument("invalid verification candidate shape");
  const auto stride = MtpCandidateWorkspaceSize(vocab);
  auto size = vocab;
  auto blocks = hip::CandidateTiles(size);
  VerificationCandidateTileKernel<true, kMtpCandidates>
      <<<dim3(blocks, rows), kThreads, 0, stream>>>(
          logits, penalties, nullptr, ids, size, vocab, stride, row_stride);
  auto* source = ids;
  auto* destination = scratch_ids;
  while (blocks > 1) {
    size = blocks * kMtpCandidates;
    blocks = hip::CandidateTiles(size);
    VerificationCandidateTileKernel<false, kMtpCandidates>
        <<<dim3(blocks, rows), kThreads, 0, stream>>>(logits, penalties, source,
                                                      destination, size, vocab,
                                                      stride, row_stride);
    std::swap(source, destination);
  }
  GatherVerificationCandidatesKernel<kMtpCandidates>
      <<<rows, kThreads, 0, stream>>>(logits, penalties, source, out, vocab,
                                      stride, row_stride);
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, std::uint32_t vocab,
                      hipStream_t stream, unsigned rows,
                      std::size_t row_stride) {
  if (!logits || !ids || !scratch_ids)
    throw std::invalid_argument("invalid MTP candidate scores");
  auto* scores = reinterpret_cast<float*>(ids + kMtpCandidates);
  hip::SelectCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                        stream, rows, row_stride,
                                        kMtpCandidateStride);
}

void ScoreLogprobs(const float* logits, const std::int32_t* targets,
                   ScoredLogprob* out, std::uint32_t rows, std::uint32_t vocab,
                   hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(ScoreLogprobsKernel, dim3(rows), dim3(kThreads), 0, stream,
                     logits, targets, out, vocab);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{SelectRowRange<float>};

}  // namespace gufo::models::qwen4exp::rocm
