#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/recurrent/gdn.hpp"

namespace gufo::hip::recurrent {

/// Chunked prefill of a gated delta mixer (GdnHeads of ChunkedDeltaShape):
/// the recurrence of GdnKernel over `n_tokens` tokens, computed as Gated
/// DeltaNet over the n_tokens * steps delta sub-steps in chunks of
/// kDeltaChunk, each chunk in its WY form (I + A) W = beta (V - exp(G) K S^T)
/// with F16 WMMA operands, F32 accumulation, an F32 solve and every decay an
/// exponential of a non-positive F32 difference of cumulative log-decays
/// (derivation and error bound: tests/kernels/delta_chunk_math_test.cpp).
/// Reads GatedDeltaNet's prepared rows: values from the convolved rows
/// `conv_out` (Channels floats per token), the normalized queries `qn` and
/// keys `kn`, the alpha/beta rows; writes the raw output rows
/// [n_tokens][v_heads * values] (S q / sqrt(keys)) to `raw`, the end state
/// in place (`format`) and, with `checkpoint.state`, the state after
/// `checkpoint.tokens` tokens. No rollback records: speculative passes keep
/// the token-serial routes. False, with nothing launched, for heads outside
/// ChunkedDeltaShape.
bool LaunchGdnChunks(const float* conv_out, const float* qn, const float* kn,
                     const float* alpha_beta, const float* a, const float* dt,
                     void* state, GdnStateFormat format, float* raw,
                     std::uint32_t n_tokens, std::uint32_t k_heads,
                     std::uint32_t v_heads, const GdnHeads& heads,
                     GdnCheckpoint checkpoint, hipStream_t stream);

const void* GdnChunksCodeObject() noexcept;

}  // namespace gufo::hip::recurrent
