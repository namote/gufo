#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::hip {

namespace embedding {
using BroadcastLookup = void (*)(const void* table, const std::int32_t* ids,
                                 float* out, std::uint32_t rows,
                                 std::uint32_t width, std::uint32_t streams,
                                 hipStream_t stream);
/// The broadcast lookup of a `type` table of rows `width` wide
/// (ResolveBroadcastLookup), callable from host-only translation units;
/// null for a type or width it has no kernel for.
BroadcastLookup ResolveEmbeddingBroadcast(core::GgmlType type, unsigned width);
}  // namespace embedding

/// Asynchronously copies embedding row for token_id into out_hidden
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           std::uint32_t token_id, float* out_hidden,
                           std::size_t hidden_size,
                           hipStream_t stream = nullptr);

/// Asynchronously copies embedding row for *d_token_id into out_hidden
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           const std::uint32_t* d_token_id, float* out_hidden,
                           std::size_t hidden_size,
                           hipStream_t stream = nullptr);

/// Batched Embedding lookup for B tokens
void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                  const std::uint32_t* token_ids,
                                  float* out_hidden, std::size_t batch_size,
                                  std::size_t hidden_size,
                                  hipStream_t stream = nullptr);

}  // namespace gufo::hip
#endif
