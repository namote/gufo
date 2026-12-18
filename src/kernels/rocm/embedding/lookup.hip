#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/embedding/lookup_ops.hpp"

namespace gufo::hip {

embedding::BroadcastLookup embedding::ResolveEmbeddingBroadcast(
    core::GgmlType type, unsigned width) {
  return ResolveBroadcastLookup(type, width);
}
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           std::uint32_t token_id, float* out_hidden,
                           std::size_t hidden_size, hipStream_t stream) {
  embedding::Lookup<std::uint32_t>(table, type, nullptr, token_id, out_hidden,
                                   hidden_size, 1, hidden_size, 1, stream);
}
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           const std::uint32_t* d_token_id, float* out_hidden,
                           std::size_t hidden_size, hipStream_t stream) {
  embedding::Lookup<std::uint32_t>(table, type, d_token_id, 0, out_hidden,
                                   hidden_size, 1, hidden_size, 1, stream);
}
void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                  const std::uint32_t* token_ids,
                                  float* out_hidden, std::size_t batch_size,
                                  std::size_t hidden_size, hipStream_t stream) {
  embedding::Lookup(table, type, token_ids, 0, out_hidden, hidden_size,
                    batch_size, hidden_size, 1, stream);
}

}  // namespace gufo::hip
#endif
