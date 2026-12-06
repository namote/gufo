#include <cmath>

#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/normalized_qkv.hpp"
#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/models/embedding_gemma2/hip/vision_ops.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
namespace device = ::gufo::hip;
using BF = hip_bfloat16;
const BF* B(const void* p) {
  return static_cast<const BF*>(p);
}
BF* B(void* p) {
  return static_cast<BF*>(p);
}

}  // namespace

void LaunchVisionPixels(const float* pixels, void* bf16, std::size_t count,
                        hipStream_t stream) {
  auto* out = B(bf16);
  device::elementwise::Transform(count, stream, [=] __device__(size_t i) {
    out[i] = BF(2.F * (pixels[i] - .5F));
  });
}
void LaunchVisionPositions(const float* projected, const void* table,
                           float* state, std::size_t patches,
                           std::uint32_t columns, hipStream_t stream) {
  const auto* pos = B(table);
  device::elementwise::Transform(
      patches * 768, stream, [=] __device__(size_t i) {
        const auto p = i / 768, c = i % 768;
        state[i] = projected[i] + float(pos[(p % columns) * 768 + c]) +
                   float(pos[(10240 + p / columns) * 768 + c]);
      });
}
void LaunchVisionQkv(const float* qkv, const void* query_norm,
                     const void* key_norm, void* query, void* key, void* value,
                     std::size_t patches, std::uint32_t columns,
                     hipStream_t stream) {
  device::attention::NormalizedQkv<<<dim3(patches, 36), 256, 0, stream>>>(
      qkv, B(query_norm), B(key_norm), B(query), B(key), B(value), 12, 12, 64,
      32, 1e-6F, [=] __device__(size_t p, unsigned pair) {
        return device::attention::HeadPhase(
            100.F, 32, pair % 16, pair < 16 ? p % columns : p / columns,
            nullptr);
      });
}
void LaunchVisionAttention(const void* query, const void* key,
                           const void* value, void* context,
                           std::size_t patches, hipStream_t stream) {
  device::attention::DenseRows<BF> map{
      B(query), B(key), B(value), B(context), unsigned(patches),
      64,       1,      768,      768,        768,
      1,        64,     768,      1.F};
  device::attention::LaunchPerQuery<64>(map, patches, 12, 1, stream);
}
void LaunchVisionPool(const float* state, void* pooled, std::uint32_t rows,
                      std::uint32_t columns, hipStream_t stream) {
  auto* out = B(pooled);
  device::norm::AffineRows(
      rows * columns / 9, 768, 1e-6F, false, stream,
      [=] __device__(size_t t, size_t c) {
        const auto x = t % (columns / 3) * 3, y = t / (columns / 3) * 3;
        float sum = 0;
        for (unsigned dy = 0; dy < 3; ++dy)
          for (unsigned dx = 0; dx < 3; ++dx)
            sum += state[((y + dy) * columns + x + dx) * 768 + c] / 9.F;
        return sum * sqrtf(768.F);
      },
      [=] __device__(size_t r, size_t c, float unit) {
        out[r * 768 + c] = BF(unit);
      });
}
void LaunchVisionInsert(const float* features, float* state, void* embeddings,
                        std::size_t tokens, hipStream_t stream) {
  auto* out = B(embeddings);
  device::elementwise::Transform(tokens * 512, stream,
                                 [=] __device__(size_t i) {
                                   out[i] = BF(features[i]);
                                   state[i] = float(out[i]);
                                 });
}
}  // namespace gufo::models::embedding_gemma2::hip
