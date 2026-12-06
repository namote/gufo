#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"

namespace gufo::minimax_h3::dit_ops {
namespace {
void Attend(const uint16_t* q, const uint16_t* k, const uint16_t* v,
            uint16_t* out, unsigned rows, unsigned heads, bool packed,
            hipStream_t stream) {
  using namespace ::gufo::hip::attention;
  using B = hip_bfloat16;
  constexpr unsigned width = kDitHeadDimension;
  const unsigned padded = (rows + 31) / 32 * 32;
  DenseRows<B> map{reinterpret_cast<const B*>(q),
                   reinterpret_cast<const B*>(k),
                   reinterpret_cast<const B*>(v),
                   reinterpret_cast<B*>(out),
                   rows,
                   width,
                   1,
                   width,
                   width,
                   packed ? 1U : width,
                   packed ? padded : 1U,
                   width * (packed ? padded : rows),
                   width * heads,
                   1.F / sqrtf(float(width))};
  map.q_head_stride = size_t(rows) * width;
  map.k_head_stride = map.q_head_stride;
  map.packed_output = packed;
  LaunchWmmaRows<width, true>(map, rows, heads, stream);
}
}  // namespace
void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream) {
  Attend(query, key, value, output, rows, heads, false, stream);
}

void LaunchProjectionAttention(const std::uint16_t* query,
                               const std::uint16_t* key,
                               const std::uint16_t* packed_values,
                               std::uint16_t* output, std::uint32_t rows,
                               std::uint32_t heads, hipStream_t stream) {
  Attend(query, key, packed_values, output, rows, heads, true, stream);
}

}  // namespace gufo::minimax_h3::dit_ops
