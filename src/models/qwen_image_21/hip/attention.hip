#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
namespace gufo::models::qwen_image_21::hip {
namespace {
struct AttentionView : ::gufo::hip::attention::DenseRows<hip_bfloat16> {
  unsigned offset;
  const int* limits;
  struct Row : DenseRows::Row {
    int end;
    __device__ int End() const { return end; }
  };
  __device__ Row operator()(unsigned local, unsigned head,
                            unsigned split) const {
    const unsigned t = offset + local;
    return {DenseRows::operator()(t, head, split),
            limits ? limits[t] : int(keys)};
  }
};
}  // namespace
void FusedAttention128(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                       uint16_t* out, int heads, int rows, int count, int start,
                       hipStream_t stream, int query_count, const int* limits) {
  constexpr unsigned width = 128;
  AttentionView view{{reinterpret_cast<const hip_bfloat16*>(q),
                      reinterpret_cast<const hip_bfloat16*>(k),
                      reinterpret_cast<const hip_bfloat16*>(v),
                      reinterpret_cast<hip_bfloat16*>(out), unsigned(count),
                      width, 1, width, width, width, 1, unsigned(count) * width,
                      unsigned(heads) * width, 0.08838834764831845F},
                     unsigned(start),
                     limits};
  view.q_head_stride = size_t(rows) * width;
  view.k_head_stride = size_t(count) * width;
  ::gufo::hip::attention::LaunchWmmaRows<128, true, true>(view, query_count,
                                                          heads, stream);
}
}  // namespace gufo::models::qwen_image_21::hip