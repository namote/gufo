#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/moe/low_bit.hpp"
#include "src/kernels/rocm/moe/nv_weight.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/kernels/rocm/recurrent/residual_conv.hpp"
#include "src/kernels/rocm/residual/mix.hpp"
#include "src/kernels/rocm/sampling/softcap.hpp"
// Text execution bindings.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/w8a8/direct_gemm.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2::hip {
namespace {
namespace ggml = ::gufo::hip::ggml;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 HIP launch ") + what + ": " +
                             hipGetErrorString(e));
}

struct ResidualInputs {
  MixStates states;
  const float* query;
  float* out;
  float* inverse;
  int width, queries, rows;
  __device__ void Prepare(unsigned, unsigned) const {}
  __device__ const float* Query(unsigned q) const {
    return query + size_t(q) * width;
  }
  __device__ const float* State(unsigned r, unsigned s, unsigned dim) const {
    return states.ptr[s] + size_t(r) * dim;
  }
  __device__ ::gufo::hip::residual::MixOutput Destination(unsigned r,
                                                          unsigned q,
                                                          unsigned dim) const {
    return {out + (size_t(r) * queries + q) * dim, nullptr, nullptr,
            inverse ? inverse + size_t(q) * rows + r : nullptr};
  }
};
}  // namespace

// ---------------------------------------------------------------------------------------------
std::size_t RowBytes(int type, std::size_t k) {
  std::size_t bytes = 0;
  switch (type) {
    case kTF32:
      return k % 4 ? 0 : k * 4;
    case kTF16:
    case kTBF16:
      return k % 8 ? 0 : k * 2;
    case kTQ8_0:
      return k % 32 ? 0 : k / 32 * 34;
    case kTNVFP4:
      return k % 64 ? 0 : k / 64 * 36;
    case kTQ5_0:
      return k % 32 ? 0 : k / 32 * 22;
    case kTIQ4_NL:
      return k % 32 ? 0 : k / 32 * 18;
    case kTIQ4_XS:
      return k % 256 ? 0 : k / 256 * 136;
    case kTQ4_K:
      return k % 256 ? 0 : k / 256 * 144;
    case kTQ5_K:
      return k % 256 ? 0 : k / 256 * 176;
    case kTQ6_K:
      return k % 256 ? 0 : k / 256 * 210;
    default:
      return bytes;
  }
}

void Gemm(hipStream_t s, int type, const void* w, int n, int k, const float* x,
          int ldx, float* out, int ldo, int t_count) {
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("inkling2: bad gemm shape");
  const auto format = static_cast<core::GgmlType>(type);
  if (type == kTQ8_0) {
    ::gufo::hip::LaunchQ8BlockGemm(w, x, out, t_count, n, k, ldx, ldo, s);
  } else if (type == kTF16) {
    ::gufo::hip::gemm::LaunchRows(static_cast<const __half*>(w), x, out,
                                  t_count, n, k, ldx, ldo, s);
  } else if (type == kTBF16) {
    ::gufo::hip::gemm::LaunchRows(static_cast<const hip_bfloat16*>(w), x, out,
                                  t_count, n, k, ldx, ldo, s);
  } else if (type == kTF32) {
    ::gufo::hip::gemm::LaunchRows(static_cast<const float*>(w), x, out, t_count,
                                  n, k, ldx, ldo, s);
  } else if (type == kTNVFP4) {
    if (!ggml::ProjectIndexed(format, w, nullptr, x, out, nullptr, n, k,
                              {.pairs = unsigned(t_count),
                               .ldx = size_t(ldx),
                               .ldy = size_t(ldo)},
                              ggml::Input::kF32, s))
      throw std::runtime_error("inkling2: NVFP4 projection failed");
  } else if (!ggml::ProjectRows(format, w, x, out, t_count, n, k, ldx, ldo,
                                s)) {
    throw std::runtime_error("inkling2: GGML projection failed");
  }
  Check(hipGetLastError(), "gemm");
}

void MoeGemm(hipStream_t s, int type, const void* w, int n, int k, int n_expert,
             const float* scale, const float* x, int ldx, int gather_div,
             const int* sorted_pairs, const int* offsets, float* out, int ldo,
             int n_pairs) {
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("inkling2: bad moe gemm shape");
  namespace moe = ::gufo::hip::moe;
  const moe::Rows map{.pairs = unsigned(n_pairs),
                      .experts = unsigned(n_expert),
                      .input_divisor = unsigned(gather_div ? gather_div : 1),
                      .ldx = size_t(ldx),
                      .ldy = size_t(ldo),
                      .destination = sorted_pairs,
                      .offsets = offsets,
                      .scale = scale,
                      .entries = unsigned(n_pairs)};
  static_assert(kTNVFP4 == moe::NvWeight::gguf_type);
  if (!ggml::ProjectIndexed(static_cast<core::GgmlType>(type), w, nullptr, x,
                            out, nullptr, n, k, map, ggml::Input::kF32, s))
    throw std::runtime_error("inkling2: expert projection failed");
  Check(hipGetLastError(), "moe_gemm");
}

void EmbedRows(hipStream_t s, int type, const void* w, int k, const int* ids,
               int t_count, float* out, int ldo) {
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("inkling2: bad embedding shape");
  ::gufo::hip::embedding::Lookup(w, static_cast<core::GgmlType>(type), ids, 0,
                                 out, k, t_count, ldo, 1, s);
  Check(hipGetLastError(), "embed");
}

void RmsNorm(hipStream_t s, const float* x, int ldx, const float* w, float* out,
             int ldo, int dim, int rows, float eps, void* out16) {
  if (rows <= 0)
    return;
  ::gufo::hip::norm::RmsRows(x, ldx, w, out, ldo, dim, rows, eps, s,
                             static_cast<_Float16*>(out16));
  Check(hipGetLastError(), "rmsnorm");
}

void Conv(hipStream_t s, const float* x, const float* state, const float* w,
          const float* dyn, float* out, int t_count, int channels, int hd,
          float scale) {
  const dim3 grid((channels + 127) / 128, t_count);
  ::gufo::hip::recurrent::ResidualConvKernel<<<grid, 128, 0, s>>>(
      ::gufo::hip::recurrent::PlainResidualConv{x, state, w, dyn, out, channels,
                                                hd, scale},
      channels);
  Check(hipGetLastError(), "conv");
}

void Mix(hipStream_t s, const MixStates& states, const float* query, int nq,
         int dim, int t_count, float* out, float eps, float* inv_out) {
  if (nq > 4 || states.n > 8)
    throw std::runtime_error("inkling2: mix too large");
  ::gufo::hip::residual::AttentionMix<<<dim3(nq, t_count), 256,
                                        sizeof(float) * (2 * states.n), s>>>(
      ResidualInputs{states, query, out, inv_out, dim, nq, t_count}, states.n,
      dim, eps);
  Check(hipGetLastError(), "mix");
}
void ConvStateUpdate(hipStream_t s, const float* x, float* state, int t_count,
                     int channels) {
  ::gufo::hip::moe::SaveCombinedHistory(s, x, state, state, t_count, channels,
                                        1);
  Check(hipGetLastError(), "conv_state");
}
void ConvStateCapture(hipStream_t s, const float* x, const float* old_state,
                      float* dst_state, int t_count, int channels) {
  ::gufo::hip::moe::SaveCombinedHistory(s, x, old_state, dst_state, t_count,
                                        channels, 1);
  Check(hipGetLastError(), "conv_state_capture");
}
void Add(hipStream_t s, const float* a, const float* b, float* out, int n) {
  ::gufo::hip::elementwise::Add(a, b, out, n, s);
  Check(hipGetLastError(), "add");
}
void Copy(hipStream_t s, const float* a, float* out, int n) {
  Check(hipMemcpyAsync(out, a, static_cast<size_t>(n) * 4,
                       hipMemcpyDeviceToDevice, s),
        "copy");
}

void RouterTopK(hipStream_t s, const float* logits, const float* bias, int* ids,
                float* wts, int t_count, int n_expert, int n_used,
                float route_scale) {
  ::gufo::hip::moe::SigmoidTopK(logits, bias, ids, wts, t_count, n_expert,
                                n_used, route_scale, s);
  Check(hipGetLastError(), "router");
}
void Situ(hipStream_t s, const float* gu, float* out, int n_ff, int rows,
          float beta, float lb) {
  ::gufo::hip::moe::SituPairs(s, gu, out, n_ff, rows, beta, lb);
  Check(hipGetLastError(), "expert activation");
}
void MoeCombine(hipStream_t s, const float* y, const float* wts, float* out,
                int dim, int t_count, int n_used) {
  ::gufo::hip::moe::MoeEpilogue(y, wts, nullptr, nullptr, 0, out, t_count,
                                n_used, dim, s);
  Check(hipGetLastError(), "expert combine");
}
void Softcap(hipStream_t s, float* x, std::int64_t n, float cap) {
  ::gufo::hip::elementwise::Transform(n,s,[=] __device__(size_t i) {
    x[i]=::gufo::hip::logits::Softcap(x[i],cap);
  });
  Check(hipGetLastError(), "softcap");
}

}  // namespace gufo::models::inkling2::hip
