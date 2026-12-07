#include "src/core/weights/encoding.hpp"
#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/embedding/gather.hpp"
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"
#include "src/kernels/rocm/norm/mapped.hpp"
#include "src/kernels/rocm/norm/squared.hpp"
#include "src/kernels/rocm/sampling/linear.hpp"
#include "src/kernels/rocm/w8a8/row_scale.hpp"
// Kernels of the Inkling 2 Mini DSpark drafter. The drafter only proposes
// tokens: the target verifies every one of them exactly, so these kernels are
// written for speed and plain F32 arithmetic, not for a fixed rounding order.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/kernels/rocm/attention/appended.hpp"
#include "src/kernels/rocm/kv/store.hpp"
#include "src/kernels/rocm/w8a8/projection.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/inkling2/hip/dspark.hpp"

namespace gufo::models::inkling2::dsp {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark ") + what + ": " +
                             hipGetErrorString(e));
}

struct FeatureMix {
  MixArgs args;
  struct FeatureRow {
    const float *features, *alpha, *weight;
    float* out;
    _Float16* half;
    __device__ float Read(unsigned c) const {
      float sum = 0;
      for (unsigned i = 0; i < kFeat; ++i)
        sum += alpha[i] * features[size_t(i) * kEmbd + c];
      return sum;
    }
    __device__ void Store(unsigned c, float v) const {
      const float value = v * weight[c];
      out[c] = value;
      if (half)
        half[c] = static_cast<_Float16>(value);
    }
  };
  __device__ FeatureRow Row(unsigned r, unsigned j) const {
    const auto base = size_t(r) * kFeat * kEmbd;
    const auto ld = args.ld16 ? args.ld16 : args.n;
    return {args.feat + base, args.alpha[j], args.w[j],
            args.out + base + j * kEmbd,
            j < kLayers ? args.out16 + (size_t(j) * ld + r) * kEmbd : nullptr};
  }
};

// Four independently stored vectors form the joint input. This mapping keeps
// the gathered embedding on device when replaying a captured proposal.
struct JointRows {
  MarkovArgs a;
  template<unsigned>
  __device__ void Project(unsigned row, unsigned, unsigned, unsigned) const {
    using ::gufo::hip::gemm::RowDot;
    const auto* w =
        reinterpret_cast<const hip_bfloat16*>(a.wj) + size_t(row) * kJoint;
    const auto* emb =
        reinterpret_cast<const hip_bfloat16*>(a.w1) + size_t(*a.prev) * kRank;
    const float v = RowDot(w, a.state, kRank) + RowDot(w + kRank, emb, kRank) +
                    RowDot(w + 2 * kRank, a.h + size_t(a.row) * kEmbd, kEmbd) +
                    RowDot(w + 2 * kRank + kEmbd, a.f, kEmbd);
    if (threadIdx.x % 32 == 0)
      a.joint[row] = v + a.bj[row];
  }
};

// The joint, feature and hidden projections share an activation tile.
struct Gemv8Set {
  ::gufo::hip::w8a8::Projection<float> matrices[3];
  unsigned count, k_blocks;
  __device__ auto operator()(unsigned tile) const {
    unsigned index = 0;
    while (index + 1 < count) {
      const auto tiles = (matrices[index].rows + 15) / 16;
      if (tile < tiles)
        break;
      tile -= tiles;
      ++index;
    }
    return matrices[index].Slice(tile, k_blocks);
  }
};
// The score dictionary is a regular [vocabulary,rank] matrix. Its vectors
// and residuals belong to separate active lanes of the proposal pass.
template<class W>
struct ScoreRows {
  const W* weights;
  const float* scale;
  const float* bias;
  LrBatch lanes;
  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned first, unsigned count,
                          unsigned width) const {
    float products[Tokens];
    ::gufo::hip::gemm::RowDotsFrom(
        weights + size_t(row) * width,
        [&](unsigned t) { return lanes.lat[first + t]; }, width, count,
        products);
    if (threadIdx.x % 32 == 0) {
      for (unsigned j = 0; j < count; ++j) {
        const unsigned t = first + j;
        const float dot = scale ? scale[row] * products[j] : products[j];
        lanes.out[t][row] = lanes.base[t][row] + dot + bias[row];
      }
    }
  }
};

}  // namespace

void Mix(hipStream_t s, const MixArgs& a) {
  ::gufo::hip::norm::
      MappedRows<<<dim3(a.n, kFeat), 256, kEmbd * sizeof(float), s>>>(
          FeatureMix{a}, kEmbd, a.eps);
  Chk("mix");
}
void KvStore(hipStream_t s, const KvStoreArgs& a) {
  gufo::hip::WriteRopeRingKv(a.k, a.v, a.knorm, reinterpret_cast<__half*>(a.kc),
                             reinterpret_cast<__half*>(a.vc), a.ldk, a.ldv,
                             a.pos0, a.cap, a.n, kKvHeads, kHead, a.theta,
                             a.eps, s);
  Chk("kv_store");
}
void Embed(hipStream_t s, const void* token_embd, int type,
           const float* tok_norm, const int* anchor, const float* mask,
           const float* w, float* x, float* h, _Float16* h16, float eps) {
  if (!core::weights::UploadAccepts(core::weights::UploadRole::kRequantizeBf16,
                                    static_cast<core::GgmlType>(type)))
    throw std::runtime_error("inkling2 dspark: embedding type");
  ::gufo::hip::embedding::Lookup(token_embd, static_cast<core::GgmlType>(type),
                                 anchor, 0, x, kEmbd, 1, kEmbd, 1, s);
  ::gufo::hip::norm::RmsRows(x, kEmbd, tok_norm, x, kEmbd, kEmbd, 1, eps, s);
  ::gufo::hip::embedding::CopyIndexedRows<<<kBlock - 1, 256, 0, s>>>(
      mask, nullptr, x + kEmbd, kEmbd);
  ::gufo::hip::norm::RmsRows(x, kEmbd, w, h, kEmbd, kEmbd, kBlock, eps, s, h16);
  Chk("embed");
}
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps) {
  ::gufo::hip::NormalizeRotaryQK(q, k, qnorm, knorm,
                                 reinterpret_cast<const unsigned*>(pos), kBlock,
                                 kHeads, kKvHeads, kHead, theta, eps, s);
  Chk("qk");
}
void Attn(hipStream_t s, AttnArgs a, unsigned position) {
  a.nsplits = kProposalAttention.Splits(position, a.first, a.window);
  gufo::hip::attention::AppendedAttention<kHead>(a, kBlock, kHeads, kKvHeads,
                                                 s);
  Chk("attention");
}
void AddNorm(hipStream_t s, float* x, const float* y, const float* w, float* h,
             _Float16* h16, int n, float eps) {
  ::gufo::hip::norm::RmsRows(x, kEmbd, w, h, kEmbd, kEmbd, n, eps, s, h16,
                             nullptr, 1, nullptr, y, x);
  Chk("add_norm");
}
void Swiglu(hipStream_t s, const float* g, const float* u, _Float16* out16,
            int n, float* out32) {
  ::gufo::hip::activation::SwiGlu(g, u, out32, nullptr, 1, n, n, s,
                                  reinterpret_cast<__half*>(out16));
  Chk("swiglu");
}
void MarkovStep(hipStream_t s, const MarkovArgs& a) {
  // lat lives right after the joint rows
  float* lat = a.joint + 3 * kRank;
  ::gufo::hip::gemm::LaunchRowMap(JointRows{a}, 1, 3 * kRank, kJoint, s);
  ::gufo::hip::elementwise::Transform(kRank, s, [=] __device__(size_t i) {
    const float gate = ::gufo::hip::activation::SigmoidF(a.joint[i]);
    const float candidate = tanhf(a.joint[kRank + i]);
    a.state[i] = candidate + gate * (a.state[i] - candidate);
    lat[i] = tanhf(a.joint[2 * kRank + i]);
  });
  Chk("markov");
}
void RowNormSqBf16(hipStream_t s, const uint16_t* src, int rows, float* out) {
  ::gufo::hip::norm::SquaredRows<<<(rows + 7) / 8, 256, 0, s>>>(
      reinterpret_cast<const hip_bfloat16*>(src), rows, kRank, out);
  Chk("row norm");
}
void QuantizeScoreRows(hipStream_t s, const uint16_t* src, int n, int8_t* q,
                       float* scale) {
  ::gufo::hip::w8a8::QuantizeRowScale<<<(n + 7) / 8, 256, 0, s>>>(
      reinterpret_cast<const hip_bfloat16*>(src), n, kRank, q, scale);
  Chk("quant pt bf16");
}
void LrLogits8Batch(hipStream_t s, const int8_t* pt, const float* ps,
                    const float* cb, const LrBatch& batch, int n) {
  ::gufo::hip::gemm::LaunchRowMap(ScoreRows<int8_t>{pt, ps, cb, batch},
                                  batch.count, n, kRank, s);
  Chk("lr logits");
}
void LrLogitsBf16Batch(hipStream_t s, const uint16_t* pt, const float* cb,
                       const LrBatch& batch, int n) {
  ::gufo::hip::gemm::LaunchRowMap(
      ScoreRows<hip_bfloat16>{reinterpret_cast<const hip_bfloat16*>(pt),
                              nullptr, cb, batch},
      batch.count, n, kRank, s);
  Chk("lr logits bf16");
}
void Argmax(hipStream_t s, const float* logits, int n, const int* map,
            float* ws, int* tokens, int row, int* prev, float* conf) {
  ::gufo::hip::linear_sampling::LinearRows<float> args{.logits = logits,
                                                       .vocab = n,
                                                       .workspace = ws,
                                                       .out = tokens + row,
                                                       .map = map,
                                                       .previous = prev,
                                                       .confidence = conf + row,
                                                       .greedy = true};
  ::gufo::hip::linear_sampling::SampleRows(args, 1, 128, s);
  Chk("argmax");
}
void Gemv8N(hipStream_t s, int n, const void* const* w, const int* m, int k,
            const _Float16* x, float* const* y, int nrows, void* qa,
            float* qs) {
  namespace q8 = ::gufo::hip::w8a8;
  Gemv8Set set{};
  if (n < 1 || unsigned(n) > std::size(set.matrices) || nrows < 1 || k <= 0 ||
      k % 32)
    throw std::runtime_error("inkling2 dspark: gemv8 shape");
  set.count = n;
  set.k_blocks = k / 32;
  unsigned tiles = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] <= 0)
      throw std::runtime_error("inkling2 dspark: empty projection");
    set.matrices[i] = {w[i], y[i], unsigned(m[i]), unsigned(m[i])};
    tiles += (unsigned(m[i]) + 15) / 16;
  }
  q8::QuantizeTiled<q8::Layout::kSplit>(x, qa, qs, nrows, k, s);
  q8::TileInput<true> activations{qa, qs, set.k_blocks};
  q8::SplitQ8Gemm<4><<<dim3(tiles, (nrows + 15) / 16), 128, 0, s>>>(
      set, activations, nrows, k);
  Chk("gemv8");
}
void ProjectContext(hipStream_t stream, const void* weights,
                    const _Float16* inputs, float* output, unsigned rows) {
  namespace moe = ::gufo::hip::moe;
  if (!rows)
    return;
  moe::RegularHalfItems items{weights, inputs, rows, rows >= 256 ? 128U : 64U};
  moe::IndexedHalfGemm<<<items.Size() * ((kKV + 63) / 64), 256, 0, stream>>>(
      items, moe::DenseRows{output, kKV}, kKV, kEmbd, moe::IndexedQ8Weights{});
  Chk("context projection");
}
void Gemv8(hipStream_t s, const void* w, int m, int k, const _Float16* x,
           float* y, int nrows, void* qa, float* qs) {
  Gemv8N(s, 1, &w, &m, k, x, &y, nrows, qa, qs);
}
void CoupledSample(hipStream_t s, const float* logits, int n, const int* map,
                   float softcap, float temperature, float min_p, float u,
                   float* ws, int* tokens, int row, int* prev, float* conf) {
  ::gufo::hip::linear_sampling::LinearRows<float> args{
      .logits = logits,
      .vocab = n,
      .workspace = ws,
      .out = tokens + row,
      .temperature = temperature,
      .minimum = min_p,
      .cap = softcap,
      .uniform = u,
      .map = map,
      .previous = prev,
      .confidence = conf + row};
  ::gufo::hip::linear_sampling::SampleRows(args, 1, 128, s);
  Chk("coupled sample");
}
void ToHalf(hipStream_t s, const float* src, std::size_t n, _Float16* dst) {
  ::gufo::hip::elementwise::Convert(src, dst, n, s);
  Chk("to half");
}
void GatherQ8Rows(hipStream_t s, const void* src, const int* ids, int n,
                  void* dst) {
  ::gufo::hip::embedding::CopyIndexedRows<<<n, 256, 0, s>>>(
      static_cast<const uint8_t*>(src), ids, static_cast<uint8_t*>(dst),
      (kEmbd / 32) * sizeof(::gufo::hip::Q8_0Block));
  Chk("gather");
}

}  // namespace gufo::models::inkling2::dsp
