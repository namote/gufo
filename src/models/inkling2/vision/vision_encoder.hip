// Inkling 2 Mini vision encoder: kernels + host driver. MIT.
// Reference: llama.cpp tools/mtmd/models/inkling2v.cpp, mtmd-graph.cpp
// (build_vit, build_inp, resize_position_embeddings, build_rope_2d,
// build_patch_merge_permute) at e412c6f.
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

#include "src/core/gguf_config_schema.hpp"
#include "src/core/hip/device_buffer.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/media/image_resize.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/gguf_binder.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/families/decoder/definition.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/families/vision/block.hpp"
#include "src/kernels/rocm/activation/functions.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/gemm/row_projection.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/kernels/rocm/vision/patch.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"
#include "vision_encoder.hpp"

namespace gufo::models::inkling2::vision {
namespace {

using core::GgmlType;
constexpr int kEmbd = 1024, kHeads = 16, kHeadDim = 64, kFfn = 4096,
              kLayers = 23;
constexpr int kPosGrid = 32;  // learned position table is 32 x 32
constexpr int kPatchElems = kPatch * kPatch * 3;  // 1200

typedef float v8f __attribute__((ext_vector_type(8)));

enum Epi { kEpiStore = 0, kEpiGelu = 1, kEpiResScale = 2 };

__device__ __forceinline__ float gelu_erf(float x) {
  return ::gufo::hip::activation::GeluErf(x);
}

// f32 -> f16 of a value first rounded to f32: the empty asm keeps the
// compiler from fusing the producing FMA into a single-rounding v_fma_mix.
__device__ __forceinline__ _Float16 to_h(float x) {
  asm("" : "+v"(x));
  return (_Float16)x;
}

// f16(a * b) rounded once, as the scaled f32 -> f16 conversion compiles
// (v_fma_mixlo_f16 a, b, -0).
__device__ __forceinline__ _Float16 mul_to_h(float a, float b) {
  uint32_t r;
  asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)" : "=v"(r) : "v"(a), "v"(b));
  return __builtin_bit_cast(_Float16, uint16_t(r));
}

__device__ __forceinline__ void epilogue(float v, int m, int n, int ldc,
                                         const float* bias, const float* ls,
                                         float* C, int epi) {
  if (bias)
    v += bias[n];
  if (epi == kEpiGelu)
    v = gelu_erf(v);
  float* c = C + size_t(m) * ldc + n;
  if (epi == kEpiResScale)
    *c += ls[n] * v;
  else
    *c = v;
}

// The value of lane ln of the other 16-lane half (ln ^ 16).
// Vision epilogues for the shared GEMM's F32 output fragments.
enum FastEpi { kFStore = 0, kFResScale = 1, kFGeluH = 2, kFQkv = 3 };

struct FastEpiArgs {
  const float* bias{};  // [N] or null
  const float* ls{};    // kFResScale
  float* C{};           // kFStore / kFResScale (f32, row stride ldc)
  int ldc{};
  _Float16* H{};  // kFGeluH: f16 rows (stride ldc); kFQkv: Q rows (stride 1024)
  // kFQkv: Q (scaled by qscale), K and V^T (per column, keys contiguous,
  // stride ldvt), 2-D RoPE on Q and K from rope[pos][16] = (cos, sin).
  _Float16 *K16{}, *VT{};
  int ldvt{}, gw{};
  float qscale{};
  const float2* rope{};
};

// kFQkv epilogue for one 16-row tile of the wave: columns 0..1023 -> Q,
// 1024..2047 -> K (bias, 2-D RoPE, f16; Q also scaled by qscale), 2048.. ->
// V^T (bias, f16). The section is uniform per wave.
template<int TN>
__device__ __forceinline__ void qkv_epilogue(const v8f (&acc)[TN], int mrow,
                                             int ncol, int M, int lane,
                                             const FastEpiArgs& e) {
  const int ln = lane & 15, hi = lane >> 4;
  const int sec = ncol >> 10;  // 0 Q, 1 K, 2 V
#pragma unroll
  for (int tn = 0; tn < TN; tn++) {
    const int n = ncol + 16 * tn + ln, c = n & 1023;
    const float bn = e.bias[n];
    if (sec == 2) {
      // V^T: gather 8 consecutive rows per lane, one 16-byte store
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        v[i] = acc[tn][i] + bn;
      float r[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        r[j] = gufo::hip::XorLane(hi ? v[j] : v[4 + j], 16);
      typedef _Float16 v8h __attribute__((ext_vector_type(8)));
      v8h o;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        o[2 * j] = to_h(hi ? r[j] : v[j]);
        o[2 * j + 1] = to_h(hi ? v[4 + j] : r[j]);
      }
      if (mrow < M)  // rows up to ldvt (a multiple of 128) are masked
        *reinterpret_cast<v8h*>(e.VT + size_t(c) * e.ldvt + mrow + 8 * hi) = o;
      continue;
    }
    const int d = c & 63, half = d >> 5, i2 = (d & 31) >> 1;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int m = mrow + 2 * i + hi;
      const float x = acc[tn][i] + bn;
      const float px = __shfl_xor(x, 1);
      const int pos = min(m, M - 1);
      const int pw = pos == 0 ? 0 : (pos - 1) % e.gw + 1,
                ph = pos == 0 ? 0 : (pos - 1) / e.gw + 1;
      const float2 cs = e.rope[(half == 0 ? pw : ph) * 16 + i2];
      // k_rope's contraction: x0 cs - x1 sn = fma(x0, cs, -(x1 sn)),
      // x0 sn + x1 cs = fma(x1, cs, x0 sn)
      const float y = (d & 1) == 0 ? __builtin_fmaf(x, cs.x, -(px * cs.y))
                                   : __builtin_fmaf(x, cs.x, px * cs.y);
      if (m < M) {
        if (sec == 0)
          e.H[size_t(m) * kEmbd + c] = mul_to_h(y, e.qscale);
        else
          e.K16[size_t(m) * kEmbd + c] = to_h(y);
      }
    }
  }
}

template<int Epi>
struct VisionOutput {
  FastEpiArgs ep;
  __device__ void Write(v8f acc, unsigned t, unsigned r, unsigned tokens,
                        unsigned rows) const {
    const unsigned lane = threadIdx.x % 32, col = r + lane % 16;
    if constexpr (Epi == kFQkv) {
      const v8f fragment[]{acc};
      qkv_epilogue(fragment, t, r, tokens, lane, ep);
    } else {
      if (col >= rows)
        return;
      const float bias = ep.bias ? ep.bias[col] : 0;
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned token = t + 2 * i + lane / 16;
        if (token >= tokens)
          continue;
        const float v = acc[i] + bias;
        const auto off = size_t(token) * ep.ldc + col;
        if constexpr (Epi == kFGeluH)
          ep.H[off] = to_h(gelu_erf(v));
        else if constexpr (Epi == kFResScale)
          ep.C[off] += ep.ls[col] * v;
        else
          ep.C[off] = v;
      }
    }
  }
};
template<class W>
struct VisionRefRows {
  const W* weights;
  const float *x, *bias, *scale;
  float* y;
  int ldw, ldx, ldy, epi;
  template<unsigned Tokens>
  __device__ void Project(unsigned r, unsigned t, unsigned n,
                          unsigned k) const {
    float sums[Tokens];
    const auto* w = weights + size_t(r) * ldw;
    if constexpr (std::is_same_v<W, ::gufo::hip::Q8_0Block>) {
      for (unsigned j = 0; j < n; ++j)
        sums[j] = ::gufo::hip::Q8BlockLaneDot(w, 0, x + (size_t(t) + j) * ldx,
                                              k, threadIdx.x % 32);
    } else
      ::gufo::hip::gemm::RowDots(w, x + size_t(t) * ldx, k, ldx, n, sums);
    if (threadIdx.x % 32 == 0)
      for (unsigned j = 0; j < n; ++j)
        epilogue(sums[j], t + j, r, ldy, bias, scale, y, epi);
  }
};

namespace patch = ::gufo::hip::vision;
void PatchInput(hipStream_t stream, const uint8_t* img, int w, int h, int gw,
                int gh, const float* mean, const float* stddev, float* out) {
  patch::Patchify(img, out, w, h, gw, kPatch, 1, 1, 0, gw * gh, -1, stream,
                  [=] __device__(float x, unsigned c) {
                    return (x - mean[c]) / stddev[c];
                  });
}
void AddPosition(hipStream_t stream, const float* emb, const float* cls,
                 const float* cls_pos, const float* table, int gw, int gh,
                 float* out) {
  ::gufo::hip::elementwise::Transform(
      size_t(gw * gh + 1) * kEmbd, stream, [=] __device__(size_t i) {
        const unsigned t = i / kEmbd, c = i % kEmbd;
        if (!t)
          out[i] = cls[c] + cls_pos[c];
        else
          out[i] = emb[i - kEmbd] +
                   patch::Position(table, c, kEmbd,
                                   patch::PatchCoordinate(t - 1, gw, 1), gw, gh,
                                   kPosGrid, false, [](float v) { return v; });
      });
}
void Rotate(hipStream_t s, float* q, float* k, int gw, int rows, float theta) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * kEmbd / 2, s, [=] __device__(size_t i) {
        const unsigned t = i / (kEmbd / 2), p = i % (kHeadDim / 2),
                       axis = kHeadDim / 4;
        const unsigned pos =
            t ? (p < axis ? (t - 1) % gw : (t - 1) / gw) + 1 : 0;
        auto phase = ::gufo::hip::attention::HeadPhase(theta, axis * 2,
                                                       p % axis, pos, nullptr);
        auto a = phase.Rotate(q[2 * i], q[2 * i + 1]),
             b = phase.Rotate(k[2 * i], k[2 * i + 1]);
        q[2 * i] = a.x;
        q[2 * i + 1] = a.y;
        k[2 * i] = b.x;
        k[2 * i + 1] = b.y;
      });
}
void RotateTable(hipStream_t s, float2* table, unsigned rows, float theta) {
  constexpr unsigned pairs = kHeadDim / 4;
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * pairs, s, [=] __device__(size_t i) {
        auto phase = ::gufo::hip::attention::HeadPhase(
            theta, pairs * 2, i % pairs, i / pairs, nullptr);
        table[i] = {phase.cosine, phase.sine};
      });
}
// ---- host
// ---------------------------------------------------------------------------------------

#define HIPOK(call)                                               \
  do {                                                            \
    hipError_t e_ = (call);                                       \
    if (e_ != hipSuccess) {                                       \
      if (err)                                                    \
        *err = std::string(#call) + ": " + hipGetErrorString(e_); \
      return false;                                               \
    }                                                             \
  } while (0)

using VisionGraph =
    families::decoder::Definition<families::decoder::Residual::Add,
                                  families::decoder::Block::Dense>;

struct DevLinear {
  const uint8_t* w = nullptr;
  GgmlType type{GgmlType::kF32};
  int n = 0, k = 0;
  size_t rowbytes = 0;
  bool emulate_packed_activation{};
};

struct DevLayer {
  const float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *ls1, *ls2;
  const float *bq, *bk, *bv, *bo, *b_up, *b_down;
  const float* bqkv = nullptr;  // fast mode: bq | bk | bv
  DevLinear q, k, v, o, up, down;
  DevLinear qkv;  // fast mode: Wq | Wk | Wv (q, k, v stay empty)
};

using core::weights::KernelsRead;
using core::weights::UploadedRowBytes;
using core::weights::UploadRole;

}  // namespace

struct VisionEncoder::Impl {
  Options opt;
  bool loaded = false;
  float eps = 1e-5f;
  float theta = 10000.f;
  int proj_dim = 0;
  using Buffer = core::hip::DeviceBuffer<>;
  std::vector<Buffer> weights;
  const float *d_cls = nullptr, *d_cls_pos = nullptr, *d_pos = nullptr,
              *d_pre_w = nullptr, *d_pre_b = nullptr;
  const float *d_mean255 = nullptr, *d_std255 = nullptr;
  DevLinear patch, proj1, proj2;
  const float *b_proj1 = nullptr, *b_proj2 = nullptr;
  VisionGraph trunk{{kLayers, 1}};
  std::vector<DevLayer> layers = std::vector<DevLayer>(trunk.layers);

  enum Slot {
    X,
    XN,
    Q,
    K,
    V,
    O,
    H,
    OUT,
    QA,
    XH,
    Q16,
    K16,
    VT,
    HH,
    PF,
    EF,
    RP,
    SlotCount
  };
  std::array<Buffer, SlotCount> scratch;
  Buffer image;

  template<class T = float>
  T* At(Slot slot) const {
    return scratch[slot].As<T>();
  }

  bool Ensure(std::initializer_list<std::pair<Slot, std::size_t>> slots,
              std::string* error) {
    for (auto [slot, bytes] : slots)
      if (scratch[slot].bytes() < bytes &&
          !scratch[slot].Allocate(bytes, error, "vision workspace"))
        return false;
    return true;
  }
  std::size_t ScratchBytes() const {
    std::size_t used = 0;
    for (const auto& slot : scratch)
      used += slot.bytes();
    return used;
  }
  bool exact = false;  // exact reference mode: original weight types, FP32 FMA
                       // GEMMs, FP32 attention
  const char* tap_dir =
      nullptr;  // set by tests: dump X after each stage to this directory
  void Tap(hipStream_t s, const char* name, const float* dev, int rows,
           int cols) {
    if (!tap_dir)
      return;
    hipStreamSynchronize(s);
    std::vector<float> h(size_t(rows) * cols);
    hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost);
    std::string path = std::string(tap_dir) + "/" + name + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
      return;
    int hdr[4] = {rows, cols, 0, 0};
    std::fwrite(hdr, 4, 4, f);
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
  }
  bool Allocate(size_t bytes, void** dev, std::string* err) {
    Buffer storage;
    if (!storage.Allocate(std::max<std::size_t>(bytes, 16), err,
                          "vision weight"))
      return false;
    *dev = storage.data();
    weights.push_back(std::move(storage));
    return true;
  }
  bool Upload(const void* host, size_t bytes, const void** dev,
              std::string* err) {
    void* target = nullptr;
    if (!Allocate(bytes, &target, err) ||
        !gufo::hip::WeightUpload::Put({host}, bytes, target, err))
      return false;
    *dev = target;
    return true;
  }
  bool UploadF32(const core::GgufTensorInfo& tensor, const float** dev,
                 std::string* err) {
    const auto count = tensor.ElementCount();
    void* target = nullptr;
    if (!Allocate(count * sizeof(float), &target, err) ||
        !gufo::hip::WeightUpload::PutRows(
            {tensor.data}, tensor.type, GgmlType::kF32, 1, count, target, err))
      return false;
    *dev = static_cast<const float*>(target);
    return true;
  }
  bool UploadLinear(const core::GgufTensorInfo& tensor, DevLinear* out,
                    std::string* err) {
    const auto [k, n] = std::pair{static_cast<int>(tensor.dimensions[0]),
                                  static_cast<int>(tensor.dimensions[1])};
    const auto type = exact ? tensor.type : GgmlType::kF16;
    const auto stride =
        exact ? UploadedRowBytes(type, k)
              : (static_cast<std::size_t>(k) + 16) * sizeof(_Float16);
    void* target = nullptr;
    if (!Allocate(static_cast<std::size_t>(n) * stride, &target, err) ||
        !gufo::hip::WeightUpload::PutRows({tensor.data}, tensor.type, type, n,
                                          k, target, err, stride))
      return false;
    *out = {static_cast<const uint8_t*>(target),
            type,
            n,
            k,
            stride,
            opt.emulate_q8_acts &&
                families::decoder::BindResidentProjection(type, n, k).packed};
    return true;
  }
  bool UploadQkv(const std::array<const core::GgufTensorInfo*, 3>& weights,
                 DevLinear* out, std::string* err) {
    constexpr auto stride = (kEmbd + 16) * sizeof(_Float16);
    const auto rows = static_cast<int>(weights.size()) * kEmbd;
    void* target = nullptr;
    if (!Allocate(rows * stride, &target, err))
      return false;
    auto* destination = static_cast<std::byte*>(target);
    for (const auto* tensor : weights) {
      if (!gufo::hip::WeightUpload::PutRows({tensor->data}, tensor->type,
                                            GgmlType::kF16, kEmbd, kEmbd,
                                            destination, err, stride))
        return false;
      destination += kEmbd * stride;
    }
    *out = {static_cast<const uint8_t*>(target), GgmlType::kF16, rows, kEmbd,
            stride};
    return true;
  }
  // Exact mode: C = epi(A W^T + bias) with the file's weight types, FP32.
  void Gemm(hipStream_t s, const DevLinear& L, const float* A, int lda, int M,
            float* C, int ldc, const float* bias, const float* ls, int epi) {
    if (L.emulate_packed_activation && lda == L.k) {
      const size_t nb = size_t(M) * L.k / 32;
      auto* out = At(QA);
      ::gufo::hip::elementwise::Transform(nb, s, [=] __device__(size_t b) {
        const auto* x = A + 32 * b;
        float maximum = 0;
        for (int i = 0; i < 32; ++i)
          maximum = fmaxf(maximum, fabsf(x[i]));
        for (int i = 0; i < 32; ++i) {
          auto q = ::gufo::hip::QuantizeQ8Value(x[i], maximum);
          out[32 * b + i] = float(q.code) * float(__float2half(q.scale));
        }
      });
      A = At(QA);
    }
    const auto dense = [&](const auto* weights) {
      using W = std::remove_cv_t<std::remove_pointer_t<decltype(weights)>>;
      ::gufo::hip::gemm::LaunchRowMap(
          VisionRefRows<W>{weights, A, bias, ls, C, int(L.rowbytes / sizeof(W)),
                           lda, ldc, epi},
          M, L.n, L.k, s);
    };
    if (!::gufo::hip::gemm::VisitPlainWeightRows(
            L.type, [&]<class W> { dense(reinterpret_cast<const W*>(L.w)); }))
      dense(reinterpret_cast<const ::gufo::hip::Q8_0Block*>(L.w));
  }

  // Fast mode: f16 A rows (stride lda) times the f16 linear L.
  template<int EPI>
  void FastGemm(hipStream_t s, const DevLinear& L, const _Float16* A, int lda,
                int M, const FastEpiArgs& ep) {
    const _Float16* W = reinterpret_cast<const _Float16*>(L.w);
    const int ldw = int(L.rowbytes / 2);
    const ::gufo::hip::gemm::LinearTile<false, _Float16, _Float16,
                                        VisionOutput<EPI>>
        tile{W, A,   size_t(ldw), size_t(lda), 0, unsigned(M), unsigned(L.n),
             0, {ep}};
    ::gufo::hip::gemm::TiledGemm<false, 128, 128, 4, 2>
        <<<dim3((L.n + 127) / 128, (M + 127) / 128), 256, 0, s>>>(tile, L.k);
  }
  void Embed(hipStream_t stream, const ImagePlan& plan, Slot patches,
             Slot projected, bool observe);
  bool EncodeExact(hipStream_t stream, const ImagePlan& plan, std::string* err);
  bool EncodeFast(hipStream_t stream, const ImagePlan& plan, std::string* err);
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::embedding_dim() const {
  return impl_->proj_dim;
}
std::size_t VisionEncoder::device_bytes() const {
  return impl_->ScratchBytes();
}

bool VisionEncoder::Load(const std::string& path, std::string* err,
                         bool exact_reference, unsigned target_width) {
  auto candidate = std::make_unique<Impl>();
  Impl& m = *candidate;
  m.opt = impl_->opt;
  m.tap_dir = impl_->tap_dir;
  m.exact = exact_reference;
  auto g = core::GgufReader::OpenFile(path, err);
  if (!g)
    return false;
  auto fail = [&](const std::string& s) {
    if (err)
      *err = s;
    return false;
  };
  namespace gg = gufo::config::gguf;
  std::array<float, 3> mean, stdv;
  try {
    gg::Reader clip(*g, "clip");
    if (clip.Has("has_vision_encoder") && !clip.Boolean("has_vision_encoder"))
      return fail("sidecar has no vision encoder");
    clip.CheckKeys({}, {"vision"});
    gg::Reader vision(*g, "clip.vision");
    if (vision.String("projector_type") != "inkling2v")
      return fail("projector_type is not inkling2v");
    vision.Expect<unsigned>({{gufo::config::num_hidden_layers, kLayers},
                             {gufo::config::hidden_size, kEmbd},
                             {gufo::config::num_attention_heads, kHeads},
                             {gufo::config::intermediate_size, kFfn},
                             {gg::patch_size, kPatch},
                             {gg::spatial_merge_size, kMerge}});
    if (vision.Optional(gg::image_size, unsigned{kPosGrid * kPatch}) !=
        kPosGrid * kPatch)
      return fail("image_size does not match position embeddings");
    const auto width = vision.UInt(gg::projection_dim);
    if (!width || width > std::numeric_limits<int>::max() ||
        (target_width && width != target_width) ||
        (!exact_reference && width % 128))
      return fail("unsupported projection width");
    m.proj_dim = static_cast<int>(width);
    m.eps = vision.Optional(gg::norm_eps, 1e-5F);
    for (const auto& [field, destination] :
         {std::pair{gg::mean, &mean}, {gg::stddev, &stdv}}) {
      const auto values = vision.Reals(field);
      if (values.size() != destination->size())
        return fail("invalid image normalization length");
      for (std::size_t i = 0; i < values.size(); ++i) {
        const auto scaled = static_cast<float>(values[i]) * 255.0F;
        if (!std::isfinite(scaled) || (destination == &stdv && scaled <= 0))
          return fail("invalid image normalization value");
        (*destination)[i] = scaled;
      }
    }
    vision.CheckKeys();
  } catch (const std::runtime_error& e) {
    return fail(e.what());
  }
  if (!m.Upload(mean.data(), 12, reinterpret_cast<const void**>(&m.d_mean255),
                err))
    return false;
  if (!m.Upload(stdv.data(), 12, reinterpret_cast<const void**>(&m.d_std255),
                err))
    return false;

  core::weights::GgufBinder binder(*g, err);
  const auto vector = [&](std::string_view name, std::uint64_t size,
                          const float** out, bool required = true) {
    const auto* tensor =
        binder.FindElements(name, size, core::weights::IsFloatWeight, required);
    return tensor ? m.UploadF32(*tensor, out, err) : !required && binder.ok();
  };
  const auto matrix = [&](std::string_view name, std::uint64_t input,
                          std::uint64_t output) {
    return binder.Find(name, std::array{input, output}, [=](GgmlType type) {
      return input % 16 == 0 && KernelsRead(UploadRole::kDenseMatrix, type) &&
             UploadedRowBytes(type, input) != 0;
    });
  };
  const auto linear = [&](std::string_view name, std::uint64_t input,
                          std::uint64_t output, DevLinear& destination) {
    const auto* tensor = matrix(name, input, output);
    return tensor && m.UploadLinear(*tensor, &destination, err);
  };
  const float* patch = nullptr;
  for (const auto& [name, count, destination] :
       std::array<std::tuple<std::string_view, std::uint64_t, const float**>,
                  6>{{
           {"v.class_embd", kEmbd, &m.d_cls},
           {"v.class_position_embd.weight", kEmbd, &m.d_cls_pos},
           {"v.position_embd.weight",
            std::uint64_t{kPosGrid} * kPosGrid * kEmbd, &m.d_pos},
           {"v.pre_ln.weight", kEmbd, &m.d_pre_w},
           {"v.pre_ln.bias", kEmbd, &m.d_pre_b},
           {"v.patch_embd.weight", std::uint64_t{kEmbd} * kPatchElems, &patch},
       }})
    if (!vector(name, count, destination))
      return false;
  m.patch = {reinterpret_cast<const uint8_t*>(patch), GgmlType::kF32, kEmbd,
             kPatchElems, std::size_t{kPatchElems} * sizeof(float)};
  for (const auto [layer, slot] : m.trunk.Slots()) {
    auto& destination = m.layers[slot];
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    for (const auto& [name, size, member] :
         std::array<std::tuple<std::string_view, std::uint64_t,
                               const float* DevLayer::*>,
                    12>{{
             {"ln1.weight", kEmbd, &DevLayer::ln1_w},
             {"ln1.bias", kEmbd, &DevLayer::ln1_b},
             {"ln2.weight", kEmbd, &DevLayer::ln2_w},
             {"ln2.bias", kEmbd, &DevLayer::ln2_b},
             {"ls1.weight", kEmbd, &DevLayer::ls1},
             {"ls2.weight", kEmbd, &DevLayer::ls2},
             {"attn_q.bias", kEmbd, &DevLayer::bq},
             {"attn_k.bias", kEmbd, &DevLayer::bk},
             {"attn_v.bias", kEmbd, &DevLayer::bv},
             {"attn_out.bias", kEmbd, &DevLayer::bo},
             {"ffn_up.bias", kFfn, &DevLayer::b_up},
             {"ffn_down.bias", kEmbd, &DevLayer::b_down},
         }})
      if (!vector(prefix + std::string(name), size, &(destination.*member)))
        return false;
    const std::array qkv{matrix(prefix + "attn_q.weight", kEmbd, kEmbd),
                         matrix(prefix + "attn_k.weight", kEmbd, kEmbd),
                         matrix(prefix + "attn_v.weight", kEmbd, kEmbd)};
    if (!binder.ok())
      return false;
    if (m.exact) {
      if (!m.UploadLinear(*qkv[0], &destination.q, err) ||
          !m.UploadLinear(*qkv[1], &destination.k, err) ||
          !m.UploadLinear(*qkv[2], &destination.v, err))
        return false;
    } else {
      if (!m.UploadQkv(qkv, &destination.qkv, err))
        return false;
      const std::array biases{destination.bq, destination.bk, destination.bv};
      const auto bytes = std::size_t{kEmbd} * sizeof(float);
      void* packed = nullptr;
      if (!m.Allocate(biases.size() * bytes, &packed, err))
        return false;
      auto* output = static_cast<std::byte*>(packed);
      for (const auto* bias : biases) {
        HIPOK(hipMemcpy(output, bias, bytes, hipMemcpyDeviceToDevice));
        output += bytes;
      }
      destination.bqkv = static_cast<const float*>(packed);
    }
    if (!linear(prefix + "attn_out.weight", kEmbd, kEmbd, destination.o) ||
        !linear(prefix + "ffn_up.weight", kEmbd, kFfn, destination.up) ||
        !linear(prefix + "ffn_down.weight", kFfn, kEmbd, destination.down))
      return false;
  }
  const int merged = 4 * kEmbd;
  if (!linear("mm.1.weight", merged, merged, m.proj1) ||
      !linear("mm.2.weight", merged, m.proj_dim, m.proj2) ||
      !vector("mm.1.bias", merged, &m.b_proj1, false) ||
      !vector("mm.2.bias", m.proj_dim, &m.b_proj2, false))
    return false;
  m.loaded = true;
  impl_ = std::move(candidate);
  return true;
}

void VisionEncoder::ReleaseWorkspace() {
  for (auto& slot : impl_->scratch)
    slot.Reset();
  impl_->image.Reset();
}

bool VisionEncoder::Encode(const uint8_t* rgb, int w, int h, hipStream_t s,
                           Result* out, std::string* err) {
  auto& m = *impl_;
  if (!m.loaded || !rgb || w <= 0 || h <= 0) {
    if (err)
      *err = m.loaded ? "empty image" : "encoder not loaded";
    return false;
  }

  const auto plan = PlanImage(w, h);
  auto pixels = std::span(rgb, static_cast<std::size_t>(w) * h * 3);
  std::vector<uint8_t> resized;
  if (plan.downscaled) {
    resized = core::ResizeRgb(pixels, w, h, plan.src_w, plan.src_h,
                              core::ImageFilter::Triangle);
    pixels = resized;
  }
  if (m.image.bytes() < pixels.size() &&
      !m.image.Allocate(pixels.size(), err, "vision input"))
    return false;
  HIPOK(hipMemcpyAsync(m.image.data(), pixels.data(), pixels.size(),
                       hipMemcpyHostToDevice, s));
  // Pixel ownership can end once the upload is complete.
  HIPOK(hipStreamSynchronize(s));

  const bool encoded =
      m.exact ? m.EncodeExact(s, plan, err) : m.EncodeFast(s, plan, err);
  if (encoded)
    *out = {m.At(Impl::OUT), plan.n_tokens, plan.tok_w,
            plan.tok_h,      m.proj_dim,    plan};
  return encoded;
}

void VisionEncoder::Impl::Embed(hipStream_t s, const ImagePlan& plan,
                                Slot patches, Slot projected, bool observe) {
  const int gw = plan.grid_w, gh = plan.grid_h, count = gw * gh;
  PatchInput(s, image.As<uint8_t>(), plan.src_w, plan.src_h, gw, gh, d_mean255,
             d_std255, At(patches));
  Gemm(s, patch, At(patches), kPatchElems, count, At(projected), kEmbd, nullptr,
       nullptr, kEpiStore);
  auto* residual = At(X);
  AddPosition(s, At(projected), d_cls, d_cls_pos, d_pos, gw, gh, residual);
  if (observe)
    Tap(s, "embeddings", residual, count + 1, kEmbd);
  gufo::hip::norm::AffineLayerNorm(residual, d_pre_w, d_pre_b, residual,
                                   count + 1, kEmbd, kEmbd, eps, s);
  if (observe)
    Tap(s, "pre_ln", residual, count + 1, kEmbd);
}

bool VisionEncoder::Impl::EncodeExact(hipStream_t s, const ImagePlan& plan,
                                      std::string* err) {
  const unsigned gw = plan.grid_w, patches = gw * plan.grid_h;
  const unsigned rows = patches + 1, tokens = plan.n_tokens;
  const auto hidden_bytes = std::size_t(rows) * kEmbd * sizeof(float);
  const auto ffn_bytes = std::size_t(rows) * kFfn * sizeof(float);
  const auto patch_bytes = std::size_t(patches) * kPatchElems * sizeof(float);
  const auto output_bytes = std::size_t(tokens) * proj_dim * sizeof(float);
  if (!Ensure({{X, hidden_bytes},
               {XN, hidden_bytes},
               {Q, hidden_bytes},
               {K, hidden_bytes},
               {V, hidden_bytes},
               {O, hidden_bytes},
               {H, std::max(ffn_bytes, patch_bytes)},
               {OUT, output_bytes}},
              err) ||
      (opt.emulate_q8_acts && !Ensure({{QA, ffn_bytes}}, err)))
    return false;
  Embed(s, plan, H, Q, true);

  auto* hidden = At(X);
  const auto one_chunk = [&](auto run) { run(0U, rows); };
  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  for (const auto visit : trunk.Layers()) {
    const auto& layer = layers[visit.position.slot];
    const auto norm = [&](families::vision::Sublayer stage, unsigned,
                          unsigned n) {
      const bool attn = stage == families::vision::Sublayer::Attention;
      gufo::hip::norm::AffineLayerNorm(hidden, attn ? layer.ln1_w : layer.ln2_w,
                                       attn ? layer.ln1_b : layer.ln2_b, At(XN),
                                       n, kEmbd, kEmbd, eps, s);
    };
    families::vision::RunPreNormBlock(
        one_chunk, norm,
        [&](unsigned, unsigned n) {
          const DevLinear* matrices[]{&layer.q, &layer.k, &layer.v};
          const float* bias[]{layer.bq, layer.bk, layer.bv};
          const Slot slots[]{Q, K, V};
          for (unsigned i = 0; i < std::size(slots); ++i)
            Gemm(s, *matrices[i], At(XN), kEmbd, n, At(slots[i]), kEmbd,
                 bias[i], nullptr, kEpiStore);
          Rotate(s, At(Q), At(K), gw, n, theta);
        },
        [&] {
          gufo::hip::attention::LaunchPerQuery<kHeadDim>(
              gufo::hip::attention::DenseRows<float>{
                  At(Q), At(K), At(V), At(O), rows, kHeadDim, 1, kEmbd, kEmbd,
                  kEmbd, 1, kHeadDim, kEmbd, scale},
              rows, kHeads, 1, s);
          if (tap_dir && visit.ordinal == 0)
            Tap(s, "attnO-0", At(O), rows, kEmbd);
        },
        [&](unsigned, unsigned n) {
          Gemm(s, layer.o, At(O), kEmbd, n, hidden, kEmbd, layer.bo, layer.ls1,
               kEpiResScale);
        },
        [&](unsigned, unsigned n) {
          Gemm(s, layer.up, At(XN), kEmbd, n, At(H), kFfn, layer.b_up, nullptr,
               kEpiGelu);
          Gemm(s, layer.down, At(H), kFfn, n, hidden, kEmbd, layer.b_down,
               layer.ls2, kEpiResScale);
        });
    if (tap_dir)
      Tap(s, ("layer_out-" + std::to_string(visit.ordinal)).c_str(), hidden,
          rows, kEmbd);
  }

  constexpr int merged_width = kMerge * kMerge * kEmbd;
  patch::MergePatches(hidden, At(Q), gw, kEmbd, kMerge, 1, merged_width,
                      std::size_t(tokens) * merged_width, s);
  Gemm(s, proj1, At(Q), merged_width, tokens, At(K), merged_width, b_proj1,
       nullptr, kEpiGelu);
  Gemm(s, proj2, At(K), merged_width, tokens, At(OUT), proj_dim, b_proj2,
       nullptr, kEpiStore);
  HIPOK(hipGetLastError());
  Tap(s, "projected", At(OUT), tokens, proj_dim);
  return true;
}

// Fast path. Per layer: LN1 -> f16, one Q|K|V GEMM (RoPE, Q scale, f16 and
// V^T in the epilogue), attention (f16 out), O GEMM (+= ls1 * ...), LN2 ->
// f16, up GEMM (GELU -> f16), down GEMM (+= ls2 * ...). Every output is the
// same WMMA sequence on the same f16 operands as the unfused kernels.
bool VisionEncoder::Impl::EncodeFast(hipStream_t s, const ImagePlan& plan,
                                     std::string* err) {
  const unsigned gw = plan.grid_w, gh = plan.grid_h, patches = gw * gh;
  const unsigned rows = patches + 1, tokens = plan.n_tokens;
  constexpr int merged_width = kMerge * kMerge * kEmbd;
  constexpr int ldx = kEmbd + 16, ldf = kFfn + 16, ldm = merged_width + 16;
  const unsigned ldvt = (rows + 127) / 128 * 128;
  const unsigned positions = std::max(gw, gh) + 1;
  // Preserve the lane padding on half operands.
  const auto half = [](std::size_t cells) {
    return ((cells + 1) / 2 + 8) * sizeof(float);
  };
  const auto fp32 = [](std::size_t cells) { return cells * sizeof(float); };
  if (!Ensure(
          {{X, fp32(std::size_t(rows) * kEmbd)},
           {XH,
            half(std::max(std::size_t(rows) * ldx, std::size_t(tokens) * ldm))},
           {Q16, half(std::size_t(rows) * kEmbd)},
           {K16, half(std::size_t(rows) * kEmbd)},
           {VT, half(std::size_t(kEmbd) * ldvt)},
           {HH,
            half(std::max(std::size_t(rows) * ldf, std::size_t(tokens) * ldm))},
           {PF, fp32(std::size_t(patches) * kPatchElems)},
           {EF, fp32(std::size_t(patches) * kEmbd)},
           {RP, fp32(std::size_t(positions) * (kHeadDim / 2))},
           {OUT, fp32(std::size_t(tokens) * proj_dim)}},
          err))
    return false;

  auto* hidden = At(X);
  auto* norm_rows = At<_Float16>(XH);
  auto* ff = At<_Float16>(HH);
  auto* rope = At<float2>(RP);
  Embed(s, plan, PF, EF, false);
  RotateTable(s, rope, positions, theta);

  const FastEpiArgs qkv{
      .H = At<_Float16>(Q16),
      .K16 = At<_Float16>(K16),
      .VT = At<_Float16>(VT),
      .ldvt = int(ldvt),
      .gw = int(gw),
      .qscale = (1.0f / std::sqrt(float(kHeadDim))) * 1.4426950408889634f,
      .rope = rope};
  const auto one_chunk = [&](auto run) { run(0U, rows); };
  for (const auto visit : trunk.Layers()) {
    const auto& layer = layers[visit.position.slot];
    families::vision::RunPreNormBlock(
        one_chunk,
        [&](families::vision::Sublayer stage, unsigned, unsigned n) {
          const bool attn = stage == families::vision::Sublayer::Attention;
          gufo::hip::norm::AffineLayerNorm(hidden,
                                           attn ? layer.ln1_w : layer.ln2_w,
                                           attn ? layer.ln1_b : layer.ln2_b,
                                           norm_rows, n, kEmbd, ldx, eps, s);
        },
        [&](unsigned, unsigned n) {
          auto output = qkv;
          output.bias = layer.bqkv;
          FastGemm<kFQkv>(s, layer.qkv, norm_rows, ldx, n, output);
        },
        [&] {
          gufo::hip::attention::LaunchWmmaRows<kHeadDim>(
              gufo::hip::attention::DenseRows<_Float16>{
                  qkv.H, qkv.K16, qkv.VT, norm_rows, rows, kHeadDim, 1, kEmbd,
                  kEmbd, 1, ldvt, kHeadDim * ldvt, ldx, 0.6931471805599453F},
              rows, kHeads, s);
        },
        [&](unsigned, unsigned n) {
          FastGemm<kFResScale>(
              s, layer.o, norm_rows, ldx, n,
              {.bias = layer.bo, .ls = layer.ls1, .C = hidden, .ldc = kEmbd});
        },
        [&](unsigned, unsigned n) {
          FastGemm<kFGeluH>(s, layer.up, norm_rows, ldx, n,
                            {.bias = layer.b_up, .ldc = ldf, .H = ff});
          FastGemm<kFResScale>(s, layer.down, ff, ldf, n,
                               {.bias = layer.b_down,
                                .ls = layer.ls2,
                                .C = hidden,
                                .ldc = kEmbd});
        });
  }

  patch::MergePatches(hidden, norm_rows, gw, kEmbd, kMerge, 1, ldm,
                      std::size_t(tokens) * merged_width, s);
  FastGemm<kFGeluH>(s, proj1, norm_rows, ldm, tokens,
                    {.bias = b_proj1, .ldc = ldm, .H = ff});
  FastGemm<kFStore>(s, proj2, ff, ldm, tokens,
                    {.bias = b_proj2, .C = At(OUT), .ldc = proj_dim});
  HIPOK(hipGetLastError());
  return true;
}

}  // namespace gufo::models::inkling2::vision
