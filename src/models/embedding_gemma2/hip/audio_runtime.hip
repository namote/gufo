#include <hipblas/hipblas.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/convolution/spatial.hpp"
#include "src/kernels/rocm/convolution/time.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/models/embedding_gemma2/hip/audio_runtime.hpp"
#include "src/models/embedding_gemma2/loader.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
constexpr std::size_t kMaxFrames = 2999;
constexpr std::size_t kMaxTokens = (kMaxFrames + 3) / 4;
using Buffer = core::hip::DeviceBuffer<float, core::hip::FreeError::kIgnore,
                                       gufo::hip::LogCleanupError>;
namespace device = ::gufo::hip;
void NormalizeAudio(const float* x, const float* w, float* y, int rows,
                    int width, bool centered, bool clipped,
                    hipStream_t stream) {
  device::norm::AffineRows(
      rows, width, 1e-6F, centered, stream,
      [=] __device__(size_t r, size_t c) {
        float v = x[r * width + c];
        return clipped ? fminf(fmaxf(v, -1e10F), 1e10F) : v;
      },
      [=] __device__(size_t r, size_t c, float unit) {
        const float v = w ? unit * w[c] : unit;
        y[r * width + c] = centered ? fmaxf(v, 0.F) : v;
      });
}
void Clip(const float* x, float* y, int count, float low, float high,
          hipStream_t stream) {
  device::elementwise::Transform(count, stream, [=] __device__(size_t i) {
    y[i] = fminf(fmaxf(x[i], low), high);
  });
}
void Activate(float* x, int count, hipStream_t stream) {
  device::elementwise::Transform(count, stream, [=] __device__(size_t i) {
    x[i] = device::activation::GatedValue(x[i], x[i]);
  });
}
struct RelativeAttention {
  const float *q, *k, *v, *relative, *scale;
  float* out;
  int rows, valid;
  struct Row {
    const RelativeAttention& m;
    int t, head;
    __device__ int Begin() const { return 0; }
    __device__ int End() const { return 24; }
    __device__ int KeyTime(int p) const { return t / 12 * 12 - 12 + p; }
    __device__ float Query(unsigned d) const {
      return m.q[t * 1024 + head * 128 + d] * (rsqrtf(128.F) / logf(2.F)) *
             log1pf(expf(m.scale[d]));
    }
    __device__ float Key(int p, unsigned d) const {
      const int k = KeyTime(p), rel = p - t % 12, channel = head * 128 + d;
      float content = k >= 0 && k < m.rows ? m.k[k * 1024 + channel] *
                                                 (log1pf(expf(1.F)) / logf(2.F))
                                           : 0.F;
      return content +
             (rel >= 0 && rel <= 12 ? m.relative[rel * 1024 + channel] : 0.F);
    }
    __device__ float Score(float dot, int p) const {
      const int k = KeyTime(p);
      return k >= 0 && k < m.valid && k <= t && k > t - 12
                 ? 50.F * tanhf(dot / 50.F)
                 : -1e9F;
    }
    __device__ float Value(int p, unsigned d) const {
      const int k = KeyTime(p);
      return k >= 0 && k < m.rows ? m.v[k * 1024 + head * 128 + d] : 0.F;
    }
    __device__ void Store(unsigned d, float numerator, float,
                          float denominator) const {
      m.out[t * 1024 + head * 128 + d] = numerator / denominator;
    }
  };
  __device__ Row operator()(unsigned t, unsigned h, unsigned) const {
    return {*this, int(t), int(h)};
  }
};
void Subsample(const float* x, const float* w, float* y, int frames, int bins,
               int channels, int outputs, int valid, hipStream_t stream) {
  const auto [shape, out_height] =
      device::convolution::Subsample3x3(frames, bins, channels);
  device::convolution::ConvRows(x, w, nullptr, y, shape, out_height, outputs,
                                valid, stream);
}
void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("embedding_gemma2: audio hipBLAS failed: " +
                             std::to_string(status));
}
}  // namespace

struct AudioRuntime::Impl {
  hipStream_t stream;
  hipblasHandle_t blas{nullptr};
  std::map<std::string, Buffer> weights;
  std::map<std::string, float> scalars;
  Buffer input{kMaxFrames * 128}, conv0{1500 * 64 * 128},
      conv1{kMaxTokens * 32 * 32};
  Buffer state{kMaxTokens * 1024}, normed{kMaxTokens * 4096},
      temp{kMaxTokens * 4096};
  Buffer update{kMaxTokens * 2048}, q{kMaxTokens * 1024}, k{kMaxTokens * 1024},
      v{kMaxTokens * 1024};
  Buffer context{kMaxTokens * 1024}, relative{13 * 1024}, positions{13 * 1024};
  Buffer projected{kMaxTokens * 1536}, features{kMaxTokens * 512};
  ~Impl() {
    if (blas)
      gufo::hip::LogCleanupError(hipblasDestroy(blas));
  }
  explicit Impl(hipStream_t supplied) : stream(supplied) {}
  const float* W(const std::string& name) const {
    return weights.at(name).get();
  }
  void Gemm(const std::string& name, const float* x, float* y, int n, int m,
            int width) {
    constexpr float alpha = 1, beta = 0;
    BlasCheck(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, width,
                           &alpha, W(name), width, x, width, &beta, y, m));
  }
  void Linear(const std::string& name, const float* x, float* y, int n, int m,
              int width) {
    Clip(x, normed.get(), n * width, scalars.at(name + ".input_min"),
         scalars.at(name + ".input_max"), stream);
    Gemm(name + ".linear.weight", normed.get(), y, n, m, width);
    Clip(y, y, n * m, scalars.at(name + ".output_min"),
         scalars.at(name + ".output_max"), stream);
  }
  void Normalize(const float* x, const std::string& weight, float* y, int n,
                 int width = 1024, bool clipped = false) {
    NormalizeAudio(x, weight.empty() ? nullptr : W(weight), y, n, width, false,
                   clipped, stream);
  }
  void Add(const float* x, int n, float scale = 1) {
    auto* y = state.get();
    device::elementwise::Transform(
        n * 1024, stream, [=] __device__(size_t i) { y[i] += x[i] * scale; });
  }
  void FeedForward(const std::string& p, int n) {
    Normalize(state.get(), p + "pre_layer_norm.weight", update.get(), n, 1024,
              true);
    Linear(p + "ffw_layer_1", update.get(), temp.get(), n, 4096, 1024);
    Activate(temp.get(), n * 4096, stream);
    Linear(p + "ffw_layer_2", temp.get(), update.get(), n, 1024, 4096);
    Normalize(update.get(), p + "post_layer_norm.weight", update.get(), n, 1024,
              true);
    Add(update.get(), n, 0.5F);
  }
};

AudioRuntime::AudioRuntime(const std::string& model_dir, hipStream_t stream)
    : impl_(std::make_unique<Impl>(stream)) {
  auto loaded = LoadModelDirectory(model_dir, false, true);
  if (!loaded.ok)
    throw std::runtime_error(loaded.error);
  auto& a = *impl_;
  BlasCheck(hipblasCreate(&a.blas));
  BlasCheck(hipblasSetStream(a.blas, stream));
  for (const auto& expected : ExpectedAudioTensors()) {
    const auto* tensor = loaded.store->Find(expected.name);
    const auto count = *tensor->NumElements();
    if (expected.shape.empty()) {
      float scalar;
      quant::Dequantize(core::GgmlType::kBF16, tensor->data, &scalar, 1);
      a.scalars.emplace(expected.name, scalar);
    } else {
      auto [it, inserted] = a.weights.try_emplace(
          expected.name, count, core::hip::EmptyAllocation::kAllocate);
      (void)inserted;
      std::string error;
      if (!gufo::hip::WeightUpload::PutRows(
              {tensor->data}, core::GgmlType::kBF16, core::GgmlType::kF32, 1,
              count, it->second.get(), &error))
        throw std::runtime_error(error);
    }
  }
  std::vector<float> positions(13 * 1024);
  for (int t = 0; t < 13; ++t) {
    for (int d = 0; d < 512; ++d) {
      // Official inv_timescales and multiplication are float32.
      const float inv = std::exp(-static_cast<float>(d) *
                                 static_cast<float>(std::log(10000.0) / 511));
      const float angle = (12 - t) * inv;
      positions[t * 1024 + d] = std::sin(angle);
      positions[t * 1024 + d + 512] = std::cos(angle);
    }
  }
  HIP_CHECK(gufo::hip::WeightUpload::CopyHost(
      a.positions.get(), positions.data(), positions.size() * sizeof(float)));
}
AudioRuntime::~AudioRuntime() = default;

const float* AudioRuntime::Run(const AudioFeatures& features,
                               const std::function<bool()>& is_cancelled) {
  auto& a = *impl_;
  const int frames = static_cast<int>(features.mask.size());
  const int valid_frames =
      static_cast<int>(std::ranges::count(features.mask, 1));
  const int n0 = (frames + 1) / 2, n = (n0 + 1) / 2;
  const int valid = static_cast<int>(features.soft_tokens());
  if (frames <= 0 || frames > static_cast<int>(kMaxFrames) || valid <= 0 ||
      features.values.size() != static_cast<std::size_t>(frames) * 128)
    throw std::invalid_argument(
        "embedding_gemma2: invalid audio feature shape");
  HIP_CHECK(hipMemcpyAsync(a.input.get(), features.values.data(),
                           features.values.size() * sizeof(float),
                           hipMemcpyHostToDevice, a.stream));
  const auto* s = "audio_tower.subsample_conv_projection.";
  Subsample(a.input.get(), a.W(std::string(s) + "layer0.conv.weight"),
            a.conv0.get(), frames, 128, 1, 128, valid_frames, a.stream);
  NormalizeAudio(a.conv0.get(), a.W(std::string(s) + "layer0.norm.weight"),
                 a.conv0.get(), n0 * 64, 128, true, false, a.stream);
  Subsample(a.conv0.get(), a.W(std::string(s) + "layer1.conv.weight"),
            a.conv1.get(), n0, 64, 128, 32, (valid_frames + 1) / 2, a.stream);
  NormalizeAudio(a.conv1.get(), a.W(std::string(s) + "layer1.norm.weight"),
                 a.conv1.get(), n * 32, 32, true, false, a.stream);
  a.Gemm(std::string(s) + "input_proj_linear.weight", a.conv1.get(),
         a.state.get(), n, 1024, 1024);
  for (int layer = 0; layer < 12; ++layer) {
    const std::string p = "audio_tower.layers." + std::to_string(layer) + ".";
    a.FeedForward(p + "feed_forward1.", n);
    a.Normalize(a.state.get(), p + "norm_pre_attn.weight", a.update.get(), n,
                1024, true);
    a.Linear(p + "self_attn.q_proj", a.update.get(), a.q.get(), n, 1024, 1024);
    a.Linear(p + "self_attn.k_proj", a.update.get(), a.k.get(), n, 1024, 1024);
    a.Linear(p + "self_attn.v_proj", a.update.get(), a.v.get(), n, 1024, 1024);
    a.Gemm(p + "self_attn.relative_k_proj.weight", a.positions.get(),
           a.relative.get(), 13, 1024, 1024);
    device::attention::LaunchPerQuery<128>(
        RelativeAttention{a.q.get(), a.k.get(), a.v.get(), a.relative.get(),
                          a.W(p + "self_attn.per_dim_scale"), a.context.get(),
                          n, valid},
        n, 8, 1, a.stream);
    a.Linear(p + "self_attn.post", a.context.get(), a.update.get(), n, 1024,
             1024);
    a.Normalize(a.update.get(), p + "norm_post_attn.weight", a.update.get(), n,
                1024, true);
    a.Add(a.update.get(), n);
    a.Normalize(a.state.get(), p + "lconv1d.pre_layer_norm.weight",
                a.update.get(), n);
    a.Linear(p + "lconv1d.linear_start", a.update.get(), a.temp.get(), n, 2048,
             1024);
    const auto* gate = a.temp.get();
    auto* gated = a.context.get();
    device::elementwise::Transform(
        n * 1024, a.stream, [=] __device__(size_t i) {
          const auto j = (i / 1024) * 2048 + i % 1024;
          gated[i] = device::activation::GatedValue(gate[j], gate[j + 1024]);
        });
    device::conv::Convolve(
        a.context.get(), a.W(p + "lconv1d.depthwise_conv1d.weight"), nullptr,
        a.update.get(), {1, size_t(n), 1024, size_t(n), 1024, 5, 1, 1, 4},
        a.stream, false, true);
    a.Normalize(a.update.get(), p + "lconv1d.conv_norm.weight", a.update.get(),
                n, 1024, true);
    Activate(a.update.get(), n * 1024, a.stream);
    a.Linear(p + "lconv1d.linear_end", a.update.get(), a.temp.get(), n, 1024,
             1024);
    a.Add(a.temp.get(), n);
    a.FeedForward(p + "feed_forward2.", n);
    a.Normalize(a.state.get(), p + "norm_out.weight", a.state.get(), n, 1024,
                true);
    if (is_cancelled) {
      HIP_CHECK(hipStreamSynchronize(a.stream));
      if (is_cancelled())
        throw std::runtime_error("audio encoding cancelled");
    }
  }
  a.Gemm("audio_tower.output_proj.weight", a.state.get(), a.projected.get(), n,
         1536, 1024);
  auto* y = a.projected.get();
  const auto* bias = a.W("audio_tower.output_proj.bias");
  device::elementwise::Transform(
      n * 1536, a.stream, [=] __device__(size_t i) { y[i] += bias[i % 1536]; });
  a.Normalize(a.projected.get(), "", a.normed.get(), valid, 1536);
  a.Gemm("embed_audio.embedding_projection.weight", a.normed.get(),
         a.features.get(), valid, 512, 1536);
  HIP_CHECK(hipGetLastError());
  return a.features.get();
}
const float* AudioRuntime::encoded_states() const {
  return impl_->projected.get();
}
}  // namespace gufo::models::embedding_gemma2::hip
