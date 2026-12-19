#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "src/core/hip/hip_utils.hpp"
#include "src/families/vision/block.hpp"
#include "src/kernels/rocm/activation/functions.hpp"
#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/gemm/blas.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/kernels/rocm/vision/patch.hpp"
#include "src/models/mistral5/checkpoint_weights.hpp"
#include "src/models/mistral5/runtime/vision.hpp"

namespace gufo::models::mistral5::runtime {
namespace {

using B = hip_bfloat16;
using core::hip::DeviceBuffer;
void CheckCancellation(const std::function<bool()>& cancelled) {
  if (cancelled && cancelled())
    throw VisionCancelled();
}

struct Projection {
  const B* weights;
  std::size_t rows, cols;
};
struct Block {
  const float *attention_norm, *ffn_norm;
  Projection q, k, v, out, gate, up, down;
};

// Full image Q/K/V, context and residual. The two row-local MLP matrices
// reuse the Q/K/V projection scratch after the attention barrier.
struct Workspace {
  unsigned patches, chunk;
  std::size_t plane, narrow, wide;

  Workspace(const Vision& v, unsigned hidden, unsigned capacity, unsigned cols,
            unsigned rows) {
    const unsigned side = v.max_image_size / (v.patch * v.merge);
    if (!cols || !rows || cols > side || rows > side)
      throw std::invalid_argument("Mistral 5: invalid image grid");
    const auto cells = std::size_t{cols} * rows;
    patches = static_cast<unsigned>(cells * v.merge * v.merge);
    chunk = std::min(patches, capacity);
    plane = std::size_t{patches} * v.hidden;
    const auto pixels = std::size_t{patches} * 3 * v.patch * v.patch;
    const auto channels = std::size_t{chunk} * v.hidden;
    const auto intermediate = std::size_t{chunk} * v.intermediate;
    narrow = std::max({pixels, plane, intermediate, cells * hidden});
    wide = std::max({pixels, 3 * channels, 2 * intermediate, cells * v.hidden,
                     cells * hidden});
  }
  std::size_t Bytes() const {
    return (plane + wide) * sizeof(float) + (4 * plane + narrow) * sizeof(B);
  }
};

// Adjacent pairs in each head. The first half of the pairs receives
// vertical coordinates and even frequencies, the second horizontal and odd.
void Rotate(const float* q, const float* k, const float* v, B* query, B* key,
            B* value, unsigned first, unsigned rows, unsigned cols,
            unsigned hidden, unsigned dim, float theta, hipStream_t stream) {
  hip::elementwise::Transform(
      std::size_t{rows} * hidden / 2, stream, [=] __device__(std::size_t i) {
        const auto index = 2 * i;
        const unsigned token = first + index / hidden;
        const unsigned pair = (index % dim) / 2;
        const bool x = pair >= dim / 4;
        const auto phase = hip::attention::CoordinatePhase(
            theta, dim, 2 * (pair % (dim / 4)) + x,
            x ? token % cols : token / cols);
        const auto a = phase.Rotate(q[index], q[index + 1]);
        const auto b = phase.Rotate(k[index], k[index + 1]);
        const auto at = std::size_t{first} * hidden + index;
        query[at] = B(a.x);
        query[at + 1] = B(a.y);
        key[at] = B(b.x);
        key[at + 1] = B(b.y);
        value[at] = B(v[index]);
        value[at + 1] = B(v[index + 1]);
      });
}

using Attention = void (*)(hip::attention::DenseRows<B>, unsigned, unsigned,
                           hipStream_t);
Attention ResolveAttention(unsigned width) {
  switch (width) {
    case 64:
      return hip::attention::LaunchWmmaRows<64, true>;
    case 128:
      return hip::attention::LaunchWmmaRows<128, true>;
    default:
      return [](hip::attention::DenseRows<B> map, unsigned rows, unsigned heads,
                hipStream_t stream) {
        hip::attention::LaunchPerQuery<0>(map, rows, heads, 1, stream,
                                          map.width);
      };
  }
}

}  // namespace

struct VisionEncoder::Impl {
  std::unique_ptr<CheckpointWeights> checkpoint;
  const Vision config;
  const unsigned hidden, capacity;
  Attention attend;
  std::mutex mutex;
  hipblasHandle_t blas{};
  DeviceBuffer<> weights;
  std::size_t bytes{};
  std::atomic<bool> ready{false};
  const float *pre_norm{}, *merge_norm{};
  Projection patch{}, merge{}, in{}, out{};
  std::vector<Block> layers;

  Impl(std::unique_ptr<CheckpointWeights> source, unsigned chunk)
      : checkpoint(std::move(source)),
        config(*checkpoint->config.vision),
        hidden(checkpoint->config.hidden),
        capacity(chunk),
        attend(ResolveAttention(config.hidden / config.heads)) {
    bytes = Bind(nullptr);
  }
  ~Impl() {
    if (blas)
      hip::LogCleanupError(hipblasDestroy(blas));
  }

  // The same walk sizes the slab at load and binds it on first image use.
  std::size_t Bind(std::byte* storage,
                   const std::function<bool()>& cancelled = {}) {
    std::size_t offset = 0;
    const auto append = [&](const void* src, std::size_t size) -> const void* {
      auto* dst = storage ? storage + offset : nullptr;
      if (dst)
        HIP_CHECK(hipMemcpy(dst, src, size, hipMemcpyHostToDevice));
      offset += (size + 255) / 256 * 256;
      return dst;
    };
    const auto matrix = [&](const Linear& w) -> Projection {
      if (w.dtype != core::weights::DType::kBF16 || w.qscale || w.block_scale)
        throw std::invalid_argument("Mistral 5: expected a BF16 vision matrix");
      return {
          static_cast<const B*>(append(w.data, w.rows * w.cols * sizeof(B))),
          w.rows, w.cols};
    };
    const auto norm = [&](const std::vector<float>& w) {
      return static_cast<const float*>(
          append(w.data(), w.size() * sizeof(float)));
    };
    const auto& w = *checkpoint->vision;
    patch = matrix(w.patch);
    pre_norm = norm(w.pre_norm);
    merge_norm = norm(w.merge_norm);
    merge = matrix(w.merge);
    in = matrix(w.adapter_in);
    out = matrix(w.adapter_out);
    layers.clear();
    for (const auto& b : w.layers) {
      CheckCancellation(cancelled);
      layers.push_back({norm(b.attention_norm), norm(b.ffn_norm), matrix(b.q),
                        matrix(b.k), matrix(b.v), matrix(b.out), matrix(b.gate),
                        matrix(b.up), matrix(b.down)});
    }
    return offset;
  }
  void Materialize(const std::function<bool()>& cancelled) {
    if (ready.load())
      return;
    DeviceBuffer<> slab(bytes);
    Bind(slab.get(), cancelled);
    HIPBLAS_CHECK(hipblasCreate(&blas));
    weights = std::move(slab);
    checkpoint.reset();
    ready.store(true);
  }

  EncodedImage Encode(std::size_t first, unsigned cols, unsigned rows,
                      std::span<const float> rgb, hipStream_t stream,
                      const std::function<bool()>& cancelled) {
    const auto& v = config;
    const Workspace s(v, hidden, capacity, cols, rows);
    const auto n = s.patches, width = v.hidden, dim = width / v.heads;
    if (rgb.size() != std::size_t{n} * 3 * v.patch * v.patch)
      throw std::invalid_argument("Mistral 5: inconsistent image pixels");
    CheckCancellation(cancelled);
    const std::lock_guard lock(mutex);
    CheckCancellation(cancelled);
    Materialize(cancelled);
    CheckCancellation(cancelled);
    HIPBLAS_CHECK(hipblasSetStream(blas, stream));
    DeviceBuffer<float> floats(s.plane + s.wide);
    DeviceBuffer<B> operands(4 * s.plane + s.narrow);
    const auto cells = std::size_t{cols} * rows;
    EncodedImage result{first, cols, rows, DeviceBuffer<float>(cells * hidden)};
    auto* x = floats.get();
    auto* tmp = x + s.plane;
    auto* q = operands.get();
    auto* key = q + s.plane;
    auto* value = key + s.plane;
    auto* ctx = value + s.plane;
    auto* input = ctx + s.plane;
    const auto project = [&](Projection w, const B* a, float* dst,
                             std::size_t count) {
      hip::gemm::BlasProjection(blas, HIP_R_16BF, w.weights, a, dst, count,
                                w.rows, w.cols, stream);
    };
    HIP_CHECK(hipMemcpyAsync(tmp, rgb.data(), rgb.size_bytes(),
                             hipMemcpyHostToDevice, stream));
    const auto grid = cols * v.merge;
    hip::vision::Patchify(
        tmp, input, grid * v.patch, rows * v.merge * v.patch, grid, v.patch, 1,
        1, 0, n, 0.F, stream,
        [] __device__(float pixel, unsigned) { return pixel; });
    project(patch, input, x, n);
    hip::LaunchBatchedRMSNorm(x, pre_norm, x, nullptr, n, width, 1e-5F, stream);
    const auto chunks = [&](auto run) {
      for (unsigned at = 0; at < n; at += s.chunk) {
        CheckCancellation(cancelled);
        run(at, std::min(s.chunk, n - at));
      }
    };
    const auto residual = [&](const Projection& w, const B* a, std::size_t at,
                              unsigned count) {
      project(w, a, tmp, count);
      auto* dst = x + at * width;
      hip::LaunchBatchedResidualAdd(dst, tmp, dst, count, width, stream);
    };
    for (const auto& b : layers) {
      families::vision::RunPreNormBlock(
          chunks,
          [&](families::vision::Sublayer sub, std::size_t at, unsigned count) {
            const auto* scale = sub == families::vision::Sublayer::Attention
                                    ? b.attention_norm
                                    : b.ffn_norm;
            hip::LaunchBatchedRMSNorm(x + at * width, scale, nullptr, input,
                                      count, width, 1e-5F, stream);
          },
          [&](unsigned at, unsigned count) {
            auto* k = tmp + std::size_t{count} * width;
            auto* z = k + std::size_t{count} * width;
            project(b.q, input, tmp, count);
            project(b.k, input, k, count);
            project(b.v, input, z, count);
            Rotate(tmp, k, z, q, key, value, at, count, grid, width, dim,
                   v.rope_theta, stream);
          },
          [&] {
            CheckCancellation(cancelled);
            hip::attention::DenseRows<B> map{
                q,     key,
                value, ctx,
                n,     dim,
                1,     width,
                width, width,
                1,     dim,
                width, 1.F / std::sqrt(float(dim))};
            attend(map, n, v.heads, stream);
          },
          [&](std::size_t at, unsigned count) {
            residual(b.out, ctx + at * width, at, count);
          },
          [&](std::size_t at, unsigned count) {
            auto* up = tmp + std::size_t{count} * v.intermediate;
            project(b.gate, input, tmp, count);
            project(b.up, input, up, count);
            hip::activation::SwiGlu(tmp, up, nullptr, input, count,
                                    v.intermediate, v.intermediate, stream);
            residual(b.down, input, at, count);
          });
    }
    CheckCancellation(cancelled);
    hip::LaunchBatchedRMSNorm(x, merge_norm, x, nullptr, n, width, 1e-5F,
                              stream);
    hip::vision::MergePatches<true>(x, input, grid, width, v.merge, 0,
                                    width * v.merge * v.merge, s.plane, stream);
    project(merge, input, tmp, cells);
    hip::elementwise::Transform(
        cells * width, stream,
        [=] __device__(std::size_t i) { input[i] = B(tmp[i]); });
    project(in, input, tmp, cells);
    hip::elementwise::Transform(
        cells * hidden, stream, [=] __device__(std::size_t i) {
          input[i] = B(hip::activation::GeluTanh(tmp[i]));
        });
    project(out, input, result.features.get(), cells);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    CheckCancellation(cancelled);
    return result;
  }
};

VisionEncoder::VisionEncoder(std::unique_ptr<CheckpointWeights> checkpoint,
                             unsigned chunk_rows) {
  if (!checkpoint || !checkpoint->config.vision || !checkpoint->vision ||
      !chunk_rows)
    throw std::invalid_argument("Mistral 5: invalid vision encoder setup");
  impl_ = std::make_unique<Impl>(std::move(checkpoint), chunk_rows);
}
VisionEncoder::~VisionEncoder() = default;
std::size_t VisionEncoder::PendingBytes() const {
  return impl_->ready.load() ? 0 : impl_->bytes;
}
std::size_t VisionEncoder::ResidentBytes() const {
  return impl_->bytes - PendingBytes();
}
std::size_t VisionEncoder::ScratchBytes(unsigned cols, unsigned rows) const {
  return Workspace(impl_->config, impl_->hidden, impl_->capacity, cols, rows)
      .Bytes();
}
EncodedImage VisionEncoder::Encode(std::size_t first, unsigned cols,
                                   unsigned rows, std::span<const float> rgb,
                                   hipStream_t stream,
                                   const std::function<bool()>& cancelled) {
  return impl_->Encode(first, cols, rows, rgb, stream, cancelled);
}

void InsertImages(ImageRows images, std::size_t start, unsigned count,
                  float* embeddings, unsigned hidden, unsigned streams,
                  hipStream_t stream) {
  for (const auto& image : images) {
    for (unsigned y = 0; y < image.rows; ++y) {
      const auto row = image.first + std::size_t{y} * (image.cols + 1);
      const auto first = std::max(start, row);
      const auto end = std::min(start + count, row + image.cols);
      if (first >= end)
        continue;
      const auto source = std::size_t{y} * image.cols + (first - row);
      hip::vision::InjectRows(
          stream, embeddings + (first - start) * hidden * streams,
          image.features.get() + source * hidden,
          static_cast<unsigned>(end - first), hidden, streams);
    }
  }
}
}  // namespace gufo::models::mistral5::runtime
