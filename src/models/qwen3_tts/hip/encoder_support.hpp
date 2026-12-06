#ifndef GUFO_MODELS_QWEN3_TTS_HIP_ENCODER_SUPPORT_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_ENCODER_SUPPORT_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/tensor.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "src/core/hip/device_buffer.hpp"

namespace gufo::models::qwen3_tts::hip {

void RequireEncoderHip(hipError_t status, std::string_view operation);
void RequireEncoderRocblas(rocblas_status status, std::string_view operation);

template<typename Element>
using EncoderDeviceBuffer =
    core::hip::DeviceBuffer<Element, core::hip::FreeError::kIgnore>;

class EncoderWeights {
public:
  explicit EncoderWeights(const TensorStore& store) : store_(store) {}

  [[nodiscard]] const float* Load(std::string_view name,
                                  std::span<const std::uint64_t> shape);

  [[nodiscard]] const float* LoadBfloat16CodebookEmbedding(
      std::string_view embedding_sum_name, std::string_view cluster_usage_name,
      std::size_t codebook_size, std::size_t dimension);

private:
  const TensorStore& store_;
  std::vector<std::unique_ptr<EncoderDeviceBuffer<float>>> allocations_;
};

class EncoderF32Gemm {
public:
  EncoderF32Gemm();
  ~EncoderF32Gemm();

  EncoderF32Gemm(const EncoderF32Gemm&) = delete;
  EncoderF32Gemm& operator=(const EncoderF32Gemm&) = delete;

  void Run(const float* weight, const float* input, float* output,
           std::size_t rows, std::size_t output_columns, std::size_t reduction,
           hipStream_t stream);

private:
  rocblas_handle handle_{nullptr};
};

}  // namespace gufo::models::qwen3_tts::hip
#endif

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_ENCODER_SUPPORT_HPP_
