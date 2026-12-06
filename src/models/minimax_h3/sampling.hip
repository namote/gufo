#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool ValidateTarget(std::string* error) {
  int device = 0;
  hipError_t status = hipGetDevice(&device);
  if (status != hipSuccess) {
    SetError(error, std::string("hipGetDevice: ") + hipGetErrorString(status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, device);
  if (status != hipSuccess) {
    SetError(error, std::string("hipGetDeviceProperties: ") +
                        hipGetErrorString(status));
    return false;
  }
  if (!std::string_view(properties.gcnArchName).starts_with("gfx1151") ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 Euler sampling supports only integrated gfx1151 "
             "Strix Halo; detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

}  // namespace

bool HipEulerUpdate(void* sample_f32, std::size_t sample_elements,
                    std::size_t sample_offset, const void* last_f32,
                    const void* previous_f32, std::size_t velocity_elements,
                    float sigma_from_timestep, float ratio, float extrapolation,
                    void* stream, std::string* error) {
  if (sample_f32 == nullptr || last_f32 == nullptr || previous_f32 == nullptr ||
      velocity_elements == 0 || sample_offset > sample_elements ||
      velocity_elements > sample_elements - sample_offset ||
      velocity_elements >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) *
              256ULL ||
      !std::isfinite(sigma_from_timestep) || sigma_from_timestep <= 0.0F ||
      !std::isfinite(ratio) || ratio < 0.0F || ratio >= 1.0F ||
      !std::isfinite(extrapolation) || extrapolation < -2.0F ||
      extrapolation > 2.0F) {
    SetError(error, "invalid MiniMax H3 HIP Euler update");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  float* state = static_cast<float*>(sample_f32) + sample_offset;
  const auto* last = static_cast<const float*>(last_f32);
  const auto* previous = static_cast<const float*>(previous_f32);
  ::gufo::hip::elementwise::Transform(
      velocity_elements, static_cast<hipStream_t>(stream),
      [=] __device__(size_t i) {
        const float x = state[i],
                    velocity =
                        last[i] + extrapolation * (last[i] - previous[i]);
        const float denoised = x + sigma_from_timestep * velocity;
        state[i] = ratio * x + (1.F - ratio) * denoised;
      });
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 Euler kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
