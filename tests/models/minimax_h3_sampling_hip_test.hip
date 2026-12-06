#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/sampling.hpp"

namespace {

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  bool Allocate(std::size_t bytes) {
    return hipMalloc(&data_, bytes) == hipSuccess;
  }
  [[nodiscard]] void* data() const noexcept { return data_; }

private:
  void* data_{nullptr};
};

class Stream {
public:
  Stream() = default;
  ~Stream() {
    if (stream_ != nullptr) {
      (void)hipStreamDestroy(stream_);
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  bool Create() {
    return hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) ==
           hipSuccess;
  }
  [[nodiscard]] hipStream_t get() const noexcept { return stream_; }

private:
  hipStream_t stream_{nullptr};
};

bool CheckTarget() {
  int device = 0;
  hipDeviceProp_t properties{};
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&properties, device) != hipSuccess) {
    return false;
  }
  return std::string(properties.gcnArchName).starts_with("gfx1151") &&
         properties.integrated != 0;
}

bool CopyToDevice(void* destination, const void* source, std::size_t bytes,
                  hipStream_t stream) {
  return hipMemcpyAsync(destination, source, bytes, hipMemcpyHostToDevice,
                        stream) == hipSuccess;
}

float EulerReference(float sample, float last, float previous, float sigma,
                     float ratio, float extrapolation) {
  const float velocity = last + extrapolation * (last - previous);
  return sample + ((1.F - ratio) * sigma) * velocity;
}

bool NearEuler(float actual, float reference, float magnitude) {
  return std::abs(actual - reference) <=
         8.F * std::numeric_limits<float>::epsilon() * (1.F + magnitude);
}

bool RunEulerCase(float sigma_from_timestep, float ratio, float extrapolation) {
  constexpr std::array<float, 7> sample = {-7.0F, -8.0F, 10.0F, 20.0F,
                                           30.0F, 40.0F, -9.0F};
  constexpr std::array<float, 4> last = {1.003F, -2.007F, 0.501F, 4.009F};
  constexpr std::array<float, 4> previous = {0.499F, -1.011F, 0.249F, 5.013F};

  DeviceBuffer device_sample;
  DeviceBuffer device_last;
  DeviceBuffer device_previous;
  Stream stream;
  if (!device_sample.Allocate(sizeof(sample)) ||
      !device_last.Allocate(sizeof(last)) ||
      !device_previous.Allocate(sizeof(previous)) || !stream.Create() ||
      !CopyToDevice(device_sample.data(), sample.data(), sizeof(sample),
                    stream.get()) ||
      !CopyToDevice(device_last.data(), last.data(), sizeof(last),
                    stream.get()) ||
      !CopyToDevice(device_previous.data(), previous.data(), sizeof(previous),
                    stream.get())) {
    return false;
  }

  std::string error;
  if (!gufo::minimax_h3::HipEulerUpdate(
          device_sample.data(), sample.size(), 2, device_last.data(),
          device_previous.data(), last.size(), sigma_from_timestep, ratio,
          extrapolation, stream.get(), &error)) {
    std::cerr << error << '\n';
    return false;
  }
  std::array<float, 7> output{};
  if (hipMemcpyAsync(output.data(), device_sample.data(), sizeof(sample),
                     hipMemcpyDeviceToHost, stream.get()) != hipSuccess ||
      hipStreamSynchronize(stream.get()) != hipSuccess) {
    return false;
  }
  for (size_t i = 0; i < sample.size(); ++i) {
    if (i < 2 || i >= 2 + last.size()) {
      if (output[i] != sample[i])
        return false;
      continue;
    }
    const float ref = EulerReference(sample[i], last[i - 2], previous[i - 2],
                                     sigma_from_timestep, ratio, extrapolation);
    if (!NearEuler(output[i], ref, std::abs(sample[i]) + std::abs(ref)))
      return false;
  }
  return true;
}

bool RunEulerTrajectory(bool video) {
  constexpr std::array<float, 4> initial = {0.125F, -1.5F, 3.25F, 7.0F};
  constexpr std::array<std::array<float, 4>, 4> velocities = {{
      {0.75F, -0.5F, 1.25F, -2.0F},
      {-0.25F, 0.625F, -1.5F, 0.75F},
      {1.125F, -0.875F, 0.5F, -0.375F},
      {-0.625F, 1.75F, -0.125F, 0.5F},
  }};
  std::string error;
  auto schedule = gufo::minimax_h3::BuildServingSchedule(4, &error);
  auto plan = schedule.has_value()
                  ? gufo::minimax_h3::BuildEulerPlan(*schedule, 1, &error)
                  : std::nullopt;
  if (!plan.has_value()) {
    std::cerr << error << '\n';
    return false;
  }

  DeviceBuffer device_sample;
  DeviceBuffer device_velocity;
  Stream stream;
  if (!device_sample.Allocate(sizeof(initial)) ||
      !device_velocity.Allocate(sizeof(initial)) || !stream.Create() ||
      !CopyToDevice(device_sample.data(), initial.data(), sizeof(initial),
                    stream.get())) {
    return false;
  }
  auto reference = initial;
  std::array<float, 4> output{};
  for (std::size_t step = 0; step < velocities.size(); ++step) {
    const auto& item = (*plan)[step];
    if (!CopyToDevice(device_velocity.data(), velocities[step].data(),
                      sizeof(velocities[step]), stream.get()) ||
        !gufo::minimax_h3::HipEulerUpdate(
            device_sample.data(), initial.size(), 0, device_velocity.data(),
            device_velocity.data(), initial.size(),
            video ? item.video_sigma_from_timestep
                  : item.audio_sigma_from_timestep,
            video ? item.video_ratio : item.audio_ratio, 0.0F, stream.get(),
            &error) ||
        hipMemcpyAsync(output.data(), device_sample.data(), sizeof(output),
                       hipMemcpyDeviceToHost, stream.get()) != hipSuccess ||
        hipStreamSynchronize(stream.get()) != hipSuccess) {
      std::cerr << error << '\n';
      return false;
    }
    for (std::size_t index = 0; index < output.size(); ++index) {
      const float sigma = video ? item.video_sigma_from_timestep
                                : item.audio_sigma_from_timestep;
      const float ratio = video ? item.video_ratio : item.audio_ratio;
      reference[index] =
          EulerReference(reference[index], velocities[step][index],
                         velocities[step][index], sigma, ratio, 0.F);
      if (!NearEuler(output[index], reference[index],
                     std::abs(initial[index]) + std::abs(reference[index]))) {
        std::cerr << "Euler step " << step << " element " << index
                  << " expected " << reference[index] << " actual "
                  << output[index] << '\n';
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!CheckTarget()) {
    std::cerr << "MiniMax H3 sampling HIP test requires integrated gfx1151\n";
    return 77;
  }
  constexpr float sigma = 0.8648648858070374F, ratio = 0.9765625F;
  if (!RunEulerCase(sigma, ratio, 0.F) || !RunEulerCase(sigma, ratio, .25F) ||
      !RunEulerTrajectory(true) || !RunEulerTrajectory(false)) {
    std::cerr << "MiniMax H3 Euler deviates from the F32 update\n";
    return 1;
  }
  std::string error;
  void* const invalid_device_pointer =
      reinterpret_cast<void*>(std::uintptr_t{1});
  if (gufo::minimax_h3::HipEulerUpdate(
          invalid_device_pointer, 1, 0, invalid_device_pointer,
          invalid_device_pointer, 1, 0.0F, 0.5F, 0.0F, nullptr, &error)) {
    std::cerr << "MiniMax H3 HIP Euler accepted a zero-sigma step\n";
    return 1;
  }
  if (gufo::minimax_h3::HipEulerUpdate(
          invalid_device_pointer, 1, 1, invalid_device_pointer,
          invalid_device_pointer, 1, 0.25F, 0.5F, 0.0F, nullptr, &error)) {
    std::cerr << "MiniMax H3 HIP Euler accepted an out-of-bounds range\n";
    return 1;
  }
  std::cout << "MiniMax H3 gfx1151 GPU-state Euler checks passed\n";
  return 0;
}
