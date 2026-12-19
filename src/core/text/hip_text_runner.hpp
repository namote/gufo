#ifndef GUFO_CORE_TEXT_HIP_TEXT_RUNNER_HPP_
#define GUFO_CORE_TEXT_HIP_TEXT_RUNNER_HPP_

#include <chrono>
#include <cstring>
#include <thread>

#include "src/cache/component_resources.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/core/logging.hpp"
#include "src/core/text/text_model_runner.hpp"

namespace gufo::server {

// Owns a four-byte device buffer and a private stream from load, so probing
// a lost context needs no allocation. HIP context loss is sticky: after a GPU
// reset even this memset fails with a hard error. Only such an error marks the
// device lost; a memset still pending at the deadline may be queued behind
// long kernels on the shared hardware queues, so it counts as usable.
class HipTextModelRunner : public TextModelRunner {
public:
  HipTextModelRunner() {
    preview_first_token_ = true;
    HIP_CHECK(hipStreamCreateWithFlags(&probe_stream_, hipStreamNonBlocking));
    if (const auto error = hipMalloc(&probe_buffer_, sizeof(std::uint32_t));
        error != hipSuccess) {
      hip::LogCleanupError(hipStreamDestroy(probe_stream_));
      throw std::runtime_error(std::string("device probe allocation: ") +
                               hipGetErrorString(error));
    }
  }
  ~HipTextModelRunner() override {
    hip::LogCleanupError(hipFree(probe_buffer_));
    hip::LogCleanupError(hipStreamDestroy(probe_stream_));
  }
  HipTextModelRunner(const HipTextModelRunner&) = delete;
  HipTextModelRunner& operator=(const HipTextModelRunner&) = delete;
  HipTextModelRunner(HipTextModelRunner&&) = delete;
  HipTextModelRunner& operator=(HipTextModelRunner&&) = delete;

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    if (!probe_pending_) {
      // Clear the failed work unit's thread-local error before probing.
      (void)hipGetLastError();
      if (hipMemsetAsync(probe_buffer_, 0, sizeof(std::uint32_t),
                         probe_stream_) != hipSuccess ||
          hipGetLastError() != hipSuccess)
        return DeviceProbeStatus::kLost;
      probe_pending_ = true;
    }
    const auto status = hipStreamQuery(probe_stream_);
    if (status == hipErrorNotReady)
      return DeviceProbeStatus::kPending;
    probe_pending_ = false;
    return status == hipSuccess ? DeviceProbeStatus::kUsable
                                : DeviceProbeStatus::kLost;
  }

  [[nodiscard]] bool DeviceUsable() const override {
    constexpr auto kTimeout = std::chrono::seconds(5);
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    for (;;) {
      const auto status = PollDevice();
      if (status == DeviceProbeStatus::kUsable)
        return true;
      if (status == DeviceProbeStatus::kLost)
        return false;
      if (std::chrono::steady_clock::now() >= deadline) {
        Logger::Warn("scheduler", "event=device_probe_timeout timeout_s=" +
                                      std::to_string(kTimeout.count()));
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  MemoryCheck CheckRequestMemory(RequestMemoryClaim claim,
                                 bool releasable_elsewhere) const override;
  std::shared_ptr<void> ReserveRequestMemory(
      const TextPromptContext* context) const override;

protected:
  virtual std::size_t DeferredRequestBytes() const { return 0; }
  std::shared_ptr<RequestMemoryBudget> image_memory_ =
      std::make_shared<RequestMemoryBudget>();

private:
  hipStream_t probe_stream_{};
  void* probe_buffer_{};
  mutable bool probe_pending_{false};
};

// Add current device and host admission budgets to model-owned byte counts.
TextRunnerResourceClaim HipSessionClaim(TextRunnerResourceClaim claim,
                                        bool device_snapshots = false);

std::unique_ptr<ComponentCacheResources> CreateHipComponentCacheResources(
    std::unique_ptr<cache::Adapter> adapter,
    std::function<std::size_t()> pending_memory = {});

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_HIP_TEXT_RUNNER_HPP_
