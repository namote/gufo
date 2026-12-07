#pragma once

#include <hip/hip_runtime.h>

#include <utility>

namespace gufo::hip {

// A side stream and its two ordering events have the lifetime of the loaded
// model. The main stream is supplied per pass (prefill and decode may differ).
class SideLane {
public:
  SideLane() = default;
  SideLane(const SideLane&) = delete;
  SideLane& operator=(const SideLane&) = delete;
  ~SideLane() { Reset(); }

  hipError_t Open(unsigned flags) {
    if (stream_)
      return hipErrorInvalidResourceHandle;
    auto status = hipStreamCreateWithFlags(&stream_, flags);
    if (status == hipSuccess)
      status = hipEventCreateWithFlags(&start_, hipEventDisableTiming);
    if (status == hipSuccess)
      status = hipEventCreateWithFlags(&done_, hipEventDisableTiming);
    if (status != hipSuccess)
      Reset();
    return status;
  }
  void Reset() noexcept {
    if (start_)
      (void)hipEventDestroy(std::exchange(start_, nullptr));
    if (done_)
      (void)hipEventDestroy(std::exchange(done_, nullptr));
    if (stream_)
      (void)hipStreamDestroy(std::exchange(stream_, nullptr));
  }

  void Swap(SideLane& other) noexcept {
    std::swap(stream_, other.stream_);
    std::swap(start_, other.start_);
    std::swap(done_, other.done_);
  }

  hipStream_t stream() const { return stream_; }
  hipEvent_t start() const { return start_; }
  hipEvent_t done() const { return done_; }

  hipError_t Fork(hipStream_t main) const {
    return Fence(main, stream_, start_);
  }
  hipError_t Join(hipStream_t main) const {
    const auto status = Fence(stream_, main, done_);
    if (status != hipSuccess) {
      hipStreamCaptureStatus capturing;
      if (hipStreamIsCapturing(stream_, &capturing) != hipSuccess ||
          capturing == hipStreamCaptureStatusNone)
        (void)hipStreamSynchronize(stream_);
    }
    return status;
  }

private:
  static hipError_t Fence(hipStream_t producer, hipStream_t consumer,
                          hipEvent_t event) {
    const auto status = hipEventRecord(event, producer);
    return status == hipSuccess ? hipStreamWaitEvent(consumer, event, 0)
                                : status;
  }
  hipStream_t stream_{};
  hipEvent_t start_{}, done_{};
};

}  // namespace gufo::hip
