#pragma once

#include <hip/hip_runtime.h>

#include <utility>

namespace gufo::hip {

// One executable graph. The caller owns the shape key and decides when an
// eager pass is needed. A rejected body never publishes its captured prefix.
class CapturedGraph {
public:
  enum class Stage { Begin, End, Instantiate };
  CapturedGraph() = default;
  CapturedGraph(CapturedGraph&& other) noexcept
      : instance_(std::exchange(other.instance_, nullptr)) {}
  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;
  ~CapturedGraph() { Reset(); }

  void Reset() noexcept {
    if (instance_)
      (void)hipGraphExecDestroy(std::exchange(instance_, nullptr));
  }
  explicit operator bool() const noexcept { return instance_ != nullptr; }

  bool Record(hipStream_t stream, auto&& body, auto&& check) {
    if (!check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
               Stage::Begin))
      return false;
    hipGraph_t graph = nullptr;
    bool ok;
    try {
      ok = body();
    } catch (...) {
      (void)hipStreamEndCapture(stream, &graph);
      if (graph)
        (void)hipGraphDestroy(graph);
      throw;
    }
    const auto end = hipStreamEndCapture(stream, &graph);
    struct Release {
      hipGraph_t graph;
      ~Release() {
        if (graph)
          (void)hipGraphDestroy(graph);
      }
    } release{graph};
    if (!check(end == hipSuccess && !graph ? hipErrorInvalidHandle : end,
               Stage::End) ||
        !ok)
      return false;
    CapturedGraph recorded;
    const auto status =
        hipGraphInstantiate(&recorded.instance_, graph, nullptr, nullptr, 0);
    if (!check(
            status == hipSuccess && !recorded ? hipErrorInvalidHandle : status,
            Stage::Instantiate))
      return false;
    std::swap(instance_, recorded.instance_);
    return true;
  }
  hipError_t Launch(hipStream_t stream) const {
    return hipGraphLaunch(instance_, stream);
  }

private:
  hipGraphExec_t instance_{};
};

}  // namespace gufo::hip
