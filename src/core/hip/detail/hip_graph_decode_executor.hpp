#ifndef GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_
#define GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_

#include <hip/hip_runtime.h>

#include <compare>
#include <cstdint>
#include <optional>

#include "src/core/hip/captured_graph.hpp"

namespace gufo::hip {
class DecoderExecutor;
}

namespace gufo::hip::detail {

struct HipGraphCaptureKey {
  std::uint64_t execution_identity{0};
  std::uint64_t workload_identity{0};

  [[nodiscard]] friend constexpr auto operator<=>(
      const HipGraphCaptureKey&, const HipGraphCaptureKey&) noexcept = default;
};

class GraphSlot {
public:
  GraphSlot() = default;
  GraphSlot(const GraphSlot&) = delete;
  GraphSlot& operator=(const GraphSlot&) = delete;

  void Reset() noexcept {
    graph_.Reset();
    capture_key_.reset();
    capture_attempted_ = false;
  }

  [[nodiscard]] bool IsEnabled() const noexcept { return is_enabled_; }
  [[nodiscard]] bool IsCaptured() const noexcept { return bool(graph_); }
  [[nodiscard]] bool IsCapturedFor(HipGraphCaptureKey key) const noexcept {
    return graph_ && capture_key_.has_value() && *capture_key_ == key;
  }

private:
  friend class ::gufo::hip::DecoderExecutor;
  CapturedGraph graph_;
  std::optional<HipGraphCaptureKey> capture_key_;
  bool capture_attempted_{false};
  bool is_enabled_{true};
};

}  // namespace gufo::hip::detail

#endif  // GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_
