#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_TELEMETRY_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_TELEMETRY_HPP_

#include <cstdint>
#include <sstream>
#include <string_view>

#include "src/core/hip/detail/dispatch_telemetry.hpp"

// Qwen executor events on the shared dispatch telemetry stream.
namespace gufo::hip::detail {

inline void EmitQwenExecutionPolicy(std::uint64_t fingerprint) {
  EmitDispatchTelemetry("qwen_policy", [&](std::ostringstream& output) {
    output << ",\"fingerprint\":" << fingerprint;
  });
}

inline void EmitQwenRouteResolution(std::string_view mode,
                                    std::uint32_t layer_index,
                                    std::string_view layer_kind,
                                    std::uint64_t route_fingerprint,
                                    std::uint32_t rejection_mask) {
  EmitDispatchTelemetry("qwen_route", [&](std::ostringstream& output) {
    WriteTelemetryField(output, "mode", mode);
    output << ",\"layerIndex\":" << layer_index;
    WriteTelemetryField(output, "layerKind", layer_kind);
    output << ",\"routeFingerprint\":" << route_fingerprint
           << ",\"rejectionMask\":" << rejection_mask;
  });
}

inline void EmitQwenGraphEligibility(std::uint64_t policy_fingerprint,
                                     std::uint64_t workload_identity,
                                     std::uint32_t rejection_mask) {
  EmitDispatchTelemetry(
      "qwen_graph_eligibility", [&](std::ostringstream& output) {
        output << ",\"policyFingerprint\":" << policy_fingerprint
               << ",\"workloadIdentity\":" << workload_identity
               << ",\"rejectionMask\":" << rejection_mask;
      });
}

}  // namespace gufo::hip::detail

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_TELEMETRY_HPP_
