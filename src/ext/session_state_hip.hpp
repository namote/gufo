// The HIP backend of session state memory (session_state.hpp): virtual
// memory pages where the device supports them, whole allocations otherwise.
#ifndef GUFO_EXT_SESSION_STATE_HIP_HPP_
#define GUFO_EXT_SESSION_STATE_HIP_HPP_

#include <memory>
#include <shared_mutex>
#include <string>

#include "src/ext/session_state.hpp"

namespace gufo::mem {

/// Whether `device` can demand-map session state: virtual memory management
/// and an allocation granularity that divides kPageBytes. False with
/// `reason` set otherwise.
[[nodiscard]] bool DemandMappingSupported(int device, std::string* reason);

/// The backend for `device`: demand pages when `demand` and the device
/// supports them (else whole allocations, `reason` saying why). HIP calls
/// take `gate` shared when it is set (a model's graph-capture gate).
[[nodiscard]] std::unique_ptr<PageBackend> CreateHipPageBackend(
    int device, bool demand, std::shared_mutex* gate, std::string* reason);

}  // namespace gufo::mem

#endif  // GUFO_EXT_SESSION_STATE_HIP_HPP_
