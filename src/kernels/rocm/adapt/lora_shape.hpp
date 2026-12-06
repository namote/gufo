#pragma once

namespace gufo::kernels::rocm::adapt {

// The expand kernel stages this many adapter slots per row in shared memory.
inline constexpr unsigned kMaxSessionLoras = 4;

}  // namespace gufo::kernels::rocm::adapt
