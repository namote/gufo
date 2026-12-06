#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gufo::hip::kv {
struct TokenRange {
  unsigned begin, end;
  constexpr unsigned Count() const { return begin < end ? end - begin : 0; }
};
/// Transfer disjoint logical positions between the FP16 plane and linear
/// staging. The second range allows skipping evicted rows between sink and
/// tail.
hipError_t CopyRingRows(const __half* k, const __half* v, __half* out_k,
                        __half* out_v, unsigned width, unsigned staging_first,
                        unsigned ring, TokenRange first, TokenRange second,
                        bool to_ring, hipStream_t stream);
}  // namespace gufo::hip::kv
