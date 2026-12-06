#pragma once

#include <hip/hip_runtime_api.h>

#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::kernels::rocm {

// Host descriptors often contain pointers fixed during graph capture. The DMA
// source must outlive every replay, including graph executable clones.
template<class T>
void UploadDescriptorTable(T* device, std::span<const T> entries,
                           hipStream_t stream) {
  if (entries.empty())
    return;
  const auto check = [](hipError_t status) {
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
  };
  auto data = std::make_unique<std::vector<T>>(entries.begin(), entries.end());
  const auto destroy = +[](void* p) { delete static_cast<std::vector<T>*>(p); };
  const auto* source = data->data();
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  hipGraph_t graph{};
  if (stream)
    check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph));
  if (status == hipStreamCaptureStatusActive) {
    hipUserObject_t object{};
    check(hipUserObjectCreate(&object, data.get(), destroy, 1,
                              hipUserObjectNoDestructorSync));
    data.release();
    const auto retained =
        hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove);
    if (retained != hipSuccess) {
      (void)hipUserObjectRelease(object);
      check(retained);
    }
    check(hipMemcpyAsync(device, source, entries.size_bytes(),
                         hipMemcpyHostToDevice, stream));
    return;
  }
  check(hipMemcpyAsync(device, source, entries.size_bytes(),
                       hipMemcpyHostToDevice, stream));
  auto* owner = data.release();
  const auto queued = hipLaunchHostFunc(stream, destroy, owner);
  if (queued != hipSuccess) {
    (void)hipStreamSynchronize(stream);
    destroy(owner);
    check(queued);
  }
}
}  // namespace gufo::kernels::rocm
