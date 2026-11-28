#include "src/ext/session_state.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

#include "src/core/hip/managed_alloc.hpp"

namespace gufo::mem {

// Every row is backed from creation (a request past the shape, such as a
// frontier plus its key-tile margin at the end of the context, is backed as
// far as the region goes, as upstream's regions clamp it).
bool Region::Ensure(std::size_t, std::string*) const {
  return true;
}

bool Region::PrepareWrite(std::size_t, std::size_t, std::size_t,
                          std::string*) const {
  return true;
}

std::vector<bool> Region::Restore(
    std::span<const std::shared_ptr<SharedPage>> plan, std::size_t) const {
  return std::vector<bool>(plan.size(), false);
}

bool Region::SettleRemaps(std::string*) const {
  return true;
}

std::unique_ptr<SessionState> SessionState::Create(
    const StateDeclaration& declaration, std::string* error, bool) {
  std::unique_ptr<SessionState> state(new SessionState());
  const auto fail = [&](const std::string& why) {
    if (error)
      *error = why;
    return nullptr;
  };
  const auto& buffers = declaration.buffers();
  state->data_.reserve(buffers.size());
  state->regions_.reserve(buffers.size());
  for (StateBufferId id = 0; id < buffers.size(); ++id) {
    const StateBuffer& b = buffers[id];
    const std::size_t bytes = declaration.Bytes(id, StateBytes::kSize);
    void* p = nullptr;
    const hipError_t status = hip::AllocateDevice(&p, bytes);
    if (status != hipSuccess || p == nullptr) {
      (void)hipGetLastError();
      return fail("cannot allocate " + std::to_string(bytes) +
                  " bytes of session state: " + hipGetErrorString(status));
    }
    state->allocations_.push_back(p);
    if (hipMemsetAsync(p, 0, bytes, nullptr) != hipSuccess) {
      (void)hipGetLastError();
      return fail("cannot clear session state");
    }
    state->data_.push_back(p);
    state->regions_.push_back(
        b.kind == StateKind::kFixed
            ? nullptr
            : std::make_shared<Region>(p, bytes, b.shape));
    state->allocated_bytes_ += bytes;
  }
  if (hipStreamSynchronize(nullptr) != hipSuccess) {
    (void)hipGetLastError();
    return fail("cannot clear session state");
  }
  return state;
}

SessionState::~SessionState() {
  regions_.clear();
  for (void* p : allocations_)
    (void)hipFree(p);
}

}  // namespace gufo::mem
