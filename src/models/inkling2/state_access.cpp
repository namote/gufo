// SessionStateAccess (state_layout.hpp): the HIP copies of a Session's state
// for the cache adapter. The host part (frontier, hooks, stream geometry) is
// in state_layout.cpp, so the cache CPU tests link the real adapter with a
// host-memory fake of this file only (tests/cache/fake_engine.cpp).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <shared_mutex>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {

// ---------------------------------------------------------------------------------------------
// SessionStateAccess copies: with state_layout.cpp, the one place that knows
// the Session buffer layout.
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    // Clear it: the next launch check on this thread would report it.
    (void)hipGetLastError();
    throw std::runtime_error(std::string("inkling2 state copy: ") + what +
                             ": " + hipGetErrorString(e));
  }
}
// The cache's host buffers can be adjacent registrations, and HIP rejects a
// copy whose host range spans two; the core snapshot copies split there. They
// queue on the engine's default stream, so wait for them (after a failed
// submission too: callers reuse the buffers once a copy returns).
void Settle(hipError_t submitted, const char* what) {
  const hipError_t settled = hipStreamSynchronize(nullptr);
  Check(submitted != hipSuccess ? submitted : settled, what);
}
}  // namespace

void SessionStateAccess::LogitsOut(const Session& s, std::byte* dst,
                                   std::size_t bytes) {
  (void)s.logits();  // copies device-held logits
  if (s.logits_.size() * 4 != bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  std::memcpy(dst, s.logits_.data(), bytes);
}

void SessionStateAccess::RowsOut(const Session& s, std::uint32_t visit,
                                 bool value, cache::Rows first, cache::Rows end,
                                 std::byte* dst) {
  const auto sl = RowStream(s, visit, value);
  if (sl.global) {  // through the region's park addresses (session_rows.cpp)
    GlobalRowsOut(s, visit, value, first, end, dst);
    return;
  }
  const auto* base = static_cast<const std::byte*>(sl.base);
  const bool ring = true;
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  ForEachRowPiece(
      first, end, sl.rows, ring, [&](std::size_t slot_row, std::size_t n) {
        copied = hip::CopySnapshotToHost(dst, base + slot_row * kKvRowBytes,
                                         n * kKvRowBytes, nullptr);
        dst += n * kKvRowBytes;
        return copied == hipSuccess;
      });
  Settle(copied, "rows out");
}

void SessionStateAccess::RowsIn(Session& s, std::uint32_t visit, bool value,
                                cache::Rows first, cache::Rows end,
                                const std::byte* src) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const auto sl = RowStream(s, visit, value);
  if (sl.global) {  // into the restore's staged pages (session_rows.cpp)
    GlobalRowsIn(s, visit, value, first, end, src);
    return;
  }
  auto* base = static_cast<std::byte*>(sl.base);
  const bool ring = true;
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  ForEachRowPiece(
      first, end, sl.rows, ring, [&](std::size_t slot_row, std::size_t n) {
        copied = hip::CopySnapshotToDevice(base + slot_row * kKvRowBytes, src,
                                           n * kKvRowBytes, nullptr);
        src += n * kKvRowBytes;
        return copied == hipSuccess;
      });
  Settle(copied, "rows in");
}

void SessionStateAccess::KvarnPlaneOut(const Session& s, std::uint32_t visit,
                                       std::size_t offset, std::size_t n,
                                       std::byte* dst) {
  const auto& sl = s.slots_.at(visit);
  if (!IsKvarn(s.kv_) || !sl.global || offset > kKvarnPlaneStateBytes ||
      n > kKvarnPlaneStateBytes - offset)
    throw std::invalid_argument("inkling2: invalid KVarN plane capture");
  hipError_t copied = hipSuccess;
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    std::size_t done = 0;
    while (done < n && copied == hipSuccess) {
      const std::size_t at = offset + done;
      const bool value = at >= kKvarnPlaneBytes;
      const std::size_t inner = at - (value ? kKvarnPlaneBytes : 0);
      const std::size_t piece = std::min(n - done, kKvarnPlaneBytes - inner);
      copied = hip::CopySnapshotToHost(
          dst + done,
          static_cast<const std::byte*>(value ? sl.v : sl.k) + inner, piece,
          nullptr);
      done += piece;
    }
    Settle(copied, "plane out");
  }
  MaskKvarnPlane(s.pos_, offset, {dst, n});
}

void SessionStateAccess::KvarnPlaneIn(Session& s, std::uint32_t visit,
                                      const std::byte* src) {
  const auto& sl = s.slots_.at(visit);
  if (!IsKvarn(s.kv_) || !sl.global)
    throw std::invalid_argument("inkling2: invalid KVarN plane restore");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  hipError_t copied =
      hip::CopySnapshotToDevice(sl.k, src, kKvarnPlaneBytes, nullptr);
  if (copied == hipSuccess)
    copied = hip::CopySnapshotToDevice(sl.v, src + kKvarnPlaneBytes,
                                       kKvarnPlaneBytes, nullptr);
  Settle(copied, "plane in");
}

void SessionStateAccess::PrepareRestore(Session& s, std::size_t rows) {
  s.PrepareRestore(rows);
}

void SessionStateAccess::DeviceBytesOut(const void* src, std::size_t n,
                                        std::byte* dst) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToHost(dst, src, n, nullptr), "checkpoint out");
}

void SessionStateAccess::ConvVisitOut(const Session& s, std::uint32_t visit,
                                      std::size_t inner, std::size_t n,
                                      std::byte* dst) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(
      hip::CopySnapshotToHost(
          dst,
          reinterpret_cast<const std::byte*>(s.slots_.at(visit).conv) + inner,
          n, nullptr),
      "conv out");
}
void SessionStateAccess::ConvVisitIn(Session& s, std::uint32_t visit,
                                     std::size_t inner, std::size_t n,
                                     const std::byte* src) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToDevice(
             reinterpret_cast<std::byte*>(s.slots_.at(visit).conv) + inner, src,
             n, nullptr),
         "conv in");
}

void SessionStateAccess::DraftFOut(const Session& s, std::size_t inner,
                                   std::size_t n, std::byte* dst) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to capture");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToHost(
             dst, reinterpret_cast<const std::byte*>(s.draft_.f) + inner, n,
             nullptr),
         "draft out");
}
void SessionStateAccess::DraftFIn(Session& s, std::size_t inner, std::size_t n,
                                  const std::byte* src) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to restore");
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToDevice(
             reinterpret_cast<std::byte*>(s.draft_.f) + inner, src, n, nullptr),
         "draft in");
}

}  // namespace gufo::models::inkling2
