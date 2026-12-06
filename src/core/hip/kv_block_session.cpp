#include "src/core/hip/kv_block_session.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "src/core/hip/snapshot_copy.hpp"

namespace gufo::hip {
namespace {
void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}
}  // namespace

void KvBlockSession::Ensure(std::size_t count) {
  if (unmapped)
    throw std::logic_error("KV restore has unmapped blocks");
  const auto first = blocks.size();
  if (count <= first)
    return;
  blocks.reserve(count);
  auto fresh = pool.Allocate(count - first, &reservation);
  blocks.insert(blocks.end(), fresh.begin(), fresh.end());
  std::ranges::copy(fresh, host + first);
  Check(hipMemcpyAsync(device + first, host + first,
                       fresh.size() * sizeof(*host), hipMemcpyHostToDevice,
                       stream));
}
void KvBlockSession::Release(std::size_t first) noexcept {
  const auto tail = blocks.begin() + static_cast<std::ptrdiff_t>(first);
  const auto mapped_end = std::remove(tail, blocks.end(), kUnmapped);
  unmapped -= std::distance(mapped_end, blocks.end());
  pool.Release(std::span(tail, mapped_end));
}
void KvBlockSession::Trim(std::size_t count) {
  if (count < blocks.size()) {
    Check(hipStreamSynchronize(stream));
    Release(count);
    blocks.resize(count);
  }
}
void KvBlockSession::PrepareRestore(std::size_t count) {
  blocks.reserve(count);
  Trim(count);
  unmapped += count - blocks.size();
  blocks.resize(count, kUnmapped);
}
void KvBlockSession::EnsureRestoreBlock(std::uint32_t logical) {
  auto& physical = blocks.at(logical);
  if (physical == kUnmapped) {
    physical = pool.Allocate(1, &reservation).front();
    host[logical] = physical;
    --unmapped;
  }
}
void KvBlockSession::Map(std::uint32_t logical, std::uint32_t physical) {
  auto& entry = blocks.at(logical);
  if (entry == physical)
    return;
  pool.Retain(std::span(&physical, 1));
  const auto replaced = std::exchange(entry, physical);
  host[logical] = physical;
  if (replaced == kUnmapped)
    --unmapped;
  else
    pool.Release(std::span(&replaced, 1), reservation);
}
void KvBlockSession::Upload() {
  if (unmapped)
    throw std::logic_error("KV restore has unmapped blocks");
  if (!blocks.empty())
    Check(hipMemcpyAsync(device, host, blocks.size() * sizeof(*host),
                         hipMemcpyHostToDevice, stream));
}
void KvBlockSession::Unshare(std::uint32_t first, std::uint32_t end) {
  if (first >= end)
    return;
  const auto& geometry = pool.geometry();
  const auto last = std::min<std::size_t>(hip::KvBlockGeometry::BlocksFor(end),
                                          blocks.size());
  for (std::size_t logical = first >> hip::kKvBlockShift; logical < last;
       ++logical) {
    const auto shared = blocks[logical];
    if (shared == kUnmapped)
      throw std::logic_error("cannot write unmapped KV rows");
    if (pool.references(shared) < 2)
      continue;
    // Drain graph/table users before changing the pinned table. Copy every
    // plane before publishing the new physical block.
    Check(hipStreamSynchronize(stream));
    const auto copy = pool.Allocate(1, &reservation).front();
    try {
      for (std::size_t plane = 0; plane < geometry.planes().size(); ++plane) {
        const auto pitch = geometry.layer_pitch(plane);
        const auto width = geometry.block_bytes(plane);
        auto* base = pool.plane_data(plane);
        Check(CopyDeviceRows(base + copy * width, pitch, base + shared * width,
                             pitch, width, geometry.planes()[plane].layers,
                             stream));
      }
    } catch (...) {
      if (hipStreamSynchronize(stream) == hipSuccess)
        pool.Release(std::span(&copy, 1), reservation);
      throw;
    }
    blocks[logical] = copy;
    host[logical] = copy;
    try {
      Check(hipMemcpyAsync(device + logical, host + logical,
                           sizeof(std::uint32_t), hipMemcpyHostToDevice,
                           stream));
      Check(hipStreamSynchronize(stream));
    } catch (...) {
      // The queued copy may still read the old block.
      if (hipStreamSynchronize(stream) == hipSuccess)
        pool.Release(std::span(&shared, 1));
      throw;
    }
    pool.Release(std::span(&shared, 1));
  }
}

}  // namespace gufo::hip
