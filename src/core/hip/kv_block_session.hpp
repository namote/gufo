#pragma once

#include <hip/hip_runtime.h>

#include "src/core/hip/kv_block_pool.hpp"

namespace gufo::hip {
// The block table of one live session. The arena owns the pinned/device
// allocations and chooses the row geometry and reservation policy.
struct KvBlockSession {
  KvBlockPool& pool;
  KvBlockReservation& reservation;
  std::vector<std::uint32_t>& blocks;
  std::size_t& unmapped;
  std::uint32_t* host;
  std::uint32_t* device;
  hipStream_t stream;

  void Ensure(std::size_t count);
  void Trim(std::size_t count);
  void PrepareRestore(std::size_t count);
  void EnsureRestoreBlock(std::uint32_t logical);
  void Map(std::uint32_t logical, std::uint32_t physical);
  void Upload();
  void Unshare(std::uint32_t first, std::uint32_t end);
  void Release(std::size_t first) noexcept;
  static constexpr std::uint32_t kUnmapped = ~std::uint32_t{0};
};
}  // namespace gufo::hip
