#pragma once

#include <hip/hip_runtime.h>

#include <memory>
#include <utility>

#include "src/core/hip/kv_block_pool.hpp"

namespace gufo::hip {

// Logical page table for one session. Allocation of the HIP table and its
// pinned upload storage follows the session's allocation/placement policy.
class KvBlockSession {
public:
  static constexpr std::uint32_t kUnmappedKvBlock = ~std::uint32_t{0};
  std::span<const std::uint32_t> GetKvBlocks() const noexcept {
    return kv_blocks_;
  }
  std::size_t MappedKvBlocks() const noexcept { return kv_blocks_.size(); }

  void EnsureKvRows(std::uint32_t end);
  void TrimKvRows(std::uint32_t end);
  // Restore reserves logical entries first. Retained blocks can be mapped
  // directly. A copied block is allocated before its rows are transferred.
  // Execution resumes after every entry is mapped and the table uploaded.
  void PrepareKvRestoreRows(std::uint32_t end);
  void EnsureKvRestoreBlock(std::uint32_t logical);
  void MapKvBlock(std::uint32_t logical, std::uint32_t physical);
  void UploadKvTable();
  void UnshareKvRows(std::uint32_t first, std::uint32_t end);

  std::uint32_t ReleaseKvReservation() noexcept {
    const auto unused = kv_reservation_.blocks();
    kv_reservation_.Reset();
    return unused;
  }

protected:
  KvBlockSession() = default;
  KvBlockSession(std::uint32_t context, bool shared)
      : max_context_(context), kv_shared_(shared) {}
  ~KvBlockSession() = default;

  void MoveMappingFrom(KvBlockSession& other) noexcept {
    *this = std::move(other);
    other = KvBlockSession{};
  }
  KvBlockSession(KvBlockSession&&) = default;
  KvBlockSession& operator=(KvBlockSession&&) = default;

  // Release the mapped tail. The caller then drops its logical entries.
  void ReleaseMappedKvBlocks(std::size_t first = 0) noexcept;
  void RecoverTable();

  std::uint32_t max_context_{}, kv_padding_rows_{};
  bool kv_shared_{};
  std::shared_ptr<KvBlockPool> kv_pool_;
  KvBlockReservation kv_reservation_;
  std::vector<std::uint32_t> kv_blocks_;
  std::size_t kv_unmapped_blocks_{};
  std::uint32_t* kv_table_host_{};
  std::uint32_t* kv_table_{};
  hipStream_t kv_stream_{};

private:
  std::size_t Blocks(std::uint32_t rows) const;
  void Trim(std::size_t count);
  // An interrupted append/COW keeps its newly allocated blocks until the old
  // mapping is visible again. Retry and destruction can then return them.
  std::vector<std::uint32_t> pending_blocks_;
};

}  // namespace gufo::hip
