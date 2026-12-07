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

std::size_t KvBlockSession::Blocks(std::uint32_t rows) const {
  return rows ? KvBlockGeometry::BlocksFor(std::size_t{rows} + kv_padding_rows_)
              : 0;
}

void KvBlockSession::RecoverTable() {
  if (pending_blocks_.empty())
    return;
  Check(hipStreamSynchronize(kv_stream_));
  if (!kv_blocks_.empty()) {
    // A masked lane may read past the frontier even during a partial restore.
    std::ranges::replace_copy(kv_blocks_, kv_table_host_, kUnmappedKvBlock, 0U);
    Check(hipMemcpyAsync(kv_table_, kv_table_host_,
                         kv_blocks_.size() * sizeof(*kv_table_),
                         hipMemcpyHostToDevice, kv_stream_));
    Check(hipStreamSynchronize(kv_stream_));
  }
  kv_pool_->Release(pending_blocks_, kv_reservation_);
  pending_blocks_.clear();
}

void KvBlockSession::EnsureKvRows(std::uint32_t rows) {
  if (!kv_shared_)
    return;
  if (rows > max_context_)
    throw std::length_error("KV rows exceed context");
  const auto count = Blocks(rows);
  if (kv_unmapped_blocks_)
    throw std::logic_error("KV restore has unmapped blocks");
  RecoverTable();
  const auto first = kv_blocks_.size();
  if (count <= first)
    return;
  kv_blocks_.reserve(count);
  pending_blocks_ = kv_pool_->Allocate(count - first, &kv_reservation_);
  std::ranges::copy(pending_blocks_, kv_table_host_ + first);
  Check(hipMemcpyAsync(kv_table_ + first, kv_table_host_ + first,
                       pending_blocks_.size() * sizeof(*kv_table_host_),
                       hipMemcpyHostToDevice, kv_stream_));
  kv_blocks_.insert(kv_blocks_.end(), pending_blocks_.begin(),
                    pending_blocks_.end());
  pending_blocks_.clear();
}
void KvBlockSession::ReleaseMappedKvBlocks(std::size_t first) noexcept {
  if (first == 0 && !pending_blocks_.empty()) {
    kv_pool_->Release(pending_blocks_);
    pending_blocks_.clear();
  }
  const auto tail = kv_blocks_.begin() + static_cast<std::ptrdiff_t>(first);
  const auto mapped_end = std::remove(tail, kv_blocks_.end(), kUnmappedKvBlock);
  kv_unmapped_blocks_ -= std::distance(mapped_end, kv_blocks_.end());
  kv_pool_->Release(std::span(tail, mapped_end));
}
void KvBlockSession::Trim(std::size_t count) {
  if (count < kv_blocks_.size()) {
    Check(hipStreamSynchronize(kv_stream_));
    ReleaseMappedKvBlocks(count);
    kv_blocks_.resize(count);
  }
}
void KvBlockSession::TrimKvRows(std::uint32_t rows) {
  if (kv_shared_) {
    RecoverTable();
    Trim(Blocks(rows));
  }
}
void KvBlockSession::PrepareKvRestoreRows(std::uint32_t rows) {
  if (!kv_shared_)
    return;
  if (rows > max_context_)
    throw std::length_error("KV rows exceed context");
  const auto count = Blocks(rows);
  RecoverTable();
  kv_blocks_.reserve(count);
  Trim(count);
  kv_unmapped_blocks_ += count - kv_blocks_.size();
  kv_blocks_.resize(count, kUnmappedKvBlock);
}
void KvBlockSession::EnsureKvRestoreBlock(std::uint32_t logical) {
  if (!kv_shared_)
    return;
  RecoverTable();
  auto& physical = kv_blocks_.at(logical);
  if (physical == kUnmappedKvBlock) {
    physical = kv_pool_->Allocate(1, &kv_reservation_).front();
    kv_table_host_[logical] = physical;
    --kv_unmapped_blocks_;
  }
}
void KvBlockSession::MapKvBlock(std::uint32_t logical, std::uint32_t physical) {
  if (!kv_shared_)
    return;
  RecoverTable();
  auto& entry = kv_blocks_.at(logical);
  if (entry == physical)
    return;
  kv_pool_->Retain(std::span(&physical, 1));
  const auto replaced = std::exchange(entry, physical);
  kv_table_host_[logical] = physical;
  if (replaced == kUnmappedKvBlock)
    --kv_unmapped_blocks_;
  else
    kv_pool_->Release(std::span(&replaced, 1), kv_reservation_);
}
void KvBlockSession::UploadKvTable() {
  if (!kv_shared_)
    return;
  if (kv_unmapped_blocks_)
    throw std::logic_error("KV restore has unmapped blocks");
  RecoverTable();
  if (!kv_blocks_.empty())
    Check(hipMemcpyAsync(kv_table_, kv_table_host_,
                         kv_blocks_.size() * sizeof(*kv_table_host_),
                         hipMemcpyHostToDevice, kv_stream_));
}
void KvBlockSession::UnshareKvRows(std::uint32_t first, std::uint32_t end) {
  if (!kv_shared_ || first >= end)
    return;
  RecoverTable();
  const auto& geometry = kv_pool_->geometry();
  const auto last = std::min<std::size_t>(hip::KvBlockGeometry::BlocksFor(end),
                                          kv_blocks_.size());
  for (std::size_t logical = first >> hip::kKvBlockShift; logical < last;
       ++logical) {
    const auto shared = kv_blocks_[logical];
    if (shared == kUnmappedKvBlock)
      throw std::logic_error("cannot write unmapped KV rows");
    if (kv_pool_->references(shared) < 2)
      continue;
    // Drain graph/table users before changing the pinned table. Copy every
    // plane before publishing the new physical block.
    Check(hipStreamSynchronize(kv_stream_));
    pending_blocks_ = kv_pool_->Allocate(1, &kv_reservation_);
    const auto copy = pending_blocks_.front();
    for (std::size_t plane = 0; plane < geometry.planes().size(); ++plane) {
      const auto pitch = geometry.layer_pitch(plane);
      const auto width = geometry.block_bytes(plane);
      auto* base = kv_pool_->plane_data(plane);
      Check(CopyDeviceRows(base + copy * width, pitch, base + shared * width,
                           pitch, width, geometry.planes()[plane].layers,
                           kv_stream_));
    }
    kv_table_host_[logical] = copy;
    Check(hipMemcpyAsync(kv_table_ + logical, kv_table_host_ + logical,
                         sizeof(*kv_table_host_), hipMemcpyHostToDevice,
                         kv_stream_));
    Check(hipStreamSynchronize(kv_stream_));
    kv_blocks_[logical] = copy;
    pending_blocks_.clear();
    kv_pool_->Release(std::span(&shared, 1));
  }
}

}  // namespace gufo::hip
