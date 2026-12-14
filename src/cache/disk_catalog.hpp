#ifndef GUFO_CACHE_DISK_CATALOG_HPP_
#define GUFO_CACHE_DISK_CATALOG_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "src/cache/prefix_index.hpp"

namespace gufo::cache {
// Receives each checkpoint the catalog retires to fit its metadata allowance.
using DiskEvictionVisitor =
    std::function<void(const std::shared_ptr<const DiskDescription>&)>;
// One global LRU catalog per store, including identities not currently loaded.
// Construct at quiescence after startup discovery; Track every successful new
// publication before exposing it through lookup. Operations are caller
// serialized. Store, index and ledger outlive the catalog. Touch records a
// successful use; startup ties and untouched publications use checkpoint ID.
//
// Metadata allowance (upstream #1471, adapted to this LRU): every disk
// checkpoint keeps its whole token list and chunk references in RAM, so one
// long conversation's checkpoints grow quadratically with its length. The
// catalog counts what the store and it hold per tracked checkpoint
// (MetadataBytes). Once that exceeds `metadata_allowance_bytes`
// (OverMetadataAllowance), the owner retires least recently used
// checkpoints with EvictOne, one per hold of its own lock (the disk work
// deferred past it), while
// AboveMetadataTarget (an eighth below the allowance), at most
// kMetadataEvictions per publication; Track itself never retires, so no
// unlink or directory sync runs inside it. SIZE_MAX (the default) is no
// allowance.
class DiskCatalog {
public:
  static constexpr std::size_t kMetadataEvictions = 16;
  DiskCatalog(ResourceLedger&, DiskStore&, PrefixIndex&,
              std::size_t metadata_allowance_bytes = SIZE_MAX);
  ~DiskCatalog();
  DiskCatalog(const DiskCatalog&) = delete;
  DiskCatalog& operator=(const DiskCatalog&) = delete;
  void Track(CheckpointId);
  [[nodiscard]] std::shared_ptr<const DiskDescription> Find(CheckpointId) const;
  void Touch(CheckpointId);
  // The LRU clock of checkpoint `id`'s last use (0: unused since startup or
  // not tracked).
  [[nodiscard]] std::uint64_t LastUsed(CheckpointId) const;
  // Evict oldest unpinned entry. Busy writers cause an immediate false result;
  // capacity is credited only after DiskStore's durable retirement succeeds.
  // `evicted`, when given, receives the retired entry's description.
  // With `deferred`, the victim leaves the catalog, index and store lookup
  // here and its unlinks and syncs wait in `*deferred` (DiskRetirement),
  // for the owner to finish after releasing its lock: lookups and captures
  // serialized by that lock never wait for retirement I/O.
  bool EvictOne(std::shared_ptr<const DiskDescription>* evicted = nullptr,
                DiskRetirement* deferred = nullptr);
  // Retires checkpoint `id` as EvictOne retires its victim: kRetired once
  // the store retired it durably (or detached it, with `deferred`),
  // kMissing when the catalog no longer holds it (it leaves lookup either
  // way), kPinned or kBusy when it stays.
  DiskRetireResult Retire(
      CheckpointId id,
      std::shared_ptr<const DiskDescription>* retired = nullptr,
      DiskRetirement* deferred = nullptr);
  // Reverse dependency quarantine is immediate, with no I/O-lock wait. Retire
  // quarantined manifests at a later idle boundary after reader pins settle.
  void Invalidate(bool private_file, DiskFileId);
  // Reconcile worker-discovered quarantine at a serialized caller boundary.
  // Lookup rejects quarantined descriptions immediately, even before this.
  void Reconcile();
  std::size_t ReclaimInvalid();
  // Startup, after orphan reclamation: when the recovered checkpoints are
  // over the allowance, retires least recently used (by creation) ones
  // until they are an eighth below it. Returns how many it retired. Throws
  // what retirement throws.
  std::size_t FitMetadata(const DiskEvictionVisitor& retired = {});
  [[nodiscard]] bool OverMetadataAllowance() const;
  [[nodiscard]] bool AboveMetadataTarget() const;
  [[nodiscard]] std::size_t MetadataBytes() const;
  [[nodiscard]] std::size_t MetadataAllowance() const;
  [[nodiscard]] std::size_t Size() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::cache
#endif
