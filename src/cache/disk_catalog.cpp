#include "src/cache/disk_catalog.hpp"

#include <map>
#include <stdexcept>

namespace gufo::cache {
namespace {
template<class Visit>
void Dependencies(const DiskManifest& manifest, Visit visit) {
  for (const auto& component : manifest.components) {
    for (const auto& payload : component.chunks)
      visit(false, payload.file);
    for (const auto& payload : {component.tail, component.private_state})
      if (payload)
        visit(true, payload->file);
  }
}
// The store's availability record is private; this bounds its charge.
constexpr std::size_t kAvailabilityBytes = 128;
// RAM the store holds per durable entry: the decoded manifest, its pin and
// availability, and one description (an estimate for the allowance; the
// ledger charges the exact bytes).
std::size_t StoreBytes(const DiskManifest& manifest) {
  std::size_t bytes = manifest.input.size() +
                      manifest.tokens.size() * sizeof(Token) +
                      manifest.components.size() * sizeof(DiskComponent) +
                      sizeof(ResourceCharge) + kAvailabilityBytes +
                      sizeof(DiskDescription) + 64;
  for (const auto& component : manifest.components)
    bytes += component.chunks.size() * sizeof(DiskPayload);
  return bytes;
}
}  // namespace
struct DiskCatalog::Impl {
  using Key = std::pair<bool, DiskFileId>;
  struct Record {
    ResourceCharge metadata;
    std::shared_ptr<const DiskDescription> description;
    std::uint64_t used{};
    bool invalid{};
    // MetadataBytes share: store terms and this record's admission.
    std::size_t footprint{};
  };
  struct Bucket {
    ResourceCharge metadata;
    std::map<std::uint64_t, ResourceCharge> checkpoints;
  };
  ResourceLedger* ledger;
  DiskStore* store;
  PrefixIndex* index;
  ResourceCharge metadata;
  std::map<std::uint64_t, Record> records;
  std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> lru;
  std::map<Key, Bucket> reverse;
  std::uint64_t clock{};
  // Records count their fixed terms; buckets and references are counted
  // only where AddDependency and RemoveDependency charge and release them.
  std::size_t metadata_bytes{}, metadata_allowance;
  bool loading{true};
  static constexpr std::size_t kRecordBytes =
      sizeof(decltype(records)::value_type) +
      sizeof(decltype(lru)::value_type) + 128;
  static constexpr std::size_t kBucketBytes =
      sizeof(decltype(reverse)::value_type) + 64;
  static constexpr std::size_t kReferenceBytes =
      sizeof(decltype(Bucket::checkpoints)::value_type) + 64;
  Impl(ResourceLedger& resources, DiskStore& disk, PrefixIndex& prefixes,
       ResourceReservation reservation, std::size_t allowance)
      : ledger(&resources),
        store(&disk),
        index(&prefixes),
        metadata(reservation.Convert()),
        metadata_allowance(allowance) {}
  ~Impl() {
    while (!records.empty())
      Erase(records.begin());
  }
  std::uint64_t Tick() {
    if (clock == UINT64_MAX)
      throw std::overflow_error("disk LRU clock exhausted");
    return ++clock;
  }
  void AddDependency(Key key, std::uint64_t id) {
    auto bucket = reverse.find(key);
    if (bucket == reverse.end()) {
      auto admission =
          ledger->Reserve(ResourceCategory::kMetadata, kBucketBytes);
      bucket = reverse.emplace(key, Bucket{}).first;
      try {
        bucket->second.metadata = admission.Convert();
      } catch (...) {
        reverse.erase(bucket);
        throw;
      }
      metadata_bytes += kBucketBytes;
    }
    auto& references = bucket->second.checkpoints;
    if (references.contains(id))
      return;
    // A bucket left empty by a failure here is released by the caller's
    // Erase, which RemoveDependency handles for a missing reference.
    auto admission =
        ledger->Reserve(ResourceCategory::kMetadata, kReferenceBytes);
    auto reference = references.emplace(id, ResourceCharge{}).first;
    try {
      reference->second = admission.Convert();
    } catch (...) {
      references.erase(reference);
      throw;
    }
    metadata_bytes += kReferenceBytes;
  }
  void RemoveDependency(Key key, std::uint64_t id) {
    auto bucket = reverse.find(key);
    if (bucket == reverse.end())
      return;
    auto& references = bucket->second.checkpoints;
    if (auto it = references.find(id); it != references.end()) {
      auto charge = std::move(it->second);
      auto node = references.extract(it);
      metadata_bytes -= kReferenceBytes;
    }
    if (references.empty()) {
      auto charge = std::move(bucket->second.metadata);
      auto node = reverse.extract(bucket);
      metadata_bytes -= kBucketBytes;
    }
  }
  void Erase(decltype(records)::iterator it) {
    const auto id = it->first;
    Dependencies(it->second.description->Manifest(), [&](bool priv, auto file) {
      RemoveDependency({priv, file}, id);
    });
    lru.erase({it->second.used, id});
    metadata_bytes -= it->second.footprint;
    auto charge = std::move(it->second.metadata);
    auto node = records.extract(it);
  }
  bool Over() const { return metadata_bytes > metadata_allowance; }
  bool AboveTarget() const {
    return metadata_bytes > metadata_allowance - metadata_allowance / 8;
  }
};
DiskCatalog::DiskCatalog(ResourceLedger& ledger, DiskStore& store,
                         PrefixIndex& index,
                         std::size_t metadata_allowance_bytes)
    : impl_(std::make_unique<Impl>(
          ledger, store, index,
          ledger.Reserve(ResourceCategory::kMetadata, sizeof(Impl)),
          metadata_allowance_bytes)) {
  for (const auto& entry : store.Entries())
    if (entry.Durable())
      Track(entry.Manifest().checkpoint);
  impl_->loading = false;
}
DiskCatalog::~DiskCatalog() = default;
void DiskCatalog::Track(CheckpointId id) {
  auto description = impl_->store->Describe(id);
  if (!description)
    throw std::invalid_argument("cannot track missing disk checkpoint");
  auto existing = impl_->records.find(id.value);
  if (existing != impl_->records.end()) {
    if (existing->second.description->Epoch() == description->Epoch())
      return;
    impl_->index->RemoveDurable(
        *existing->second.description,
        existing->second.invalid ||
            existing->second.description->Quarantined());
    impl_->Erase(existing);
  }
  const auto used = impl_->loading ? 0 : impl_->Tick();
  auto admission =
      impl_->ledger->Reserve(ResourceCategory::kMetadata, Impl::kRecordBytes);
  auto record =
      impl_->records
          .emplace(id.value,
                   Impl::Record{{}, std::move(description), used, false})
          .first;
  record->second.footprint =
      StoreBytes(record->second.description->Manifest()) + Impl::kRecordBytes;
  impl_->metadata_bytes += record->second.footprint;
  try {
    impl_->lru.emplace(std::make_pair(used, id.value), id.value);
    Dependencies(record->second.description->Manifest(),
                 [&](bool priv, auto file) {
                   impl_->AddDependency({priv, file}, id.value);
                 });
    record->second.metadata = admission.Convert();
  } catch (...) {
    impl_->Erase(record);
    throw;
  }
}
std::shared_ptr<const DiskDescription> DiskCatalog::Find(
    CheckpointId id) const {
  auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || it->second.invalid ||
      !it->second.description->Pin())
    return {};
  return it->second.description;
}
std::uint64_t DiskCatalog::LastUsed(CheckpointId id) const {
  const auto it = impl_->records.find(id.value);
  return it == impl_->records.end() ? 0 : it->second.used;
}
void DiskCatalog::Touch(CheckpointId id) {
  auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || it->second.invalid)
    return;
  const auto used = impl_->Tick();
  auto node = impl_->lru.extract({it->second.used, id.value});
  node.key() = {used, id.value};
  it->second.used = used;
  impl_->lru.insert(std::move(node));
}
bool DiskCatalog::EvictOne(std::shared_ptr<const DiskDescription>* evicted,
                           DiskRetirement* deferred) {
  Reconcile();
  for (auto it = impl_->lru.begin(); it != impl_->lru.end();) {
    auto record = impl_->records.find(it->second);
    ++it;
    const auto& description = *record->second.description;
    auto result = impl_->store->TryRetire(description.Manifest().checkpoint,
                                          description.Epoch(), deferred);
    if (result == DiskRetireResult::kBusy)
      return false;
    if (result == DiskRetireResult::kPinned)
      continue;
    impl_->index->RemoveDurable(description);
    auto retired = record->second.description;
    impl_->Erase(record);
    if (result == DiskRetireResult::kRetired) {
      if (evicted)
        *evicted = std::move(retired);
      return true;
    }
  }
  return false;
}
DiskRetireResult DiskCatalog::Retire(
    CheckpointId id, std::shared_ptr<const DiskDescription>* retired,
    DiskRetirement* deferred) {
  auto record = impl_->records.find(id.value);
  if (record == impl_->records.end())
    return DiskRetireResult::kMissing;
  const auto& description = *record->second.description;
  const auto result = impl_->store->TryRetire(description.Manifest().checkpoint,
                                              description.Epoch(), deferred);
  if (result == DiskRetireResult::kBusy || result == DiskRetireResult::kPinned)
    return result;
  impl_->index->RemoveDurable(description);
  auto erased = record->second.description;
  impl_->Erase(record);
  if (result == DiskRetireResult::kRetired && retired)
    *retired = std::move(erased);
  return result;
}
void DiskCatalog::Invalidate(bool private_file, DiskFileId file) {
  impl_->store->InvalidateDependency(private_file, file);
  auto it = impl_->reverse.find({private_file, file});
  if (it == impl_->reverse.end())
    return;
  for (const auto& [id, charge] : it->second.checkpoints) {
    (void)charge;
    auto& record = impl_->records.at(id);
    record.invalid = true;
    const auto& description = *record.description;
    impl_->store->Invalidate(description.Manifest().checkpoint,
                             description.Epoch());
    impl_->index->RemoveDurable(description, true);
  }
}
void DiskCatalog::Reconcile() {
  for (auto& [id, record] : impl_->records) {
    (void)id;
    if (!record.invalid && record.description->Quarantined()) {
      record.invalid = true;
      impl_->index->RemoveDurable(*record.description, true);
    }
  }
}
std::size_t DiskCatalog::ReclaimInvalid() {
  Reconcile();
  std::size_t retired{};
  for (auto it = impl_->records.begin(); it != impl_->records.end();) {
    auto current = it++;
    if (!current->second.invalid)
      continue;
    const auto& description = *current->second.description;
    auto result = impl_->store->TryRetire(description.Manifest().checkpoint,
                                          description.Epoch());
    if (result == DiskRetireResult::kBusy)
      break;
    if (result == DiskRetireResult::kPinned)
      continue;
    retired += result == DiskRetireResult::kRetired;
    impl_->Erase(current);
  }
  return retired;
}
std::size_t DiskCatalog::FitMetadata(const DiskEvictionVisitor& retired) {
  if (!impl_->Over())
    return 0;
  std::size_t count{};
  while (impl_->AboveTarget()) {
    std::shared_ptr<const DiskDescription> evicted;
    if (!EvictOne(&evicted))
      break;
    ++count;
    if (retired && evicted)
      retired(evicted);
  }
  return count;
}
bool DiskCatalog::OverMetadataAllowance() const {
  return impl_->Over();
}
bool DiskCatalog::AboveMetadataTarget() const {
  return impl_->AboveTarget();
}
std::size_t DiskCatalog::MetadataBytes() const {
  return impl_->metadata_bytes;
}
std::size_t DiskCatalog::MetadataAllowance() const {
  return impl_->metadata_allowance;
}
std::size_t DiskCatalog::Size() const {
  return impl_->records.size();
}
}  // namespace gufo::cache
