// The global K/V rows of a Session: backing them before writes, restoring
// them, retaining them for checkpoints and copying them for the cache, all
// through mem::Region (src/ext/session_state.hpp). Host code, shared by the
// engine and the CPU fake of the cache tests (tests/cache/fake_engine.cpp);
// the device calls are the regions' backend.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "src/ext/session_state.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {
Session::Session(std::size_t visits, std::size_t draft_layers)
    : slots_(visits), stream_regions_(2 * (visits + draft_layers)) {}

bool Engine::CanCaptureInPass(std::size_t start, std::size_t rows,
                              std::size_t boundary) const {
  if (boundary <= start || boundary - start >= rows)
    return false;
  const auto prefix = boundary - start;
  if (prefix % ubatch_ == 0)
    return true;
  const auto written =
      boundary + std::min(rows - prefix, ubatch_ - prefix % ubatch_);
  const auto oldest = WindowFirstRow(boundary) / kRowsPerChunk * kRowsPerChunk;
  return !IsKvarn(kv_) && core::plan::RingRetains(oldest, written, ring_rows());
}

const void* Session::SubmissionOwner() const {
  return state_ ? state_->pages().get() : nullptr;
}

namespace {

[[noreturn]] void Fail(const char* what, const std::string& error) {
  throw std::runtime_error(std::string("inkling2: state memory: ") + what +
                           ": " + error);
}

bool Contains(const std::vector<std::shared_ptr<mem::Region>>& regions,
              const std::shared_ptr<mem::Region>& region) {
  return std::find(regions.begin(), regions.end(), region) != regions.end();
}

std::uint32_t Position32(std::size_t position) {
  if (position > 0xFFFFFFFFU)
    throw std::invalid_argument("inkling2: KVarN position out of range");
  return static_cast<std::uint32_t>(position);
}

}  // namespace

void Session::EnsureRows(std::size_t end) {
  std::string error;
  for (const auto& region : regions_) {
    const bool record = Contains(kvarn_regions_, region);
    const std::size_t rows = record
                                 ? KvarnSubRowsFor(kvarn_, KvarnRecordRows(end))
                                 : end + kKvMarginRows;
    if (!region->Ensure(rows, &error))
      Fail("cannot back K/V rows", error);
  }
  if (state_ && !state_->pages()->SettleIfPending(&error))
    Fail("cannot settle K/V pages", error);
}

void Session::BackRows(std::size_t first, std::size_t end, bool prefill) {
  // KVarN: the pass must fit the shared
  // group rules; it quantizes the groups that complete inside it.
  KvarnWrites writes;
  if (IsKvarn(kv_)) {
    writes = PlanKvarnWrites(kvarn_tail_, Position32(first), Position32(end),
                             prefill);
    if (!writes.error.empty())
      throw std::runtime_error("inkling2: " + std::string(writes.error));
  }
  if (regions_.empty()) {
    if (IsKvarn(kv_))
      kvarn_tail_ = writes.tail;
    return;
  }
  auto& pages = *state_->pages();
  // Pages whose last checkpoint dropped are unmapped here, between launches.
  pages.Reap();
  std::string error;
  const bool kvarn = IsKvarn(kv_);
  const std::size_t record_first =
      kvarn ? KvarnRecordSubRow(kvarn_, writes.first_record) : 0;
  const std::size_t record_end =
      kvarn ? KvarnSubRowsFor(kvarn_, writes.end_record) : 0;
  for (const auto& region : regions_) {
    const bool record = Contains(kvarn_regions_, region);
    if (!region->Ensure(record ? record_end : end + kKvMarginRows, &error))
      Fail("cannot back K/V rows", error);
  }
  // Appends keep the rows before `first`; a page a checkpoint keeps rows of
  // is copied only where the write lands in those rows. One barrier for
  // every region. A KVarN pass writes only the record rows it quantizes.
  for (const auto& region : regions_) {
    const bool record = Contains(kvarn_regions_, region);
    if (record && writes.end_record <= writes.first_record)
      continue;
    const bool prepared = record
                              ? region->PrepareWrite(record_first, record_end,
                                                     record_first, &error)
                              : region->PrepareWrite(first, end, first, &error);
    if (!prepared)
      Fail("cannot prepare K/V rows", error);
  }
  if (!pages.SettleIfPending(&error))
    Fail("cannot settle K/V pages", error);
  if (IsKvarn(kv_))
    kvarn_tail_ = writes.tail;
}

void Session::PrepareRestore(std::size_t rows) {
  // Record regions count sub-rows: the restore keeps the records of every
  // complete group (kvarn_layout.hpp). A page that the last record fills is
  // whole (its unused tail is never written), so it is kept or mapped rather
  // than copied as the page the restore ends in.
  std::size_t record_sub_rows = 0;
  if (IsKvarn(kv_)) {
    const std::size_t records = KvarnRecordRows(rows);
    record_sub_rows = records % kvarn_.groups_per_page == 0
                          ? records / kvarn_.groups_per_page * kKvarnPageSubRows
                          : KvarnSubRowsFor(kvarn_, records);
  }
  for (const auto& region : regions_)
    region->BeginLoad(Contains(kvarn_regions_, region) ? record_sub_rows
                                                       : rows);
}

bool Session::FinishRestore(std::string* error) {
  for (const auto& region : regions_) {
    if (!region->FinishLoad(error)) {
      AbortRestore();
      return false;
    }
  }
  return !state_ || state_->pages()->SettleIfPending(error);
}

void Session::AbortRestore() noexcept {
  for (const auto& region : regions_)
    region->AbortLoad();
}

void Session::ReleaseRows() noexcept {
  for (const auto& region : regions_)
    region->Release();
  if (state_)
    state_->pages()->Reap();
  kvarn_tail_ = KvarnResetTail();
}

std::size_t Session::mapped_pages() const {
  return state_ ? state_->mapped_pages() : 0;
}

// ---- SessionStateAccess: global rows ---------------------------------------

mem::Region* SessionStateAccess::GlobalRegion(const Session& s,
                                              std::uint32_t visit, bool value) {
  const std::size_t i = std::size_t{visit} * 2 + (value ? 1 : 0);
  return i < s.stream_regions_.size() ? s.stream_regions_[i].get() : nullptr;
}

bool SessionStateAccess::DemandMapped(const Session& s) {
  return !s.regions_.empty() && s.regions_.front()->demand_mapped();
}

void SessionStateAccess::GlobalRowsOut(const Session& s, std::uint32_t visit,
                                       bool value, cache::Rows first,
                                       cache::Rows end, std::byte* dst) {
  const auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr)
    throw std::invalid_argument("inkling2: no global rows for the visit");
  std::string error;
  if (!region->ReadRows(first, end, dst, &error))
    Fail("rows out", error);
}

void SessionStateAccess::GlobalRowsIn(Session& s, std::uint32_t visit,
                                      bool value, cache::Rows first,
                                      cache::Rows end, const std::byte* src) {
  auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr)
    throw std::invalid_argument("inkling2: no global rows for the visit");
  std::string error;
  if (!region->Load(first, end, src, &error))
    Fail("rows in", error);
}

cache::Adapter::RetainedRows SessionStateAccess::RetainRows(Session& s,
                                                            std::uint32_t visit,
                                                            bool value,
                                                            cache::Rows first,
                                                            cache::Rows end) {
  auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr || end > s.position_)
    return {};
  auto retained = region->Retain(first, end);
  return {std::move(retained.owner), retained.bytes};
}

bool SessionStateAccess::FinishRestore(Session& s, std::string* error) {
  return s.FinishRestore(error);
}

void SessionStateAccess::AbortRestore(Session& s) noexcept {
  s.AbortRestore();
}

void SessionStateAccess::ReleaseRows(Session& s) noexcept {
  s.ReleaseRows();
}

// ---- SessionStateAccess: KVarN records
// ---------------------------------------

::gufo::hip::KvarnTail SessionStateAccess::KvarnTailOf(const Session& s) {
  return s.kvarn_tail_;
}

void SessionStateAccess::SetKvarnTail(Session& s,
                                      const ::gufo::hip::KvarnTail& tail) {
  s.kvarn_tail_ = tail;
}

namespace {

/// Calls `run(sub_first, sub_end, row_first, row_end)` for each page's run of
/// record rows in [first, end): the rows of one page are contiguous.
template<typename Run>
void ForEachRecordRun(const KvarnFormat& f, cache::Rows first, cache::Rows end,
                      Run&& run) {
  while (first < end) {
    const cache::Rows page_end = std::min<cache::Rows>(
        end, (first / f.groups_per_page + 1) * f.groups_per_page);
    run(KvarnRecordSubRow(f, first), KvarnSubRowsFor(f, page_end), first,
        page_end);
    first = page_end;
  }
}

}  // namespace

void SessionStateAccess::KvarnRecordsOut(const Session& s, std::uint32_t visit,
                                         cache::Rows first, cache::Rows end,
                                         std::byte* dst) {
  const auto* region = GlobalRegion(s, visit, false);
  if (region == nullptr || !IsKvarn(s.kv_))
    throw std::invalid_argument("inkling2: no KVarN records for the visit");
  std::string error;
  ForEachRecordRun(
      s.kvarn_, first, end,
      [&](std::size_t a, std::size_t b, cache::Rows r0, cache::Rows) {
        if (!region->ReadRows(a, b, dst + (r0 - first) * s.kvarn_.group_bytes,
                              &error))
          Fail("records out", error);
      });
}

void SessionStateAccess::KvarnRecordsIn(Session& s, std::uint32_t visit,
                                        cache::Rows first, cache::Rows end,
                                        const std::byte* src) {
  auto* region = GlobalRegion(s, visit, false);
  if (region == nullptr || !IsKvarn(s.kv_))
    throw std::invalid_argument("inkling2: no KVarN records for the visit");
  std::string error;
  ForEachRecordRun(
      s.kvarn_, first, end,
      [&](std::size_t a, std::size_t b, cache::Rows r0, cache::Rows) {
        if (!region->Load(a, b, src + (r0 - first) * s.kvarn_.group_bytes,
                          &error))
          Fail("records in", error);
      });
}

cache::Adapter::RetainedRows SessionStateAccess::KvarnRetainRecords(
    Session& s, std::uint32_t visit, cache::Rows first, cache::Rows end) {
  auto* region = GlobalRegion(s, visit, false);
  if (region == nullptr || !IsKvarn(s.kv_) || first >= end ||
      end > KvarnRecordRows(s.position_) ||
      first / s.kvarn_.groups_per_page != (end - 1) / s.kvarn_.groups_per_page)
    return {};
  auto retained = region->Retain(KvarnRecordSubRow(s.kvarn_, first),
                                 KvarnSubRowsFor(s.kvarn_, end));
  return {std::move(retained.owner), retained.bytes};
}

}  // namespace gufo::models::inkling2
