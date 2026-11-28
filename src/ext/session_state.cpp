// Host logic of session state memory (session_state.hpp). HIP-free: the
// device calls are PageBackend's (session_state_hip.cpp on the GPU, a memfd
// backend in the CPU tests).
#include "src/ext/session_state.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace gufo::mem {
namespace {

void SetError(std::string* error, std::string why) {
  if (error)
    *error = std::move(why);
}

std::size_t RoundUpToPage(std::size_t bytes) {
  return (bytes + kPageBytes - 1) / kPageBytes * kPageBytes;
}

std::int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Freed park slots wait for a barrier before reuse; past this many, Reap()
// runs one.
constexpr std::size_t kDirtySlotLimit = 4096;
constexpr int kFlushAttempts = 3;

}  // namespace

// ---- host memory -----------------------------------------------------------

std::optional<HostMemory> SampleHostMemory() {
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo)
    return std::nullopt;
  std::optional<std::uint64_t> available, total;
  std::uint64_t cma = 0;
  for (std::string line; std::getline(meminfo, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == "MemAvailable:")
      available = kib * 1024;
    else if (key == "MemTotal:")
      total = kib * 1024;
    else if (key == "CmaFree:")
      cma = kib * 1024;
  }
  if (!available || !total)
    return std::nullopt;
  return HostMemory{.available = *available > cma ? *available - cma : 0,
                    .total = *total};
}

std::uint64_t HostFloorBytes(std::uint64_t total) noexcept {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  return std::clamp<std::uint64_t>(total / 16, 4 * kGiB, 8 * kGiB);
}

// ---- StatePages ------------------------------------------------------------

std::shared_ptr<StatePages> StatePages::Create(
    std::unique_ptr<PageBackend> backend, StatePagesOptions options) {
  if (!backend)
    throw std::invalid_argument("state pages need a backend");
  return std::shared_ptr<StatePages>(
      new StatePages(std::move(backend), std::move(options)));
}

StatePages::StatePages(std::unique_ptr<PageBackend> backend,
                       StatePagesOptions options)
    : backend_(std::move(backend)), options_(std::move(options)) {
  if (!options_.host)
    options_.host = [] { return SampleHostMemory(); };
  options_.park_slab_bytes =
      std::max(kPageBytes, RoundUpToPage(options_.park_slab_bytes));
  capacity_ = options_.capacity_pages;
}

StatePages::~StatePages() {
  // Every page holds this object, so none is left but the graveyard's.
  Reap();
  for (const auto& slab : slabs_)
    backend_->Unreserve(slab.base, slab.bytes);
}

void StatePages::SetCapacityPages(std::size_t pages) {
  const std::lock_guard lock(mutex_);
  capacity_ = pages;
}

StatePages::Counts StatePages::counts() const {
  const std::lock_guard lock(mutex_);
  Counts c = stats_;
  c.capacity_pages = capacity_;
  c.live_pages = live_;
  c.reserved_pages = reserved_;
  c.graveyard_pages = graveyard_.size();
  c.floor_bytes = host_floor_;
  return c;
}

std::uint64_t StatePages::HostRoomBytes() {
  const auto now = NowNs();
  if (host_sampled_ns_ == 0 ||
      now - host_sampled_ns_ >= options_.host_sample_ns) {
    host_ = options_.host();
    host_sampled_ns_ = now;
    created_since_sample_ = 0;
    if (host_)
      host_floor_ = options_.floor_bytes ? options_.floor_bytes
                                         : HostFloorBytes(host_->total);
  }
  if (!host_)
    return static_cast<std::uint64_t>(-1);
  const std::uint64_t used =
      host_floor_ + std::uint64_t{created_since_sample_} * kPageBytes;
  return host_->available > used ? host_->available - used : 0;
}

std::size_t StatePages::AvailableLocked() {
  const std::size_t ledger =
      capacity_ > live_ + reserved_ ? capacity_ - live_ - reserved_ : 0;
  const std::uint64_t room = HostRoomBytes() / kPageBytes;
  const std::uint64_t host = room > reserved_ ? room - reserved_ : 0;
  return static_cast<std::size_t>(std::min<std::uint64_t>(ledger, host));
}

std::size_t StatePages::AvailablePages() {
  const std::lock_guard lock(mutex_);
  return AvailableLocked();
}

bool StatePages::Reserve(std::atomic<std::size_t>& account, std::size_t pages) {
  if (pages == 0)
    return true;
  const std::lock_guard lock(mutex_);
  if (AvailableLocked() < pages)
    return false;
  reserved_ += pages;
  account.fetch_add(pages, std::memory_order_acq_rel);
  return true;
}

void StatePages::Unreserve(std::atomic<std::size_t>& account,
                           std::size_t pages) noexcept {
  const std::lock_guard lock(mutex_);
  const std::size_t n = std::min(pages, account.load());
  account.fetch_sub(n, std::memory_order_acq_rel);
  reserved_ -= std::min(n, reserved_);
}

std::uint64_t StatePages::Stamp() noexcept {
  return sequence_.fetch_add(1, std::memory_order_acq_rel) + 1;
}

bool StatePages::Clean(std::uint64_t stamp) const noexcept {
  return stamp == 0 || stamp <= settled_.load(std::memory_order_acquire);
}

void StatePages::NoteUnreserved() noexcept {
  const std::lock_guard lock(mutex_);
  unreserved_ = Stamp();
}

std::uint64_t StatePages::ReserveStamp() const noexcept {
  const std::lock_guard lock(mutex_);
  return Clean(unreserved_) ? 0 : unreserved_;
}

void StatePages::CountCow() noexcept {
  const std::lock_guard lock(mutex_);
  ++stats_.cows;
}

void StatePages::CountSwap(bool kept) noexcept {
  const std::lock_guard lock(mutex_);
  ++(kept ? stats_.kept : stats_.swaps);
}

void StatePages::NoteRemap() noexcept {
  const std::uint64_t stamp = Stamp();
  std::uint64_t last = last_remap_.load(std::memory_order_acquire);
  while (last < stamp && !last_remap_.compare_exchange_weak(
                             last, stamp, std::memory_order_acq_rel))
    ;
}

bool StatePages::Settle(std::string* error) {
  const std::lock_guard serial(settle_mutex_);
  const auto started = std::chrono::steady_clock::now();
  // Everything stamped (unmapped, or mapped at a dirty address) before this
  // point is covered once the flush succeeds; pending stays set until then.
  const std::uint64_t start = Stamp();
  backend_->Drain();
  bool flushed = false;
  for (int attempt = 0; attempt < kFlushAttempts && !flushed; ++attempt) {
    if (attempt)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    flushed = backend_->FlushTranslations();
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  const std::lock_guard lock(mutex_);
  stats_.settle_ms += ms;
  if (!flushed) {
    ++stats_.settle_failures;
    SetError(error, "cannot flush device translations after a remap");
    return false;
  }
  ++stats_.settles;
  std::uint64_t settled = settled_.load(std::memory_order_acquire);
  while (settled < start && !settled_.compare_exchange_weak(
                                settled, start, std::memory_order_acq_rel))
    ;
  return true;
}

bool StatePages::SettleIfPending(std::string* error) {
  return !settle_pending() || Settle(error);
}

StatePages::Slot StatePages::TakeParkSlot(std::string* error) {
  for (auto it = free_slots_.begin(); it != free_slots_.end(); ++it) {
    if (Clean(it->stamp)) {
      const Slot slot = *it;
      *it = free_slots_.back();
      free_slots_.pop_back();
      return slot;
    }
  }
  if (slabs_.empty() || slab_next_ + kPageBytes > slabs_.back().bytes) {
    // Address space given back earlier may come back here: such slots wait
    // for a barrier before their first use (NewPage).
    const std::uint64_t stamp = Clean(unreserved_) ? 0 : unreserved_;
    void* base = backend_->Reserve(options_.park_slab_bytes, error);
    if (base == nullptr)
      return {};
    slabs_.push_back({base, options_.park_slab_bytes});
    slab_next_ = 0;
    slab_stamp_ = stamp;
  }
  Slot slot{static_cast<std::byte*>(slabs_.back().base) + slab_next_,
            slab_stamp_};
  slab_next_ += kPageBytes;
  return slot;
}

std::shared_ptr<Page> StatePages::NewPage(std::atomic<std::size_t>* reserved,
                                          std::string* error) {
  Slot slot;
  bool from_reservation = false;
  {
    const std::lock_guard lock(mutex_);
    const std::uint64_t room = HostRoomBytes();
    if (reserved != nullptr && reserved->load() > 0) {
      if (room < kPageBytes) {
        ++stats_.refused_floor;
        SetError(error, "host memory is at the state floor");
        return nullptr;
      }
      reserved->fetch_sub(1, std::memory_order_acq_rel);
      reserved_ -= std::min<std::size_t>(1, reserved_);
      from_reservation = true;
    } else {
      if (live_ + reserved_ + 1 > capacity_) {
        ++stats_.refused_capacity;
        SetError(error, "state page capacity (" + std::to_string(capacity_) +
                            " pages) is taken");
        return nullptr;
      }
      if (room / kPageBytes < std::uint64_t{reserved_} + 1) {
        ++stats_.refused_floor;
        SetError(error, "host memory is at the state floor");
        return nullptr;
      }
    }
    slot = TakeParkSlot(error);
    if (slot.at == nullptr) {
      if (from_reservation) {
        reserved->fetch_add(1, std::memory_order_acq_rel);
        ++reserved_;
      }
      return nullptr;
    }
    ++live_;
    ++created_since_sample_;
  }
  const auto undo = [&] {
    const std::lock_guard lock(mutex_);
    --live_;
    free_slots_.push_back(slot);
    if (from_reservation) {
      reserved->fetch_add(1, std::memory_order_acq_rel);
      ++reserved_;
    }
  };
  const std::uint64_t handle = backend_->CreatePage(error);
  if (handle == 0) {
    undo();
    return nullptr;
  }
  if (!backend_->Map(slot.at, handle, error)) {
    // The backend may have mapped and unmapped it: dirty until a barrier.
    backend_->ReleasePage(handle);
    slot.stamp = Stamp();
    undo();
    return nullptr;
  }
  // A park slot given back before the last barrier still reaches its old
  // page; the clear below must not.
  if (!Clean(slot.stamp) && !Settle(error)) {
    backend_->Unmap(slot.at);
    backend_->ReleasePage(handle);
    slot.stamp = Stamp();
    undo();
    return nullptr;
  }
  // New pages hold whatever the driver left: tile reads masked past a
  // frontier must never meet NaN patterns, so clear before anyone maps it
  // (upstream #1311: the clear has finished when this returns).
  if (!backend_->Clear(slot.at, kPageBytes)) {
    SetError(error, "cannot clear a state page");
    backend_->Unmap(slot.at);
    backend_->ReleasePage(handle);
    slot.stamp = Stamp();
    undo();
    return nullptr;
  }
  std::shared_ptr<Page> page(
      new Page(shared_from_this(), handle, static_cast<std::byte*>(slot.at)));
  const std::lock_guard lock(mutex_);
  parked_[reinterpret_cast<std::uintptr_t>(slot.at)] = page;
  ++stats_.created;
  return page;
}

void StatePages::Bury(void* park, std::uint64_t handle) noexcept {
  const std::lock_guard lock(mutex_);
  parked_.erase(reinterpret_cast<std::uintptr_t>(park));
  graveyard_.push_back({park, handle});
}

void StatePages::Reap() noexcept {
  std::vector<Grave> graves;
  {
    const std::lock_guard lock(mutex_);
    if (graveyard_.empty())
      return;
    graves.swap(graveyard_);
  }
  // Unmapping beside running kernels waits for every queue of the device
  // (seconds per page): drain first.
  backend_->Drain();
  for (const auto& g : graves) {
    backend_->Unmap(g.park);
    backend_->ReleasePage(g.handle);
  }
  bool dirty_limit = false;
  {
    const std::lock_guard lock(mutex_);
    for (const auto& g : graves) {
      free_slots_.push_back({g.park, Stamp()});
      --live_;
      ++stats_.released;
    }
    std::size_t dirty = 0;
    for (const auto& slot : free_slots_)
      dirty += Clean(slot.stamp) ? 0 : 1;
    dirty_limit = dirty > kDirtySlotLimit;
  }
  // Freed park slots are reused only once clean: past a limit, make them so.
  if (dirty_limit)
    (void)Settle();
}

StatePages::Found StatePages::FindPark(const void* address) const {
  const auto at = reinterpret_cast<std::uintptr_t>(address);
  const std::lock_guard lock(mutex_);
  auto it = parked_.upper_bound(at);
  if (it == parked_.begin())
    return {};
  --it;
  if (at - it->first >= kPageBytes)
    return {};
  return {it->second.lock(), at - it->first};
}

// ---- Page ------------------------------------------------------------------

struct Page::Retention {
  explicit Retention(std::shared_ptr<Page> p) : page(std::move(p)) {}
  ~Retention() {
    const std::lock_guard lock(page->mutex_);
    if (--page->retains_ == 0)
      page->retained_end_ = 0;
  }
  Retention(const Retention&) = delete;
  Retention& operator=(const Retention&) = delete;
  std::shared_ptr<Page> page;
};

Page::~Page() {
  // Unmapping may wait for the device: the model thread does it (Reap).
  owner_->Bury(park_, handle_);
}

int Page::retains() const noexcept {
  const std::lock_guard lock(mutex_);
  return retains_;
}

std::size_t Page::retained_end() const noexcept {
  const std::lock_guard lock(mutex_);
  return retained_end_;
}

// ---- Region ----------------------------------------------------------------

Region::Region(std::shared_ptr<StatePages> pages, void* base, std::size_t bytes,
               const RegionShape& shape, bool demand,
               std::shared_ptr<std::atomic<std::size_t>> reserved)
    : pages_(std::move(pages)),
      base_(base),
      bytes_(bytes),
      shape_(shape),
      demand_(demand),
      page_rows_(demand ? kPageBytes / shape.row_bytes : shape.rows),
      reserved_(std::move(reserved)) {
  if (demand_) {
    const std::size_t n = (shape_.rows + page_rows_ - 1) / page_rows_;
    table_.resize(n);
    // Address space given back since the last barrier may be this range.
    stamps_.assign(n, pages_->ReserveStamp());
  }
}

Region::~Region() {
  if (!demand_) {
    pages_->backend().FreeAllocation(base_, bytes_);
    return;
  }
  {
    const std::lock_guard lock(mutex_);
    stage_.clear();
    if (std::ranges::any_of(table_, [](const auto& p) { return bool(p); }))
      pages_->backend().Drain();
    for (std::size_t i = 0; i < table_.size(); ++i)
      if (table_[i])
        Drop(i);
  }
  pages_->backend().Unreserve(base_, RoundUpToPage(bytes_));
  if (used_)
    pages_->NoteUnreserved();
}

std::size_t Region::backed_rows() const {
  if (!demand_)
    return shape_.rows;
  const std::lock_guard lock(mutex_);
  std::size_t n = 0;
  while (n < table_.size() && table_[n])
    ++n;
  return std::min(shape_.rows, n * page_rows_);
}

std::size_t Region::mapped_pages() const {
  if (!demand_)
    return 0;
  const std::lock_guard lock(mutex_);
  return static_cast<std::size_t>(
      std::ranges::count_if(table_, [](const auto& p) { return bool(p); }));
}

bool Region::Place(std::size_t i, std::shared_ptr<Page> page,
                   std::string* error) {
  std::shared_ptr<Page> old = table_[i];
  if (old)
    Drop(i);
  if (!pages_->backend().Map(At(i), page->handle_, error)) {
    // Keep the rows the session had: put the old page back (its address is
    // dirty now, so the barrier runs before the next use).
    if (old && pages_->backend().Map(At(i), old->handle_, nullptr)) {
      old->maps_.fetch_add(1, std::memory_order_acq_rel);
      table_[i] = std::move(old);
      pages_->NoteRemap();
    }
    return false;
  }
  used_ = true;
  page->maps_.fetch_add(1, std::memory_order_acq_rel);
  if (!pages_->Clean(stamps_[i]))
    pages_->NoteRemap();
  table_[i] = std::move(page);
  return true;
}

void Region::Drop(std::size_t i) noexcept {
  pages_->backend().Unmap(At(i));
  stamps_[i] = pages_->Stamp();
  table_[i]->maps_.fetch_sub(1, std::memory_order_acq_rel);
  table_[i].reset();
}

bool Region::Ensure(std::size_t rows, std::string* error) {
  if (!demand_)
    return true;
  rows = std::min(rows, shape_.rows);
  const std::size_t n = (rows + page_rows_ - 1) / page_rows_;
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < n; ++i) {
    if (table_[i])
      continue;
    auto page = pages_->NewPage(reserved_.get(), error);
    if (!page || !Place(i, std::move(page), error))
      return false;
  }
  return true;
}

bool Region::PrepareWrite(std::size_t first, std::size_t end, std::size_t kept,
                          std::string* error) {
  if (!demand_ || first >= end)
    return true;
  end = std::min(end, shape_.rows);
  const std::size_t row = shape_.row_bytes;
  const std::lock_guard lock(mutex_);
  bool drained = false;
  for (std::size_t i = first / page_rows_;
       i < table_.size() && i * page_rows_ < end; ++i) {
    const auto& p = table_[i];
    if (!p)
      continue;
    const std::size_t page_first = i * page_rows_;
    const std::size_t at = (std::max(first, page_first) - page_first) * row;
    if (p->maps() <= 1 && (p->retains() == 0 || at >= p->retained_end()))
      continue;
    auto copy = pages_->NewPage(reserved_.get(), error);
    if (!copy)
      return false;
    // Earlier launches may still write the kept rows: wait before copying.
    if (!drained) {
      pages_->backend().Drain();
      drained = true;
    }
    const std::size_t keep_end = std::min(kept, page_first + page_rows_);
    if (keep_end > page_first &&
        !pages_->backend().CopyToDevice(copy->park(), p->park(),
                                        (keep_end - page_first) * row)) {
      SetError(error, "cannot copy a shared state page");
      return false;
    }
    if (!Place(i, std::move(copy), error))
      return false;
    pages_->CountCow();
  }
  return true;
}

std::vector<bool> Region::Restore(
    std::span<const std::shared_ptr<SharedPage>> plan, std::size_t) const {
  return std::vector<bool>(plan.size(), false);
}

bool Region::SettleRemaps(std::string* error) const {
  return pages_->SettleIfPending(error);
}

bool Region::ReadRows(std::size_t first, std::size_t end,
                      std::byte* destination, std::string* error) const {
  if (first >= end)
    return true;
  if (end > shape_.rows) {
    SetError(error, "state rows beyond the region");
    return false;
  }
  const std::size_t row = shape_.row_bytes;
  if (!demand_) {
    if (!pages_->backend().CopyToHost(
            destination, static_cast<const std::byte*>(base_) + first * row,
            (end - first) * row)) {
      SetError(error, "cannot copy state rows out");
      return false;
    }
    return true;
  }
  const std::lock_guard lock(mutex_);
  for (std::size_t r = first; r < end;) {
    const std::size_t i = r / page_rows_;
    const std::size_t stop = std::min(end, (i + 1) * page_rows_);
    const std::size_t n = (stop - r) * row;
    if (!table_[i]) {
      std::fill_n(destination, n, std::byte{0});
    } else if (!pages_->backend().CopyToHost(
                   destination, table_[i]->park() + (r - i * page_rows_) * row,
                   n)) {
      SetError(error, "cannot copy state rows out");
      return false;
    }
    destination += n;
    r = stop;
  }
  return true;
}

Region::Retained Region::Retain(std::size_t first, std::size_t end) {
  if (!demand_ || first >= end || end > shape_.rows)
    return {};
  const std::size_t i = first / page_rows_;
  if ((end - 1) / page_rows_ != i)
    return {};
  const std::lock_guard lock(mutex_);
  const auto& page = table_[i];
  if (!page)
    return {};
  const std::size_t row = shape_.row_bytes;
  const std::size_t page_first = i * page_rows_;
  auto retention = std::make_shared<Page::Retention>(page);
  {
    const std::lock_guard page_lock(page->mutex_);
    ++page->retains_;
    page->retained_end_ =
        std::max(page->retained_end_, (end - page_first) * row);
  }
  const std::byte* bytes = page->park() + (first - page_first) * row;
  return {std::shared_ptr<const void>(std::move(retention), bytes),
          (end - first) * row};
}

void Region::BeginLoad(std::size_t rows) {
  const std::lock_guard lock(mutex_);
  stage_.clear();
  load_rows_ = std::min(rows, shape_.rows);
  loading_ = true;
}

bool Region::Load(std::size_t first, std::size_t end, const std::byte* source,
                  std::string* error) {
  if (first >= end)
    return true;
  if (end > shape_.rows) {
    SetError(error, "state rows beyond the region");
    return false;
  }
  const std::size_t row = shape_.row_bytes;
  if (!demand_) {
    if (!pages_->backend().CopyToDevice(
            static_cast<std::byte*>(base_) + first * row, source,
            (end - first) * row)) {
      SetError(error, "cannot copy state rows in");
      return false;
    }
    return true;
  }
  const std::lock_guard lock(mutex_);
  if (!loading_) {
    SetError(error, "state rows loaded outside a restore");
    return false;
  }
  for (std::size_t r = first; r < end;) {
    const std::size_t i = r / page_rows_;
    const std::size_t stop = std::min(end, (i + 1) * page_rows_);
    const std::size_t at = (r - i * page_rows_) * row, n = (stop - r) * row;
    const std::byte* src = source + (r - first) * row;
    r = stop;
    auto& st = stage_[i];
    const auto found = pages_->FindPark(src);
    if (!st.own && found.page && found.offset == at &&
        (!st.base || st.base == found.page)) {
      // The rows are a page's, at their own place in it: the page itself can
      // take this index, nothing is copied.
      st.base = found.page;
      st.rows.emplace_back(at, at + n);
      continue;
    }
    if (!st.own) {
      // The session's own page when nobody else holds it, else a new one.
      const auto& current = table_[i];
      if (current && current != st.base && current->maps() == 1 &&
          current->retains() == 0)
        st.own = current;
      else if (!(st.own = pages_->NewPage(reserved_.get(), error)))
        return false;
      if (st.base && st.base != st.own)
        for (const auto& [a, b] : st.rows)
          if (!pages_->backend().CopyToDevice(st.own->park() + a,
                                              st.base->park() + a, b - a)) {
            SetError(error, "cannot copy state rows in");
            return false;
          }
      st.base.reset();
      st.rows.clear();
    }
    if (found.page == st.own && found.offset == at)
      continue;
    if (!pages_->backend().CopyToDevice(st.own->park() + at, src, n)) {
      SetError(error, "cannot copy state rows in");
      return false;
    }
  }
  return true;
}

bool Region::FinishLoad(std::string* error) {
  if (!demand_)
    return true;
  const std::lock_guard lock(mutex_);
  if (!loading_)
    return true;
  const std::size_t need = (load_rows_ + page_rows_ - 1) / page_rows_;
  bool drained = false;
  const auto drain = [&] {
    if (!drained)
      pages_->backend().Drain();
    drained = true;
  };
  bool ok = true;
  const bool partial = load_rows_ % page_rows_ != 0;
  for (auto& [i, st] : stage_) {
    if (i >= table_.size())
      continue;
    // The page the restore ends in is written next. Mapping another
    // session's live page there would make both copy it; take a copy of the
    // restored rows now instead.
    if (partial && i + 1 == need && !st.own && st.base &&
        (st.base != table_[i] || st.base->maps() > 1)) {
      if (!(st.own = pages_->NewPage(reserved_.get(), error))) {
        ok = false;
        break;
      }
      for (const auto& [a, b] : st.rows)
        if (!pages_->backend().CopyToDevice(st.own->park() + a,
                                            st.base->park() + a, b - a)) {
          SetError(error, "cannot copy state rows in");
          ok = false;
          break;
        }
      if (!ok)
        break;
    }
    auto page = st.own ? st.own : st.base;
    if (!page)
      continue;
    if (table_[i] == page) {
      pages_->CountSwap(true);
      continue;
    }
    if (table_[i])
      drain();
    if (!Place(i, std::move(page), error)) {
      ok = false;
      break;
    }
    pages_->CountSwap(false);
  }
  // Rows past the restore are another conversation's: drop them, so the
  // session never copies a page a checkpoint keeps when it grows again.
  bool dropped = false;
  for (std::size_t i = need; ok && i < table_.size(); ++i)
    if (table_[i]) {
      drain();
      Drop(i);
      dropped = true;
    }
  stage_.clear();
  loading_ = false;
  // One barrier now makes the dropped addresses clean, so growing into them
  // later needs none (else every growth step after a restore would run one).
  if (ok && dropped && !pages_->Settle(error))
    ok = false;
  return ok;
}

void Region::AbortLoad() noexcept {
  const std::lock_guard lock(mutex_);
  // A load may have written into the session's own page: its rows are
  // neither the old nor the restored state, so the page goes. That leaves a
  // hole below the frontier; a refused restore always resets the slot before
  // it runs again (Validate latches failure, Invalidate releases the rows).
  bool drained = false;
  for (auto& [i, st] : stage_)
    if (st.own && i < table_.size() && table_[i] == st.own) {
      if (!drained)
        pages_->backend().Drain();
      drained = true;
      Drop(i);
    }
  stage_.clear();
  loading_ = false;
}

void Region::Release() noexcept {
  if (!demand_)
    return;
  const std::lock_guard lock(mutex_);
  stage_.clear();
  loading_ = false;
  if (std::ranges::none_of(table_, [](const auto& p) { return bool(p); }))
    return;
  pages_->backend().Drain();
  for (std::size_t i = 0; i < table_.size(); ++i)
    if (table_[i])
      Drop(i);
  // Clean the addresses now (the device is drained): growing again after a
  // reset then needs no barrier per step.
  (void)pages_->Settle();
}

// ---- SessionState ----------------------------------------------------------

std::unique_ptr<SessionState> SessionState::Create(
    const StateDeclaration& declaration, std::shared_ptr<StatePages> pages,
    std::string* error) {
  if (!pages) {
    SetError(error, "session state needs state pages");
    return nullptr;
  }
  std::unique_ptr<SessionState> state(new SessionState());
  state->pages_ = pages;
  auto& backend = pages->backend();
  const auto& buffers = declaration.buffers();
  state->data_.reserve(buffers.size());
  state->regions_.reserve(buffers.size());
  for (StateBufferId id = 0; id < buffers.size(); ++id) {
    const StateBuffer& b = buffers[id];
    const std::size_t bytes = declaration.Bytes(id, StateBytes::kSize);
    const bool demand = b.kind == StateKind::kContext && pages->demand() &&
                        b.shape.segments == 1 &&
                        kPageBytes % b.shape.row_bytes == 0;
    void* data = demand ? backend.Reserve(RoundUpToPage(bytes), error)
                        : backend.AllocateZeroed(bytes, error);
    if (data == nullptr) {
      if (error && error->empty())
        *error = "cannot allocate " + std::to_string(bytes) +
                 " bytes of session state";
      return nullptr;
    }
    if (b.kind == StateKind::kFixed) {
      state->allocations_.push_back({data, bytes});
      state->regions_.push_back(nullptr);
    } else {
      state->regions_.push_back(std::shared_ptr<Region>(
          new Region(pages, data, bytes, b.shape, demand, state->reserved_)));
    }
    state->data_.push_back(data);
    if (!demand)
      state->allocated_bytes_ += bytes;
  }
  return state;
}

SessionState::~SessionState() {
  ReleaseReservation();
  regions_.clear();
  if (!allocations_.empty())
    pages_->backend().Drain();
  for (const auto& a : allocations_)
    pages_->backend().FreeAllocation(a.data, a.bytes);
}

std::size_t SessionState::mapped_pages() const {
  std::size_t n = 0;
  for (const auto& r : regions_)
    if (r)
      n += r->mapped_pages();
  return n;
}

bool SessionState::ReserveTo(std::size_t pages) {
  const std::size_t held = reserved_->load(std::memory_order_acquire);
  return pages <= held || pages_->Reserve(*reserved_, pages - held);
}

void SessionState::ReleaseReservation() noexcept {
  pages_->Unreserve(*reserved_, reserved_->load(std::memory_order_acquire));
}

}  // namespace gufo::mem
