// Session state memory for extensions: the memory of one session's declared
// state (state_declaration.hpp), demand-mapped where the device has virtual
// memory management.
//
// Ported in part from upstream Gufo #1251 (map session state on demand),
// #1308 (keep session pages for checkpoints, restore them by mapping) and
// #1311 (clear pages before publishing them), MIT, gufo-org/gufo 71440da3.
// What this fork takes, and what it leaves, is in
// plan/inkling2/I6A-DESIGN.md. In short:
//
// - Every kContext buffer of one segment is a Region: address space for its
//   whole size, backed by 2 MiB pages as rows are written (Ensure).
// - Every page is mapped twice from creation: at its park address (a slot
//   StatePages owns, never remapped while the page lives) and at the session
//   address while a session uses it. Copies for the cache, retained rows and
//   restore sources use park addresses only; only the model's kernels use
//   session addresses.
// - A checkpoint keeps a page (Retain), not a copy. A session writing rows a
//   checkpoint keeps, or a page another session maps, first takes a copy of
//   its own (PrepareWrite, copy-on-write).
// - A restore stages a page table (BeginLoad/Load/FinishLoad): pages whose
//   source is already the session's are kept, pages a checkpoint retains are
//   mapped, other pages get rows copied into a private page.
// - A remapped session address can keep reaching the old page until the
//   device's translations are flushed (upstream src/mem/remap_barrier.hpp,
//   measured on gfx1151): StatePages::Settle drains the device and flushes.
// - Pages are charged once to the StatePages ledger and refused below the
//   host floor; a page whose last owner drops off the model thread waits in a
//   graveyard until Reap() unmaps it on the model thread.
//
// Without virtual memory management (PageBackend::demand() false) every
// buffer is allocated whole, zeroed, as before: the region calls succeed at
// once and nothing is retained.
//
// HIP-free: the device backend is session_state_hip.cpp; the CPU tests use a
// memfd backend. Only extensions (Inkling 2 Mini) allocate through it;
// Flash-Next and Qwen3.8-27B keep their own state.
#ifndef GUFO_EXT_SESSION_STATE_HPP_
#define GUFO_EXT_SESSION_STATE_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/ext/state_declaration.hpp"

namespace gufo::mem {

/// Never constructed here: sessions charge the StatePages ledger instead.
class StateAccount;
/// Never constructed here: restore plans are staged by Region::Load.
class SharedPage;

/// Device memory for session state. All copies and clears are synchronous.
class PageBackend {
public:
  virtual ~PageBackend() = default;
  /// Whether pages can be mapped on demand (virtual memory management).
  [[nodiscard]] virtual bool demand() const noexcept = 0;
  /// A zeroed whole allocation (kFixed, kWhole, kContext without demand).
  [[nodiscard]] virtual void* AllocateZeroed(std::size_t bytes,
                                             std::string* error) = 0;
  virtual void FreeAllocation(void* data, std::size_t bytes) noexcept = 0;
  /// Address space of `bytes` (a multiple of kPageBytes), aligned to it.
  [[nodiscard]] virtual void* Reserve(std::size_t bytes,
                                      std::string* error) = 0;
  virtual void Unreserve(void* base, std::size_t bytes) noexcept = 0;
  /// One physical page of kPageBytes; 0 on failure.
  [[nodiscard]] virtual std::uint64_t CreatePage(std::string* error) = 0;
  virtual void ReleasePage(std::uint64_t page) noexcept = 0;
  /// Maps `page` at `at` (kPageBytes, read/write for the device).
  [[nodiscard]] virtual bool Map(void* at, std::uint64_t page,
                                 std::string* error) = 0;
  virtual void Unmap(void* at) noexcept = 0;
  [[nodiscard]] virtual bool Clear(void* at, std::size_t bytes) = 0;
  /// `source` may be host or device memory.
  [[nodiscard]] virtual bool CopyToDevice(void* destination, const void* source,
                                          std::size_t bytes) = 0;
  [[nodiscard]] virtual bool CopyToHost(void* destination, const void* source,
                                        std::size_t bytes) = 0;
  /// Waits for all device work of the process.
  virtual void Drain() noexcept = 0;
  /// Drops the translations the device cached for this process (false when
  /// it could not). Without one, the barrier relies on the drain alone.
  [[nodiscard]] virtual bool FlushTranslations() noexcept { return true; }
};

/// Host memory figures for the floor: MemAvailable less CmaFree, MemTotal.
struct HostMemory {
  std::uint64_t available{0};
  std::uint64_t total{0};
};
/// This host's figures from /proc/meminfo; nullopt where there is none (no
/// floor applies then).
[[nodiscard]] std::optional<HostMemory> SampleHostMemory();
/// The host floor new pages keep free: MemTotal / 16 within [4, 8] GiB
/// (upstream's background floor).
[[nodiscard]] std::uint64_t HostFloorBytes(std::uint64_t total) noexcept;

struct StatePagesOptions {
  /// Pages every session together may hold (live pages plus reservations).
  std::size_t capacity_pages{static_cast<std::size_t>(-1)};
  /// Host sampler; SampleHostMemory when empty.
  std::function<std::optional<HostMemory>()> host;
  /// Zero: HostFloorBytes of the sampled total.
  std::uint64_t floor_bytes{0};
  /// Park address space reserved at a time.
  std::size_t park_slab_bytes{std::size_t{1} << 30};
  /// The host is sampled at most this often (pages created since the last
  /// sample are subtracted from it).
  std::int64_t host_sample_ns{50'000'000};
};

class Page;
class Region;

/// The pages of every session of one model: the backend, the ledger, the
/// park, the remap barrier and the graveyard.
class StatePages : public std::enable_shared_from_this<StatePages> {
public:
  [[nodiscard]] static std::shared_ptr<StatePages> Create(
      std::unique_ptr<PageBackend> backend, StatePagesOptions options = {});
  ~StatePages();
  StatePages(const StatePages&) = delete;
  StatePages& operator=(const StatePages&) = delete;

  [[nodiscard]] PageBackend& backend() const noexcept { return *backend_; }
  [[nodiscard]] bool demand() const noexcept { return backend_->demand(); }
  void SetCapacityPages(std::size_t pages);

  struct Counts {
    std::size_t capacity_pages{0};
    /// Physical pages alive: mapped, retained or in the graveyard.
    std::size_t live_pages{0};
    std::size_t reserved_pages{0};
    std::size_t graveyard_pages{0};
    std::uint64_t floor_bytes{0};
    std::uint64_t created{0}, released{0}, cows{0}, swaps{0}, kept{0};
    std::uint64_t settles{0}, settle_failures{0};
    double settle_ms{0};
    std::uint64_t refused_capacity{0}, refused_floor{0};
  };
  [[nodiscard]] Counts counts() const;
  /// Pages a reservation or an unreserved page may still take: the smaller
  /// of the ledger's room and the host's room above the floor, less the
  /// pages already reserved.
  [[nodiscard]] std::size_t AvailablePages();

  /// Waits for the device and flushes its translations, so every address
  /// that lost a mapping before the call can be mapped and used. Call it on
  /// the model thread, between launches. False (with `error`) when the flush
  /// failed three times; nothing it covers is clean then.
  [[nodiscard]] bool Settle(std::string* error = nullptr);
  /// Settle() when something was mapped at a dirty address since the last.
  [[nodiscard]] bool SettleIfPending(std::string* error = nullptr);
  [[nodiscard]] bool settle_pending() const noexcept {
    return last_remap_.load(std::memory_order_acquire) >
           settled_.load(std::memory_order_acquire);
  }
  /// Unmaps and releases the pages whose last owner dropped (model thread,
  /// after a drain). Cheap when there are none.
  void Reap() noexcept;

  /// The live page whose park range holds `address`, and the byte offset
  /// into it; null when there is none.
  struct Found {
    std::shared_ptr<Page> page;
    std::size_t offset{0};
  };
  [[nodiscard]] Found FindPark(const void* address) const;

private:
  friend class Page;
  friend class Region;
  friend class SessionState;
  StatePages(std::unique_ptr<PageBackend> backend, StatePagesOptions options);

  /// A new page, cleared and parked. From `reserved` (a session's
  /// reservation) when it holds one, else from the ledger's room.
  [[nodiscard]] std::shared_ptr<Page> NewPage(
      std::atomic<std::size_t>* reserved, std::string* error);
  [[nodiscard]] bool Reserve(std::atomic<std::size_t>& account,
                             std::size_t pages);
  void Unreserve(std::atomic<std::size_t>& account, std::size_t pages) noexcept;
  void Bury(void* park, std::uint64_t handle) noexcept;
  /// A range that held mappings went back to the backend: address space
  /// reserved later may be dirty until the next barrier.
  void NoteUnreserved() noexcept;
  [[nodiscard]] std::uint64_t ReserveStamp() const noexcept;
  [[nodiscard]] std::size_t AvailableLocked();  // under mutex_
  [[nodiscard]] std::uint64_t Stamp() noexcept;
  [[nodiscard]] bool Clean(std::uint64_t stamp) const noexcept;
  void NoteRemap() noexcept;
  void CountCow() noexcept;
  void CountSwap(bool kept) noexcept;
  struct Slot {
    void* at{nullptr};
    std::uint64_t stamp{0};
  };
  [[nodiscard]] Slot TakeParkSlot(std::string* error);  // under mutex_
  [[nodiscard]] std::uint64_t HostRoomBytes();          // under mutex_

  std::unique_ptr<PageBackend> backend_;
  StatePagesOptions options_;
  mutable std::mutex mutex_;
  std::size_t capacity_{0}, live_{0}, reserved_{0};
  Counts stats_{};
  struct Grave {
    void* park;
    std::uint64_t handle;
  };
  std::vector<Grave> graveyard_;
  std::map<std::uintptr_t, std::weak_ptr<Page>> parked_;
  struct Slab {
    void* base;
    std::size_t bytes;
  };
  std::vector<Slab> slabs_;
  std::size_t slab_next_{0};  // next fresh slot (bytes) in slabs_.back()
  std::uint64_t slab_stamp_{0};
  std::vector<Slot> free_slots_;
  std::uint64_t unreserved_{0};
  std::atomic<std::uint64_t> sequence_{0};
  std::atomic<std::uint64_t> settled_{0};
  // The stamp of the last mapping at a dirty address; pending while a
  // barrier that began after it has not succeeded.
  std::atomic<std::uint64_t> last_remap_{0};
  std::mutex settle_mutex_;  // one barrier at a time
  // The last host sample, its time, and pages created since.
  std::optional<HostMemory> host_;
  std::uint64_t host_floor_{0};
  std::int64_t host_sampled_ns_{0};
  std::size_t created_since_sample_{0};
};

/// One physical page, mapped at its park address for its whole life.
class Page {
public:
  ~Page();
  Page(const Page&) = delete;
  Page& operator=(const Page&) = delete;
  [[nodiscard]] std::byte* park() const noexcept { return park_; }
  /// Sessions mapping it (0 for a page only checkpoints keep).
  [[nodiscard]] int maps() const noexcept {
    return maps_.load(std::memory_order_acquire);
  }
  /// Owners of retained rows, and the end (bytes into the page) of the rows
  /// they keep.
  [[nodiscard]] int retains() const noexcept;
  [[nodiscard]] std::size_t retained_end() const noexcept;

private:
  friend class StatePages;
  friend class Region;
  struct Retention;
  Page(std::shared_ptr<StatePages> owner, std::uint64_t handle,
       std::byte* park) noexcept
      : owner_(std::move(owner)), handle_(handle), park_(park) {}

  std::shared_ptr<StatePages> owner_;
  std::uint64_t handle_;
  std::byte* park_;
  std::atomic<int> maps_{0};
  mutable std::mutex mutex_;
  int retains_{0};
  std::size_t retained_end_{0};
};

/// The rows of one kContext or kWhole buffer at a fixed address. Whole: one
/// allocation, every row backed. Demand-mapped: pages as rows are written.
/// Regions of one segment only are demand-mapped.
class Region {
public:
  ~Region();
  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;

  [[nodiscard]] void* data() const noexcept { return base_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] const RegionShape& shape() const noexcept { return shape_; }
  [[nodiscard]] bool demand_mapped() const noexcept { return demand_; }
  /// Rows of one page (demand-mapped), or every row.
  [[nodiscard]] std::size_t page_rows() const noexcept { return page_rows_; }
  /// Rows backed from row 0 on.
  [[nodiscard]] std::size_t backed_rows() const;
  /// Pages the session maps (0 when whole).
  [[nodiscard]] std::size_t mapped_pages() const;

  /// Backs rows [0, rows) (clamped to the region). False, with `error`,
  /// when a page cannot be created or mapped: nothing it mapped is used.
  [[nodiscard]] bool Ensure(std::size_t rows, std::string* error = nullptr);
  /// Before a write of rows [first, end) that keeps rows [0, kept): every
  /// page of the write that a checkpoint keeps rows of, or another session
  /// maps, is replaced by a page of the session's own holding the kept rows.
  [[nodiscard]] bool PrepareWrite(std::size_t first, std::size_t end,
                                  std::size_t kept,
                                  std::string* error = nullptr);
  /// Upstream's restore by plan: this fork stages restores with Load, so
  /// nothing is planned here (one false per planned page).
  [[nodiscard]] std::vector<bool> Restore(
      std::span<const std::shared_ptr<SharedPage>> plan,
      std::size_t rows) const;
  /// The remap barrier when any region mapped at a dirty address.
  [[nodiscard]] bool SettleRemaps(std::string* error = nullptr) const;

  /// Copies rows [first, end) to host memory through the park (unbacked
  /// rows read as zero).
  [[nodiscard]] bool ReadRows(std::size_t first, std::size_t end,
                              std::byte* destination,
                              std::string* error = nullptr) const;
  /// An owner keeping rows [first, end) (inside one page, backed) and
  /// pointing at their park bytes; empty when not demand-mapped or the rows
  /// cross a page.
  struct Retained {
    std::shared_ptr<const void> owner;
    std::size_t bytes{0};
  };
  [[nodiscard]] Retained Retain(std::size_t first, std::size_t end);

  /// A restore to `rows` rows: stages a page table.
  void BeginLoad(std::size_t rows);
  /// Rows [first, end) of the restore from `source` (host bytes, or the park
  /// bytes of a page). See the file comment.
  [[nodiscard]] bool Load(std::size_t first, std::size_t end,
                          const std::byte* source,
                          std::string* error = nullptr);
  /// Puts the staged pages at the session addresses and releases the pages
  /// above the restored rows (model thread). SettleRemaps() follows.
  [[nodiscard]] bool FinishLoad(std::string* error = nullptr);
  /// Drops the staged table (a failed restore).
  void AbortLoad() noexcept;
  /// Unmaps every page (a reset; model thread). Pages a checkpoint keeps
  /// live on with it.
  void Release() noexcept;

private:
  friend class SessionState;
  Region(std::shared_ptr<StatePages> pages, void* base, std::size_t bytes,
         const RegionShape& shape, bool demand,
         std::shared_ptr<std::atomic<std::size_t>> reserved);
  [[nodiscard]] std::byte* At(std::size_t page) const noexcept {
    return static_cast<std::byte*>(base_) + page * kPageBytes;
  }
  /// Puts `page` at index `i`, unmapping what is there (mutex_ held; the
  /// caller drained the device when something was mapped there).
  [[nodiscard]] bool Place(std::size_t i, std::shared_ptr<Page> page,
                           std::string* error);
  void Drop(std::size_t i) noexcept;  // mutex_ held

  std::shared_ptr<StatePages> pages_;
  void* base_;
  std::size_t bytes_;
  RegionShape shape_;
  bool demand_;
  std::size_t page_rows_;
  std::shared_ptr<std::atomic<std::size_t>> reserved_;
  mutable std::mutex mutex_;
  std::vector<std::shared_ptr<Page>> table_;
  bool used_{false};                   // a page was ever mapped
  std::vector<std::uint64_t> stamps_;  // 0: never mapped
  struct Stage {
    std::shared_ptr<Page> base;  // rows loaded from it, not copied
    std::vector<std::pair<std::size_t, std::size_t>> rows;  // bytes in page
    std::shared_ptr<Page> own;  // rows copied into it
  };
  std::map<std::size_t, Stage> stage_;
  std::size_t load_rows_{0};
  bool loading_{false};
};

/// The memory of one session's declared state. kFixed buffers are zeroed
/// allocations; kWhole buffers and kContext buffers without demand mapping
/// are whole regions. Destruction drains the device first.
class SessionState {
public:
  /// Every buffer of `declaration`, or null with `error` set.
  [[nodiscard]] static std::unique_ptr<SessionState> Create(
      const StateDeclaration& declaration, std::shared_ptr<StatePages> pages,
      std::string* error);
  ~SessionState();
  SessionState(const SessionState&) = delete;
  SessionState& operator=(const SessionState&) = delete;

  [[nodiscard]] void* data(StateBufferId id) const { return data_.at(id); }
  template<typename T>
  [[nodiscard]] T* data(StateBufferId id) const {
    return static_cast<T*>(data(id));
  }
  /// The region of a kContext or kWhole buffer; null for a kFixed one.
  [[nodiscard]] const std::shared_ptr<Region>& region(StateBufferId id) const {
    return regions_.at(id);
  }
  /// Always null: sessions charge the StatePages ledger.
  [[nodiscard]] const std::shared_ptr<StateAccount>& account() const noexcept {
    return account_;
  }
  [[nodiscard]] const std::shared_ptr<StatePages>& pages() const noexcept {
    return pages_;
  }
  /// Bytes allocated whole (kFixed, and regions without demand mapping).
  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return allocated_bytes_;
  }
  /// Pages the demand-mapped regions map now.
  [[nodiscard]] std::size_t mapped_pages() const;
  /// Pages reserved for this session and not mapped yet.
  [[nodiscard]] std::size_t reserved_pages() const noexcept {
    return reserved_->load(std::memory_order_acquire);
  }
  /// Raises this session's reservation to `pages` (false, holding no more,
  /// when the ledger or the host lacks them); a lower value keeps it.
  [[nodiscard]] bool ReserveTo(std::size_t pages);
  /// Returns the unused reservation.
  void ReleaseReservation() noexcept;

private:
  SessionState() = default;

  std::shared_ptr<StatePages> pages_;
  std::shared_ptr<StateAccount> account_;
  std::vector<void*> data_;
  std::vector<std::shared_ptr<Region>> regions_;
  struct Allocation {
    void* data;
    std::size_t bytes;
  };
  std::vector<Allocation> allocations_;
  std::size_t allocated_bytes_{0};
  std::shared_ptr<std::atomic<std::size_t>> reserved_ =
      std::make_shared<std::atomic<std::size_t>>(0);
};

}  // namespace gufo::mem

#endif  // GUFO_EXT_SESSION_STATE_HPP_
