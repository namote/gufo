// Demand-mapped session state (src/ext/session_state.*) on the CPU, over the
// memfd page backend (memfd_pages.hpp: real second mappings, modelled stale
// translations). Covered:
//   demand mapping and the ledger; capacity and host-floor refusals;
//   reservations; retention and copy-on-write (retained bytes unchanged,
//   kept rows copied, no copy for appends past retained rows, a page two
//   sessions map); restore staging (kept page, mapped page, private copy,
//   pages above the target dropped, aborted restore); graveyard and reap;
//   park-slot reuse only after a barrier; the barrier (dirty addresses,
//   failed flushes, reused address space); whole allocation; and the
//   row-block and default-context arithmetic (state_budget.hpp).
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/ext/session_state.hpp"
#include "src/models/inkling2/state_budget.hpp"
#include "src/models/inkling2/tests/cache/memfd_pages.hpp"

using namespace gufo;
namespace ink = gufo::models::inkling2;
using ink::testing::MemfdPages;

namespace {

int g_failed = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failed;                                                          \
    }                                                                      \
  } while (0)

constexpr std::size_t kRow = 2048;                         // one K or V row
constexpr std::size_t kPageRows = mem::kPageBytes / kRow;  // 1,024
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

struct Host {
  std::uint64_t available = std::uint64_t{1} << 40;
  std::uint64_t total = std::uint64_t{1} << 40;
};

struct Fixture {
  explicit Fixture(bool demand = true, std::size_t capacity = 1 << 20)
      : host(std::make_shared<Host>()) {
    auto owned = std::make_unique<MemfdPages>(demand);
    backend = owned.get();
    mem::StatePagesOptions options;
    options.capacity_pages = capacity;
    options.park_slab_bytes = 4 * mem::kPageBytes;
    options.host_sample_ns = 0;  // every check sees the host as set
    auto h = host;
    options.host = [h] {
      return std::optional<mem::HostMemory>(
          mem::HostMemory{.available = h->available, .total = h->total});
    };
    pages = mem::StatePages::Create(std::move(owned), options);
  }
  /// A session of `streams` growing streams of `rows` rows and one fixed
  /// buffer.
  std::unique_ptr<mem::SessionState> Session(std::size_t streams = 2,
                                             std::size_t rows = 8 * kPageRows) {
    mem::StateDeclaration d(64);
    for (std::size_t i = 0; i < streams; ++i)
      (void)d.Context({.row_bytes = kRow, .rows = rows});
    (void)d.Fixed(4096);
    std::string error;
    auto s = mem::SessionState::Create(d, pages, &error);
    CHECK(s != nullptr);
    return s;
  }
  std::shared_ptr<Host> host;
  MemfdPages* backend;
  std::shared_ptr<mem::StatePages> pages;
};

/// What the engine does before a write (Session::BackRows), then the write
/// itself through the session address, as a kernel.
bool Write(Fixture& f, mem::Region& r, std::size_t first, std::size_t end,
           std::uint8_t value, std::size_t kept) {
  std::string error;
  if (!r.Ensure(end + 64, &error) ||
      !r.PrepareWrite(first, end, kept, &error) || !r.SettleRemaps(&error)) {
    std::fprintf(stderr, "write refused: %s\n", error.c_str());
    return false;
  }
  auto* base = static_cast<std::byte*>(r.data());
  f.backend->CheckAccess(base + first * kRow, (end - first) * kRow);
  std::memset(base + first * kRow, value, (end - first) * kRow);
  return true;
}
bool Append(Fixture& f, mem::Region& r, std::size_t first, std::size_t end,
            std::uint8_t value) {
  return Write(f, r, first, end, value, first);
}
bool RowsAre(const mem::Region& r, std::size_t first, std::size_t end,
             std::uint8_t value) {
  std::vector<std::byte> bytes((end - first) * kRow);
  if (!r.ReadRows(first, end, bytes.data()))
    return false;
  for (const auto b : bytes)
    if (b != std::byte{value})
      return false;
  return true;
}
bool BytesAre(const void* p, std::size_t n, std::uint8_t value) {
  const auto* b = static_cast<const std::byte*>(p);
  for (std::size_t i = 0; i < n; ++i)
    if (b[i] != std::byte{value})
      return false;
  return true;
}
/// What the session sees at row `row` through its own address.
std::uint8_t SessionByte(const mem::Region& r, std::size_t row) {
  return static_cast<const std::uint8_t*>(r.data())[row * kRow];
}

void DemandMappingAndLedger() {
  Fixture f;
  auto s = f.Session();
  auto& r = *s->region(0);
  CHECK(r.demand_mapped());
  CHECK(s->mapped_pages() == 0);
  CHECK(s->allocated_bytes() == 4096);  // only the fixed buffer is whole
  CHECK(Append(f, r, 0, 100, 7));
  CHECK(r.mapped_pages() == 1);  // 100 rows and the 64-row margin: one page
  CHECK(RowsAre(r, 0, 100, 7));
  CHECK(RowsAre(r, 100, kPageRows, 0));  // new pages are cleared
  CHECK(Append(f, r, 100, 1900, 8));
  CHECK(r.mapped_pages() == 2);
  CHECK(r.backed_rows() == 2 * kPageRows);
  CHECK(s->region(1)->mapped_pages() == 0);  // the other stream wrote nothing
  CHECK(f.pages->counts().live_pages == 2);
  CHECK(f.pages->counts().settles == 0);  // never-used addresses: no barrier
  CHECK(Append(f, r, 1900, 8 * kPageRows, 9));  // the margin clamps at the end
  CHECK(r.mapped_pages() == 8);
  s.reset();
  f.pages->Reap();
  CHECK(f.pages->counts().live_pages == 0);
  CHECK(f.backend->live_pages() == 0);
  CHECK(f.backend->violations == 0);
  CHECK(f.backend->errors == 0);
  std::puts("demand mapping: pages as rows are written, cleared, freed");
}

void CapacityFloorAndReservations() {
  {
    Fixture f(true, 3);
    auto s = f.Session();
    auto& r = *s->region(0);
    std::string error;
    CHECK(r.Ensure(3 * kPageRows, &error));
    CHECK(!r.Ensure(4 * kPageRows, &error));  // a fourth page passes the cap
    CHECK(error.find("capacity") != std::string::npos);
    CHECK(f.pages->counts().refused_capacity == 1);
    CHECK(f.pages->AvailablePages() == 0);
  }
  Fixture f;
  f.host->available = 10 * kGiB;
  f.host->total = 128 * kGiB;  // floor 8 GiB: 2 GiB of room = 1,024 pages
  auto s = f.Session(1, 2048 * kPageRows);
  CHECK(f.pages->counts().floor_bytes == 0);  // sampled on first use
  CHECK(f.pages->AvailablePages() == 1024);
  CHECK(f.pages->counts().floor_bytes == 8 * kGiB);
  CHECK(s->ReserveTo(1000));
  CHECK(f.pages->AvailablePages() == 24);
  CHECK(!s->ReserveTo(1100));  // more than the host holds: holds no more
  CHECK(s->reserved_pages() == 1000);
  CHECK(s->ReserveTo(500));  // lower: keeps what it holds
  CHECK(s->reserved_pages() == 1000);
  CHECK(s->region(0)->Ensure(10 * kPageRows));
  CHECK(s->reserved_pages() == 990);  // pages came out of the reservation
  s->ReleaseReservation();
  CHECK(f.pages->counts().reserved_pages == 0);
  // Another session cannot take pages the first one reserved.
  auto t = f.Session(1, 2048 * kPageRows);
  CHECK(s->ReserveTo(f.pages->AvailablePages()));
  std::string error;
  CHECK(!t->region(0)->Ensure(kPageRows, &error));
  CHECK(error.find("floor") != std::string::npos);
  CHECK(s->region(0)->Ensure(11 * kPageRows));  // the reservation still can
  s->ReleaseReservation();
  f.host->available = 8 * kGiB;  // at the floor: nothing new
  CHECK(f.pages->AvailablePages() == 0);
  CHECK(!t->region(0)->Ensure(kPageRows, &error));
  CHECK(f.pages->counts().refused_floor >= 2);
  std::puts("ledger: capacity, host floor and reservations");
}

void RetentionAndCopyOnWrite() {
  Fixture f;
  auto s = f.Session();
  auto& r = *s->region(0);
  CHECK(Append(f, r, 0, 900, 1));
  // A checkpoint keeps rows [256, 512) of page 0: no copy, the park bytes.
  auto kept = r.Retain(256, 512);
  CHECK(kept.owner != nullptr && kept.bytes == 256 * kRow);
  CHECK(BytesAre(kept.owner.get(), kept.bytes, 1));
  CHECK(f.pages->counts().live_pages == 1);
  CHECK(r.Retain(1000, 1100).owner == nullptr);  // crosses a page
  CHECK(r.Retain(2048, 2100).owner == nullptr);  // not backed
  // Appending past the retained rows writes the same page (and maps page 1
  // for the key-tile margin).
  CHECK(Append(f, r, 900, 1000, 2));
  CHECK(f.pages->counts().cows == 0);
  CHECK(f.pages->counts().live_pages == 2);
  CHECK(BytesAre(kept.owner.get(), kept.bytes, 1));
  // A rewind to 300 writes retained rows: the session copies the page first.
  const auto settles = f.pages->counts().settles;
  CHECK(Write(f, r, 300, 600, 3, 300));
  CHECK(f.pages->counts().cows == 1);
  CHECK(f.pages->counts().live_pages == 3);
  CHECK(f.pages->counts().settles == settles + 1);   // the address was used
  CHECK(BytesAre(kept.owner.get(), kept.bytes, 1));  // checkpoint unchanged
  CHECK(RowsAre(r, 0, 300, 1));                      // kept rows copied
  CHECK(RowsAre(r, 300, 600, 3));
  CHECK(RowsAre(r, 600, kPageRows, 0));  // not kept: the new page is clear
  CHECK(SessionByte(r, 299) == 1 && SessionByte(r, 300) == 3);
  // The checkpoint's page now lives only for it; dropping it frees the page
  // on the next reap, not on the dropping thread.
  kept = {};
  CHECK(f.pages->counts().graveyard_pages == 1);
  CHECK(f.pages->counts().live_pages == 3);
  f.pages->Reap();
  CHECK(f.pages->counts().live_pages == 2);
  CHECK(f.backend->violations == 0);
  std::puts("retention: pages kept, copied only when retained rows change");
}

void SharedPageIsCopiedByBothWriters() {
  Fixture f;
  auto a = f.Session(1);
  auto b = f.Session(1);
  auto& ra = *a->region(0);
  auto& rb = *b->region(0);
  CHECK(Append(f, ra, 0, 1500, 4));
  // Session b restores a checkpoint of a: the full page 0 is mapped, page 1
  // (the boundary page) is copied.
  std::vector<mem::Region::Retained> chunks;
  for (std::size_t c = 0; c < 1280; c += 256)
    chunks.push_back(ra.Retain(c, c + 256));
  rb.BeginLoad(1280);
  for (std::size_t i = 0; i < chunks.size(); ++i)
    CHECK(rb.Load(i * 256, i * 256 + 256,
                  static_cast<const std::byte*>(chunks[i].owner.get())));
  CHECK(rb.FinishLoad());
  CHECK(rb.SettleRemaps());
  CHECK(RowsAre(rb, 0, 1280, 4));
  CHECK(rb.mapped_pages() == 2);
  CHECK(f.pages->counts().live_pages == 3);  // page 0 shared by a and b
  // a appends in its page 1 (its own): no copy. b writes at 1280 in the page
  // it copied: no copy either.
  CHECK(Append(f, ra, 1500, 1600, 5));
  CHECK(Append(f, rb, 1280, 1300, 6));
  CHECK(f.pages->counts().cows == 0);
  // a rewinds to 100: page 0 is mapped twice (and retained), so a copies.
  CHECK(Write(f, ra, 100, 200, 7, 100));
  CHECK(f.pages->counts().cows == 1);
  CHECK(RowsAre(rb, 0, 1280, 4));  // b and the checkpoint keep the old rows
  CHECK(SessionByte(rb, 150) == 4);
  CHECK(f.backend->violations == 0);
  std::puts("shared page: either writer copies before writing");
}

void RestoreStaging() {
  Fixture f;
  auto s = f.Session(1);
  auto& r = *s->region(0);
  CHECK(Append(f, r, 0, 3000, 1));
  // A rewind point at 2,600: complete chunks retained, the tail on the host.
  std::vector<mem::Region::Retained> chunks;
  for (std::size_t c = 0; c + 256 <= 2600; c += 256)
    chunks.push_back(r.Retain(c, c + 256));
  CHECK(chunks.size() == 10);  // rows [0, 2560)
  std::vector<std::byte> tail(40 * kRow, std::byte{1});
  // The session moves on (abandoned continuation) past the point.
  CHECK(Append(f, r, 3000, 4000, 2));
  const auto before = f.pages->counts();
  // Restore the point into the same session.
  r.BeginLoad(2600);
  for (std::size_t i = 0; i < chunks.size(); ++i)
    CHECK(r.Load(i * 256, i * 256 + 256,
                 static_cast<const std::byte*>(chunks[i].owner.get())));
  CHECK(r.Load(2560, 2600, tail.data()));
  CHECK(r.FinishLoad());
  CHECK(r.SettleRemaps());
  const auto after = f.pages->counts();
  // Pages 0 and 1 stay as they are; page 2 (the boundary) gets a private
  // copy of its retained chunks and the tail; page 3 (past the target) goes.
  CHECK(after.kept == before.kept + 2);
  CHECK(after.swaps == before.swaps + 1);
  CHECK(r.mapped_pages() == 3);
  CHECK(RowsAre(r, 0, 2600, 1));
  CHECK(RowsAre(r, 2600, 3 * kPageRows, 0));  // the copy holds only the point
  // The old page 2 lives on for the retained chunks 8 and 9.
  CHECK(BytesAre(chunks[9].owner.get(), chunks[9].bytes, 1));
  // A failed restore drops its staging.
  r.BeginLoad(500);
  std::vector<std::byte> other(500 * kRow, std::byte{9});
  CHECK(r.Load(0, 500, other.data()));
  r.AbortLoad();
  CHECK(r.FinishLoad());  // nothing staged: nothing happens
  CHECK(r.mapped_pages() == 3);
  // A disk restore (host pieces) writes into the session's own pages when
  // nobody else holds them, else into new ones.
  chunks.clear();
  f.pages->Reap();
  const auto live = f.pages->counts().live_pages;
  r.BeginLoad(2048);
  std::vector<std::byte> host(2048 * kRow, std::byte{5});
  CHECK(r.Load(0, 2048, host.data()));
  CHECK(r.FinishLoad());
  CHECK(RowsAre(r, 0, 2048, 5));
  CHECK(r.mapped_pages() == 2);
  // An aborted load that wrote into the session's own page drops it.
  r.BeginLoad(100);
  CHECK(r.Load(0, 100, other.data()));
  r.AbortLoad();
  CHECK(r.mapped_pages() == 1);
  CHECK(RowsAre(r, kPageRows, 2048, 5));
  CHECK(Append(f, r, 0, 100, 6));  // grows back
  f.pages->Reap();
  CHECK(f.pages->counts().live_pages == live - 1);  // page 2 dropped
  CHECK(f.backend->violations == 0);
  CHECK(f.backend->errors == 0);
  std::puts(
      "restore: kept pages, mapped pages, a private boundary page, pages "
      "past the target dropped");
}

void BarrierAndReusedAddresses() {
  Fixture f;
  auto s = f.Session(1);
  auto& r = *s->region(0);
  CHECK(Append(f, r, 0, 2000, 1));
  r.Release();  // a reset: every page goes; one barrier cleans the addresses
  CHECK(r.mapped_pages() == 0);
  CHECK(!f.pages->settle_pending());
  f.pages->Reap();
  CHECK(f.pages->counts().live_pages == 0);
  std::string error;
  CHECK(r.Ensure(100, &error));
  CHECK(!f.pages->settle_pending());  // growing after a reset needs none
  // A copy-on-write maps at a used address: the barrier runs before use.
  auto kept = r.Retain(0, 64);
  CHECK(r.PrepareWrite(10, 20, 10, &error));
  CHECK(f.pages->settle_pending());
  // A kernel now would reach the old page (the modelled stale translation).
  auto* base = static_cast<std::byte*>(r.data());
  const auto violations = f.backend->violations.load();
  f.backend->CheckAccess(base, kRow);
  CHECK(f.backend->violations == violations + 1);
  // A failed flush leaves it pending and fails what needed it.
  f.backend->fail_flush = true;
  CHECK(!r.SettleRemaps(&error));
  CHECK(f.pages->settle_pending());
  CHECK(f.pages->counts().settle_failures == 1);
  f.backend->fail_flush = false;
  CHECK(r.SettleRemaps(&error));
  CHECK(!f.pages->settle_pending());
  kept = {};
  CHECK(Append(f, r, 0, 100, 2));
  CHECK(f.backend->violations == violations + 1);  // only the probe above
  // Park slots of reaped pages are reused only once clean; the slab is small
  // (4 slots) so later pages need them.
  r.Release();
  f.pages->Reap();
  CHECK(Append(f, r, 0, 4 * kPageRows - 64, 3));
  CHECK(f.backend->violations == violations + 1);
  // A session whose address space comes back for another: dirty again.
  s.reset();
  f.pages->Reap();
  auto t = f.Session(1);
  CHECK(Append(f, *t->region(0), 0, 100, 4));
  CHECK(f.backend->violations == violations + 1);
  CHECK(f.backend->errors == 0);
  std::puts("barrier: dirty addresses settle before use; failures fail");
}

void WholeAllocation() {
  Fixture f(false);
  auto s = f.Session(2, 2 * kPageRows);
  auto& r = *s->region(0);
  CHECK(!r.demand_mapped());
  CHECK(s->allocated_bytes() == 2 * 2 * kPageRows * kRow + 4096);
  CHECK(r.backed_rows() == 2 * kPageRows);
  CHECK(Append(f, r, 0, 2 * kPageRows, 6));
  CHECK(RowsAre(r, 0, 2 * kPageRows, 6));
  CHECK(r.Retain(0, 256).owner == nullptr);
  std::vector<std::byte> host(100 * kRow, std::byte{7});
  r.BeginLoad(100);
  CHECK(r.Load(0, 100, host.data()));
  CHECK(r.FinishLoad());
  CHECK(RowsAre(r, 0, 100, 7));
  CHECK(f.pages->counts().live_pages == 0);
  std::puts("whole allocation: no pages, no retention");
}

void DeclarationFootprint() {
  const auto page = mem::kPageBytes;
  mem::StateDeclaration plan;
  CHECK(mem::RegionPageBytes({page, 3, 2, page}, 3) == 4 * page);
  // The first two segments occupy one page. The third starts on the next.
  const auto id = plan.Context({1, page / 3, 3, page / 2});
  CHECK(plan.Bytes(id, mem::StateBytes::kSize) == page + page / 3);
  CHECK(plan.ContextBytes(mem::StateBytes::kPages) == 2 * page);
  (void)plan.Whole({4, 1, 2, 2 * page});
  (void)plan.Fixed(17);
  CHECK(plan.context_regions() == 1);
  CHECK(plan.Bytes(mem::StateBytes::kPages) == 4 * page + 17);
  CHECK(plan.Bytes(mem::StateBytes::kSize) == 3 * page + page / 3 + 21);
  try {
    (void)plan.Context({2, std::numeric_limits<std::size_t>::max()});
    CHECK(false);
  } catch (const std::overflow_error&) {
    CHECK(plan.buffers().size() == 3);
  }
}

void Arithmetic() {
  // Blocks of 16 pages (Inkling's 16 global streams).
  const auto b = ink::RowBlocksOf(1024 * 16, 100 * 16 + 5, 16);
  CHECK(b.total_blocks == 1024 && b.free_blocks == 100);
  // 5,000 rows + 2 blocks = 7 blocks = 112 pages; 32 mapped.
  CHECK(ink::PagesToReserve(5000, 1048576, 64, 32, 16, 2) == 80);
  CHECK(ink::PagesToReserve(5000, 1048576, 64, 200, 16, 2) == 0);
  // Never past the context: 4,096 + 64 rows are 5 blocks, and the ledger
  // capacity holds exactly that full-context (guarantor) reservation.
  CHECK(ink::PagesToReserve(4096, 4096, 64, 0, 16, 2) == 80);
  CHECK(ink::CapacityPages(1, 16, 4096, 64) == 80);
  CHECK(ink::RowBlocksOf(ink::CapacityPages(2, 16, 1048576, 64), 0, 16)
            .total_blocks == 2 * 1025);
  // --kv-pool-bytes caps the ledger at its whole pages, never above every
  // session's full context, and must hold one full-context session.
  {
    const std::size_t session = ink::CapacityPages(1, 16, 1048576, 64);
    const std::size_t full = 4 * session;
    std::string why;
    CHECK(ink::PoolCapacityPages(full, session, 0, &why) == full);
    const std::uint64_t page = mem::kPageBytes;
    CHECK(ink::PoolCapacityPages(full, session, 50'000'000'000ULL, &why) ==
          50'000'000'000ULL / page);
    CHECK(ink::PoolCapacityPages(full, session, session * page + page - 1,
                                 &why) == session);
    CHECK(ink::PoolCapacityPages(full, session, 1000 * full * page, &why) ==
          full);
    CHECK(why.empty());
    CHECK(ink::PoolCapacityPages(full, session, session * page - 1, &why) == 0);
    CHECK(why.rfind("--kv-pool-bytes ", 0) == 0);
    CHECK(why.find("one full-context session needs " +
                   std::to_string(session)) != std::string::npos);
    // Not a whole number of blocks: the ledger keeps the odd pages (row
    // blocks round them down).
    CHECK(ink::PoolCapacityPages(full, session, (session + 21) * page, &why) ==
          session + 21);
    CHECK(ink::RowBlocksOf(session + 21, 0, 16).total_blocks ==
          (session + 21) / 16);
  }

  ink::DefaultContextInputs in;
  in.native_context = 1048576;
  in.demand = true;
  in.host_available = 120 * kGiB;
  in.host_total = 128 * kGiB;
  in.weight_bytes = 22 * kGiB;
  in.sessions = 2;
  in.fixed_session_bytes = kGiB * 79 / 100;
  in.bytes_per_token = 16 * 2048;
  auto c = ink::ChooseDefaultContext(in);
  CHECK(c.context == 1048576 && c.reason == "native");
  // Beside another 60 GB tenant: 120 - 60 - 22 - 1.6 - 8 = 28 GiB < 32 GiB.
  in.host_available = 60 * kGiB;
  c = ink::ChooseDefaultContext(in);
  CHECK(c.context == 524288 && c.reason == "memory");
  in.host_available = 20 * kGiB;
  c = ink::ChooseDefaultContext(in);
  CHECK(c.context == 32768 && c.reason == "memory");
  in.demand = false;
  c = ink::ChooseDefaultContext(in);
  CHECK(c.context == 262144 && c.reason == "whole_state");
  in.demand = true;
  in.host_available.reset();
  c = ink::ChooseDefaultContext(in);
  CHECK(c.context == 1048576 && c.reason == "no_host_sample");
  CHECK(mem::HostFloorBytes(128 * kGiB) == 8 * kGiB);
  CHECK(mem::HostFloorBytes(32 * kGiB) == 4 * kGiB);
  std::puts("arithmetic: row blocks, reservations, default context");
}

}  // namespace

int main() {
  DemandMappingAndLedger();
  CapacityFloorAndReservations();
  RetentionAndCopyOnWrite();
  SharedPageIsCopiedByBothWriters();
  RestoreStaging();
  BarrierAndReusedAddresses();
  WholeAllocation();
  DeclarationFootprint();
  Arithmetic();
  std::puts(g_failed == 0 ? "inkling2 state memory test: OK"
                          : "inkling2 state memory test: FAILED");
  return g_failed == 0 ? 0 : 1;
}
