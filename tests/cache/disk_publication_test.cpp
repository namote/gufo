#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>

#include "src/cache/disk.hpp"
#include "src/cache/streaming.hpp"

using namespace gufo::cache;
namespace fs = std::filesystem;
namespace {
std::atomic<int> fail_sync{-1}, fail_write{-1};
std::atomic<bool> interrupt_sync{}, short_writes{}, record_io{}, fail_unlink{},
    unlink_effect_error{};
// Payloads are synchronized concurrently, so their events are recorded under a
// lock.
std::mutex events_mutex;
std::vector<std::string> events;
std::string FdPath(int fd) {
  char path[4096];
  auto n = readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path,
                    sizeof(path));
  assert(n > 0);
  return std::string(path, n);
}
ResourceLedger ledger{{1ULL << 32, 1ULL << 32, 0, 0}};
struct Directory {
  fs::path path;
  Directory() {
    char name[] = "/tmp/gufo-publication-test-XXXXXX";
    path = mkdtemp(name);
  }
  ~Directory() { fs::remove_all(path); }
};
DiskFileId Id(unsigned n) {
  DiskFileId id{};
  id[0] = n;
  id[1] = n >> 8;
  return id;
}
struct Fixture {
  std::vector<std::uint8_t> chunk = std::vector<std::uint8_t>(8, 42);
  std::vector<std::uint8_t> tail = std::vector<std::uint8_t>(4, 17);
  std::vector<std::uint8_t> state = std::vector<std::uint8_t>(16, 9);
  DiskManifest manifest;
  std::vector<DiskWriteBuffer> buffers;
  explicit Fixture(unsigned n = 1) {
    manifest.checkpoint = {n};
    manifest.lineage = {1};
    manifest.tokens = {1, 2, 3};
    manifest.components.push_back(
        {{{1}, 1, ComponentKind::kAppendRows, 4, 2, 0},
         {{1}, 3},
         {{Id(1), 8, DiskChecksum(chunk)}},
         DiskPayload{Id(10 + n), 4, DiskChecksum(tail)},
         {}});
    manifest.components.push_back(
        {{{2}, 1, ComponentKind::kPrivateState, 0, 0, 16},
         {{2}, 3},
         {},
         {},
         DiskPayload{Id(20 + n), 16, DiskChecksum(state)}});
    buffers = {{false, Id(1), chunk},
               {true, Id(10 + n), tail},
               {true, Id(20 + n), state}};
  }
};
template<class F>
void Reject(F f) {
  bool failed{};
  try {
    f();
  } catch (const std::exception&) {
    failed = true;
  }
  assert(failed);
}
std::uint64_t Managed(const fs::path& root) {
  std::uint64_t bytes{};
  for (auto name : {"chunks", "private", "manifests", "tmp"})
    for (auto& entry : fs::directory_iterator(root / "v2" / name))
      if (entry.path().extension() == ".bin")
        bytes += entry.file_size();
  return bytes;
}
void CheckPublished(DiskStore& store, const fs::path& root) {
  for (auto& entry : store.Entries()) {
    assert(entry.Durable());
    for (auto& c : entry.Manifest().components) {
      auto check = [&](const DiskPayload& p, const char* name) {
        std::ifstream file(root / "v2" / name / DiskFileName(p.file),
                           std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                        {});
        assert(bytes.size() == p.bytes && DiskChecksum(bytes) == p.checksum);
      };
      for (auto& p : c.chunks)
        check(p, "chunks");
      for (auto p : {c.tail, c.private_state})
        if (p)
          check(*p, "private");
    }
  }
}
void Crashes() {
  for (int step = 0; step <= int(DiskPublicationStep::kIndexed); ++step) {
    // Every repeated per-file hook is a separate crash boundary.
    for (int occurrence = 0; occurrence < 3; ++occurrence) {
      Directory dir;
      auto pid = fork();
      assert(pid >= 0);
      if (!pid) {
        DiskStore store(ledger, dir.path, 100000);
        Fixture f;
        int count{};
        store.SetCrashHook([&](auto s) {
          if (int(s) == step && count++ == occurrence)
            raise(SIGABRT);
        });
        store.Publish(Id(100), f.manifest, f.buffers);
        _exit(0);
      }
      int status{};
      assert(waitpid(pid, &status, 0) == pid);
      bool repeated = step <= int(DiskPublicationStep::kPayloadRenamed);
      if (repeated || occurrence == 0)
        assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
      else
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
      DiskStore reopened(ledger, dir.path, 100000);
      CheckPublished(reopened, dir.path);
      if (step < int(DiskPublicationStep::kManifestRenamed) &&
          (repeated || occurrence == 0))
        assert(reopened.Entries().empty());
      else
        assert(reopened.Entries().size() == 1);
      // Startup did not reclaim; worker preserves complete indexed checkpoints.
      auto before = Managed(dir.path);
      assert(reopened.Stats().managed_bytes == before);
      reopened.ReclaimOrphans();
      reopened.WaitForReclamation();
      CheckPublished(reopened, dir.path);
      assert(reopened.Stats().managed_bytes == Managed(dir.path));
      if (reopened.Entries().empty())
        assert(Managed(dir.path) == 0);
      assert(fs::is_empty(dir.path / "v2/tmp"));
    }
  }
}
void SharingAndPins() {
  Directory dir;
  DiskStore store(ledger, dir.path, 100000);
  Fixture a, b(2);
  store.Publish(Id(100), a.manifest, a.buffers);
  auto pin = store.Pin({1});
  assert(pin);
  std::thread eviction([&] { assert(!store.Retire({1})); });
  eviction.join();
  b.buffers.erase(b.buffers.begin());
  store.Publish(Id(101), b.manifest, b.buffers);
  pin = {};
  assert(store.Retire({1}));
  assert(fs::exists(dir.path / "v2/chunks" / DiskFileName(Id(1))));
  assert(!fs::exists(dir.path / "v2/private" / DiskFileName(Id(11))));
  CheckPublished(store, dir.path);
  assert(store.Retire({2}));
  assert(Managed(dir.path) == 0);
}
void IoOrderingAndShortWrites() {
  Directory dir;
  Fixture f;
  DiskStore store(ledger, dir.path, 100000);
  short_writes = true;
  interrupt_sync = true;
  events.clear();
  record_io = true;
  store.Publish(Id(100), f.manifest, f.buffers);
  record_io = false;
  short_writes = false;
  // Independently observe the actual fsync descriptors. Process abort tests
  // alone cannot model loss of the kernel page cache on a power failure.
  // Payloads synchronize concurrently, in any order, before the directories.
  std::vector<std::string> expected;
  for (auto id : {Id(1), Id(11), Id(21)})
    expected.push_back("sync:" +
                       (dir.path / "v2/tmp" / DiskFileName(id)).string());
  assert(events.size() >= 3);
  std::sort(events.begin(), events.begin() + 3);
  std::sort(expected.begin(), expected.end());
  for (auto name : {"tmp", "chunks", "private"})
    expected.push_back("sync:" + (dir.path / "v2" / name).string());
  expected.push_back("sync:" +
                     (dir.path / "v2/tmp" / DiskFileName(Id(100))).string());
  expected.push_back("sync:" + (dir.path / "v2/manifests").string());
  expected.push_back("sync:" + (dir.path / "v2/tmp").string());
  assert(events == expected);
  CheckPublished(store, dir.path);
  events.clear();
  record_io = true;
  assert(store.Retire({1}));
  record_io = false;
  assert(events[0] ==
         "unlink:" +
             (dir.path / "v2/manifests" / DiskFileName(Id(100))).string());
  assert(events[1] == "sync:" + (dir.path / "v2/manifests").string());
  assert(events[2].starts_with("unlink:"));
  // Partial writes are counted, retained as orphans, and reclaimed later.
  short_writes = true;
  fail_write = 1;
  Reject([&] { store.Publish(Id(100), f.manifest, f.buffers); });
  short_writes = false;
  fail_write = -1;
  assert(store.Stats().managed_bytes == 2);
  assert(Managed(dir.path) == 2);
  store.ReclaimOrphans();
  store.WaitForReclamation();
  assert(store.Stats().managed_bytes == 0);
}
void RejectedStartupBarrier() {
  Directory dir;
  Fixture f;
  {
    DiskStore layout(ledger, dir.path, 100000);
  }
  // Seed a checksum-valid manifest with a missing chunk. Its private files
  // exist but cannot be adopted by the new publication.
  auto rejected = f.manifest;
  rejected.components[0].tail->file = Id(31);
  rejected.components[1].private_state->file = Id(41);
  auto encoded = EncodeManifest(rejected);
  {
    std::ofstream manifest(dir.path / "v2/manifests" / DiskFileName(Id(100)),
                           std::ios::binary);
    manifest.write(reinterpret_cast<const char*>(encoded.data()),
                   encoded.size());
    std::ofstream tail(dir.path / "v2/private" / DiskFileName(Id(31)),
                       std::ios::binary);
    tail.write(reinterpret_cast<const char*>(f.tail.data()), f.tail.size());
    std::ofstream state(dir.path / "v2/private" / DiskFileName(Id(41)),
                        std::ios::binary);
    state.write(reinterpret_cast<const char*>(f.state.data()), f.state.size());
  }
  {
    DiskStore store(ledger, dir.path, 100000);
    assert(store.Entries().empty() && store.Stats().rejected_manifests == 1);
    Reject([&] { store.Publish(Id(101), f.manifest, f.buffers); });
    store.ReclaimOrphans();
    store.WaitForReclamation();
    assert(Managed(dir.path) == 0);
    store.Publish(Id(101), f.manifest, f.buffers);
  }
  DiskStore reopened(ledger, dir.path, 100000);
  assert(reopened.Entries().size() == 1 &&
         reopened.Stats().rejected_manifests == 0);
  CheckPublished(reopened, dir.path);
}
void UncertainManifestBarrier() {
  Directory dir;
  Fixture a, b(2);
  {
    DiskStore store(ledger, dir.path, 100000);
    store.Publish(Id(100), a.manifest, a.buffers);
    b.buffers.erase(b.buffers.begin());
    // Two new private payloads: fail the final temporary-directory sync, after
    // B's manifest rename has already become durable.
    fail_sync = 7;
    Reject([&] { store.Publish(Id(101), b.manifest, b.buffers); });
    fail_sync = -1;
    assert(fs::exists(dir.path / "v2/manifests" / DiskFileName(Id(101))));
    assert(store.Entries().size() == 1);
    // The next mutation runs recovery first. A failed recovery barrier must
    // keep publication and retirement blocked.
    fail_sync = 0;
    Reject([&] { (void)store.Retire({1}); });
    fail_sync = -1;
    assert(fs::exists(dir.path / "v2/chunks" / DiskFileName(Id(1))));
    Fixture retry(2);
    retry.manifest.components[0].tail->file = Id(32);
    retry.manifest.components[1].private_state->file = Id(42);
    retry.buffers[1].file = Id(32);
    retry.buffers[2].file = Id(42);
    Reject([&] { store.Publish(Id(102), retry.manifest, retry.buffers); });
    fail_sync = 0;
    store.ReclaimOrphans();
    Reject([&] { store.WaitForReclamation(); });
    fail_sync = -1;
    Reject([&] { (void)store.Retire({1}); });
    Reject([&] { store.Publish(Id(102), retry.manifest, retry.buffers); });
    store.ReclaimOrphans();
    store.WaitForReclamation();
    store.Publish(Id(102), retry.manifest, retry.buffers);
    assert(store.Retire({1}));
    assert(store.Entries().size() == 1);
    CheckPublished(store, dir.path);
  }
  DiskStore reopened(ledger, dir.path, 100000);
  assert(reopened.Entries().size() == 1);
  assert(reopened.Entries()[0].Manifest().checkpoint.value == 2);
  CheckPublished(reopened, dir.path);
}
void RetirementFailure() {
  for (int sync : {0, 1, 2}) {
    Directory dir;
    Fixture f;
    DiskStore store(ledger, dir.path, 100000);
    store.Publish(Id(100), f.manifest, f.buffers);
    fail_sync = sync;
    Reject([&] { (void)store.Retire({1}); });
    fail_sync = -1;
    assert(store.Entries().empty());
    assert(Managed(dir.path) == (sync == 0 ? 28 : 0));
    assert(store.Stats().managed_bytes == Managed(dir.path));
    Fixture retry;
    retry.manifest.components[0].chunks[0].file = Id(51);
    retry.manifest.components[0].tail->file = Id(52);
    retry.manifest.components[1].private_state->file = Id(53);
    retry.buffers[0].file = Id(51);
    retry.buffers[1].file = Id(52);
    retry.buffers[2].file = Id(53);
    // The next publication recovers first, in the live process.
    store.Publish(Id(101), retry.manifest, retry.buffers);
    CheckPublished(store, dir.path);
    assert(store.Entries().size() == 1);
    assert(store.Stats().managed_bytes == Managed(dir.path));
    for (unsigned id : {1, 11, 21})
      assert(!fs::exists(dir.path / "v2/chunks" / DiskFileName(Id(id))) &&
             !fs::exists(dir.path / "v2/private" / DiskFileName(Id(id))));
  }
}
void RetirementUnlinkFailure() {
  for (bool applied : {true, false}) {
    Directory dir;
    Fixture a, b(2);
    DiskStore store(ledger, dir.path, 100000);
    store.Publish(Id(100), a.manifest, a.buffers);
    if (applied)
      unlink_effect_error = true;
    else
      fail_unlink = true;
    Reject([&] { (void)store.Retire({1}); });
    assert(store.Entries().empty());
    assert(!store.Pin({1}));
    // The next publication reclaims A's files before admitting B.
    store.Publish(Id(101), b.manifest, b.buffers);
    CheckPublished(store, dir.path);
    assert(store.Entries().size() == 1);
    assert(store.Stats().managed_bytes == Managed(dir.path));
    assert(!fs::exists(dir.path / "v2/private" / DiskFileName(Id(11))));
  }
}
void ReclamationSyncFailures() {
  for (int sync : {0, 1, 2, 3}) {
    Directory dir;
    DiskStore store(ledger, dir.path, 100000);
    Fixture a, fresh(2);
    short_writes = true;
    fail_write = 1;
    Reject([&] { store.Publish(Id(100), a.manifest, a.buffers); });
    short_writes = false;
    fail_write = -1;
    fresh.manifest.components[0].chunks[0].file = Id(51);
    fresh.buffers[0].file = Id(51);
    fail_sync = sync;
    store.ReclaimOrphans();
    Reject([&] { store.WaitForReclamation(); });
    fail_sync = -1;
    // Fresh IDs avoid incidental name collisions with the partial write.
    Reject([&] { store.Publish(Id(101), fresh.manifest, fresh.buffers); });
    store.ReclaimOrphans();
    store.WaitForReclamation();
    assert(Managed(dir.path) == 0 && store.Stats().managed_bytes == 0);
    store.Publish(Id(101), fresh.manifest, fresh.buffers);
    CheckPublished(store, dir.path);
  }
}
void RestartDeletionCredits() {
  for (int retirement_sync : {0, 1, 2}) {
    Directory dir;
    Fixture f;
    const auto budget = EncodeManifest(f.manifest).size() + 28;
    {
      DiskStore store(ledger, dir.path, budget);
      store.Publish(Id(100), f.manifest, f.buffers);
      fail_sync = retirement_sync;
      Reject([&] { (void)store.Retire({1}); });
      fail_sync = -1;
    }
    events.clear();
    record_io = true;
    {
      DiskStore reopened(ledger, dir.path, budget);
      assert(reopened.Entries().empty());
      assert(reopened.Stats().managed_bytes == Managed(dir.path));
    }
    record_io = false;
    const auto count = events.size();
    assert(count >= 4);
    std::size_t i = count - 4;
    for (auto directory : {"manifests", "chunks", "private", "tmp"})
      assert(events[i++] == "sync:" + (dir.path / "v2" / directory).string());
    // Failure to persist any namespace must prevent a usable store, including
    // after the previous process reported deletion and released its budget.
    for (std::size_t step = count - 4; step < count; ++step) {
      fail_sync = step;
      Reject([&] { DiskStore reopened(ledger, dir.path, budget); });
      fail_sync = -1;
    }
    DiskStore reopened(ledger, dir.path, budget);
    reopened.ReclaimOrphans();
    reopened.WaitForReclamation();
    reopened.Publish(Id(101), f.manifest, f.buffers);
    CheckPublished(reopened, dir.path);
  }
}
void RecoveryAndUnknowns() {
  Directory dir;
  Fixture f;
  {
    DiskStore store(ledger, dir.path, 100000);
    store.Publish(Id(100), f.manifest, f.buffers);
  }
  auto chunks = dir.path / "v2/chunks";
  std::ofstream(chunks / "notes") << "unknown";
  fs::create_directory(chunks / DiskFileName(Id(200)));
  fs::create_symlink(chunks / "notes", chunks / DiskFileName(Id(201)));
  std::ofstream(chunks / DiskFileName(Id(202))) << "hard link";
  fs::create_hard_link(chunks / DiskFileName(Id(202)), chunks / "hard-link");
  std::ofstream(dir.path / "v2/manifests" / DiskFileName(Id(203))) << "invalid";
  std::ofstream(dir.path / "v2/tmp" / DiskFileName(Id(204))) << "temporary";
  DiskStore store(ledger, dir.path, 100000);
  auto pin = store.Pin({1});
  assert(pin);
  store.ReclaimOrphans();
  store.WaitForReclamation();
  CheckPublished(store, dir.path);
  assert(fs::exists(chunks / "notes") &&
         fs::is_directory(chunks / DiskFileName(Id(200))));
  assert(fs::is_symlink(chunks / DiskFileName(Id(201))));
  assert(fs::exists(chunks / DiskFileName(Id(202))));
  assert(!fs::exists(dir.path / "v2/manifests" / DiskFileName(Id(203))));
  assert(fs::is_empty(dir.path / "v2/tmp"));
}
void LedgerFailures() {
  for (auto step : {LedgerStep::kReserve, LedgerStep::kConvert}) {
    bool completed{};
    for (std::size_t attempt = 0; attempt < 20; ++attempt) {
      Directory dir;
      ResourceLedger local{{1ULL << 32, 1ULL << 32, 0, 0}};
      {
        DiskStore store(local, dir.path, 100000);
        Fixture f;
        local.FailAfter(step, attempt);
        try {
          store.Publish(Id(100), f.manifest, f.buffers);
          completed = true;
        } catch (const std::bad_alloc&) {
          assert(store.Entries().empty());
          assert(Managed(dir.path) == 0);
        }
        local.ClearFaults();
      }
      assert(local.Snapshot().ram_bytes == 0);
      if (completed)
        break;
    }
    assert(completed);
  }
}
void WriterEviction() {
  Directory dir;
  DiskStore store(ledger, dir.path, 100000);
  Fixture a, b(2);
  store.Publish(Id(100), a.manifest, a.buffers);
  b.buffers.erase(b.buffers.begin());
  std::promise<void> reached, release, attempted;
  auto released = release.get_future();
  bool held{};
  store.SetCrashHook([&](auto step) {
    if (step == DiskPublicationStep::kPayloadWritten && !held) {
      held = true;
      reached.set_value();
      released.wait();
    }
  });
  std::thread writer([&] { store.Publish(Id(101), b.manifest, b.buffers); });
  reached.get_future().wait();
  std::thread eviction([&] {
    attempted.set_value();
    assert(store.Retire({1}));
  });
  attempted.get_future().wait();
  release.set_value();
  writer.join();
  eviction.join();
  assert(store.Entries().size() == 1 &&
         store.Entries()[0].Manifest().checkpoint.value == 2);
  CheckPublished(store, dir.path);
}
// More payloads than one concurrent sync batch.
struct ManyFixture {
  static constexpr unsigned kChunks = 300;
  std::vector<std::vector<std::uint8_t>> chunks;
  std::vector<std::uint8_t> tail = std::vector<std::uint8_t>(4, 17);
  std::vector<std::uint8_t> state = std::vector<std::uint8_t>(16, 9);
  DiskManifest manifest;
  std::vector<DiskWriteBuffer> buffers;
  ManyFixture() {
    const Rows rows = 2 * kChunks + 1;
    manifest.checkpoint = {1};
    manifest.lineage = {1};
    for (Rows i = 0; i < rows; ++i)
      manifest.tokens.push_back(static_cast<Token>(i + 1));
    DiskComponent appended{{{1}, 1, ComponentKind::kAppendRows, 4, 2, 0},
                           {{1}, rows},
                           {},
                           DiskPayload{Id(1000), 4, DiskChecksum(tail)},
                           {}};
    chunks.reserve(kChunks);
    for (unsigned i = 0; i < kChunks; ++i) {
      chunks.emplace_back(8, static_cast<std::uint8_t>(i));
      chunks.back()[1] = static_cast<std::uint8_t>(i >> 8);
      appended.chunks.push_back({Id(1 + i), 8, DiskChecksum(chunks.back())});
      buffers.push_back({false, Id(1 + i), chunks.back()});
    }
    manifest.components.push_back(std::move(appended));
    manifest.components.push_back(
        {{{2}, 1, ComponentKind::kPrivateState, 0, 0, 16},
         {{2}, rows},
         {},
         {},
         DiskPayload{Id(1001), 16, DiskChecksum(state)}});
    buffers.push_back({true, Id(1000), tail});
    buffers.push_back({true, Id(1001), state});
  }
};
void ManyPayloads() {
  {
    Directory dir;
    DiskStore store(ledger, dir.path, 100000);
    ManyFixture f;
    events.clear();
    record_io = true;
    store.Publish(Id(2000), f.manifest, f.buffers);
    record_io = false;
    CheckPublished(store, dir.path);
    assert(store.Entries().size() == 1);
    assert(store.Stats().managed_bytes == Managed(dir.path));
    assert(fs::is_empty(dir.path / "v2/tmp"));
    // Every payload syncs before the dependency directories. Without range
    // write-back, the write-back cap adds earlier payload syncs.
    const auto payloads = ManyFixture::kChunks + 2;
    const auto tmp = "sync:" + (dir.path / "v2/tmp").string();
    const auto directory =
        std::find(events.begin(), events.end(), tmp) - events.begin();
    assert(static_cast<std::size_t>(directory) >= payloads);
    assert(events.size() == static_cast<std::size_t>(directory) + 6);
    for (std::ptrdiff_t i = 0; i < directory; ++i)
      assert(events[i].starts_with(tmp + "/"));
    auto end = events.begin() + directory;
    std::sort(events.begin(), end);
    assert(std::unique(events.begin(), end) - events.begin() == payloads);
  }
  // A crash during writes, syncs or renames leaves reclaimable orphans.
  for (auto [step, occurrence] :
       {std::pair{DiskPublicationStep::kPayloadWritten, 200},
        std::pair{DiskPublicationStep::kPayloadSynced, 150},
        std::pair{DiskPublicationStep::kPayloadRenamed, 280}}) {
    Directory dir;
    auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
      DiskStore store(ledger, dir.path, 100000);
      ManyFixture f;
      int count{};
      store.SetCrashHook([&](auto s) {
        if (s == step && count++ == occurrence)
          raise(SIGABRT);
      });
      store.Publish(Id(2000), f.manifest, f.buffers);
      _exit(0);
    }
    int status{};
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    DiskStore reopened(ledger, dir.path, 100000);
    assert(reopened.Entries().empty());
    reopened.ReclaimOrphans();
    reopened.WaitForReclamation();
    assert(Managed(dir.path) == 0);
  }
  Directory dir;
  {
    DiskStore store(ledger, dir.path, 100000);
    ManyFixture f;
    // A late sync failure must leave all payloads under temporary names.
    bool renamed = false;
    store.SetCrashHook([&](auto step) {
      if (step == DiskPublicationStep::kPayloadRenamed)
        renamed = true;
    });
    fail_sync = 200;
    Reject([&] { store.Publish(Id(2000), f.manifest, f.buffers); });
    fail_sync = -1;
    assert(!renamed);
    assert(fs::is_empty(dir.path / "v2/chunks"));
    assert(fs::is_empty(dir.path / "v2/private"));
    assert(store.Entries().empty());
    assert(store.Stats().managed_bytes == Managed(dir.path));
  }
  DiskStore store(ledger, dir.path, 100000);
  assert(store.Entries().empty());
  store.ReclaimOrphans();
  store.WaitForReclamation();
  assert(Managed(dir.path) == 0);
  ManyFixture f;
  store.Publish(Id(2000), f.manifest, f.buffers);
  CheckPublished(store, dir.path);
}
void Failures() {
  Fixture f;
  auto total = EncodeManifest(f.manifest).size() + 28;
  {
    Directory dir;
    DiskStore store(ledger, dir.path, total - 1);
    Reject([&] { store.Publish(Id(100), f.manifest, f.buffers); });
    assert(Managed(dir.path) == 0);
  }
  for (int sync = 0; sync < 9; ++sync) {
    Directory dir;
    {
      DiskStore store(ledger, dir.path, total);
      fail_sync = sync;
      Reject([&] { store.Publish(Id(100), f.manifest, f.buffers); });
      fail_sync = -1;
      assert(store.Entries().empty());
      assert(store.Stats().managed_bytes == Managed(dir.path));
    }
    DiskStore store(ledger, dir.path, total);
    CheckPublished(store, dir.path);
    store.ReclaimOrphans();
    store.WaitForReclamation();
    assert(store.Stats().managed_bytes == Managed(dir.path));
  }
  Directory dir;
  DiskStore store(ledger, dir.path, total * 4);
  auto corrupt = f.buffers;
  std::vector<std::uint8_t> bad(8);
  corrupt[0].bytes = bad;
  Reject([&] { store.Publish(Id(100), f.manifest, corrupt); });
  assert(Managed(dir.path) == 0);
  store.Publish(Id(100), f.manifest, f.buffers);
  Reject([&] { store.Publish(Id(100), f.manifest, f.buffers); });
  Fixture conflict(2);
  conflict.manifest.lineage = {2};
  Reject([&] { store.Publish(Id(101), conflict.manifest, conflict.buffers); });
  assert(store.Entries().size() == 1);
  CheckPublished(store, dir.path);
}
}  // namespace
extern "C" int __real_fsync(int);
extern "C" int __wrap_fsync(int fd) {
  auto count = fail_sync.load();
  if (count >= 0 && fail_sync.fetch_sub(1) == 0) {
    errno = EIO;
    return -1;
  }
  if (interrupt_sync.exchange(false)) {
    errno = EINTR;
    return -1;
  }
  if (record_io) {
    std::lock_guard guard(events_mutex);
    events.push_back("sync:" + FdPath(fd));
  }
  return __real_fsync(fd);
}
extern "C" ssize_t __real_write(int, const void*, size_t);
extern "C" ssize_t __wrap_write(int fd, const void* buffer, size_t bytes) {
  if (fail_write >= 0 && fail_write.fetch_sub(1) == 0) {
    errno = ENOSPC;
    return -1;
  }
  if (short_writes)
    bytes = std::min(bytes, std::size_t{2});
  return __real_write(fd, buffer, bytes);
}
extern "C" int __real_unlinkat(int, const char*, int);
extern "C" int __wrap_unlinkat(int fd, const char* name, int flags) {
  if (fail_unlink.exchange(false)) {
    errno = EIO;
    return -1;
  }
  if (record_io) {
    std::lock_guard guard(events_mutex);
    events.push_back("unlink:" + FdPath(fd) + "/" + name);
  }
  auto result = __real_unlinkat(fd, name, flags);
  if (unlink_effect_error.exchange(false) && result == 0) {
    errno = EIO;
    return -1;
  }
  return result;
}
struct Idle final : Stream {
  TransferResult Synchronize() noexcept override {
    return TransferResult::kSucceeded;
  }
};
struct Done final : CompletionSignal {
  bool Ready() const noexcept override { return true; }
  TransferResult Wait() noexcept override { return TransferResult::kSucceeded; }
};
// A publication fails midway (ENOSPC on its second payload). Its partial
// bytes are reclaimed by the next publication in the same process instead of
// staying counted against the budget until a restart.
void LiveOrphanReclamation() {
  Directory dir;
  Fixture a, b(2), fresh(3);
  b.buffers.erase(b.buffers.begin());
  fresh.buffers.erase(fresh.buffers.begin());
  const auto a_bytes = EncodeManifest(a.manifest).size() + 28;
  const auto fresh_bytes = EncodeManifest(fresh.manifest).size() + 20;
  DiskStore store(ledger, dir.path, a_bytes + fresh_bytes);
  store.Publish(Id(100), a.manifest, a.buffers);
  fail_write = 1;
  Reject([&] { store.Publish(Id(101), b.manifest, b.buffers); });
  fail_write = -1;
  // The partial tail is still counted: without reclamation the exact-fit
  // publication below would be refused for capacity.
  assert(store.Stats().managed_bytes == a_bytes + 4);
  assert(store.Stats().managed_bytes == Managed(dir.path));
  store.Publish(Id(102), fresh.manifest, fresh.buffers);
  assert(store.Entries().size() == 2);
  assert(store.Stats().managed_bytes == a_bytes + fresh_bytes);
  assert(store.Stats().managed_bytes == Managed(dir.path));
  assert(fs::is_empty(dir.path / "v2/tmp"));
  CheckPublished(store, dir.path);
  // A failed reclamation waits out its retry interval instead of rescanning
  // on every attempt; an explicit reclamation still runs at once. Retiring
  // the fresh checkpoint makes room, so the next write really starts.
  assert(store.Retire({3}));
  fail_write = 1;
  Fixture c(4);
  c.buffers.erase(c.buffers.begin());
  Reject([&] { store.Publish(Id(103), c.manifest, c.buffers); });
  fail_write = -1;
  fail_sync = 0;
  Reject([&] { (void)store.Retire({1}); });
  fail_sync = -1;
  Reject([&] { (void)store.Retire({1}); });
  store.ReclaimOrphans();
  store.WaitForReclamation();
  assert(store.Retire({1}));
  assert(store.Stats().managed_bytes == Managed(dir.path));
  CheckPublished(store, dir.path);
}
void SyncFailureAfterSourcesRead() {
  // A payload sync fails after every source was read: the job fails once,
  // without a retry, and its device sources (a held slot) were already
  // returned when the failure is reported.
  Directory dir;
  ResourceLedger local{{1 << 22, 1 << 21, 64, 4096}};
  DiskStore disk(local, dir.path, 100000);
  StreamedStore store(
      local, disk, 64,
      [](std::size_t bytes) {
        auto buffer = std::make_shared<std::vector<std::uint8_t>>(bytes);
        return StagingAllocation{buffer, *buffer};
      },
      [] { return std::make_unique<Idle>(); });
  Fixture f;
  auto hold = std::make_shared<int>(0);
  const std::weak_ptr<int> held = hold;
  std::atomic<int> reads{};
  std::vector<PersistenceSource> sources;
  for (const auto& buffer : f.buffers)
    sources.emplace_back(
        buffer.private_file, buffer.file, buffer.bytes.size(), 1, hold,
        [&, bytes = buffer.bytes](std::uint64_t offset,
                                  std::span<std::byte> destination, Stream&) {
          ++reads;
          std::memcpy(destination.data(), bytes.data() + offset,
                      destination.size());
          return Completion(std::make_unique<Done>());
        });
  hold.reset();
  std::atomic<bool> reported{}, returned{};
  PersistenceQueue queue(
      local, store, 1, 1 << 20, [] { return true; },
      [&](CheckpointId, bool succeeded, const TransferTiming&) {
        reported = !succeeded;
        returned = held.expired();
      },
      {}, std::chrono::milliseconds(500));
  fail_sync = 0;  // The first sync is the first payload's, after the reads.
  assert(queue.TrySubmit(
      PersistenceJob(local, Id(100), f.manifest, std::move(sources))));
  queue.Drain();
  fail_sync = -1;
  assert(reported && returned);
  assert(reads == 3);  // Each payload was read once: no retry.
  const auto stats = queue.Stats();
  assert(stats.failed == 1 && stats.completed == 0);
  assert(disk.Entries().empty());
}
int main() {
  const rlimit no_core{0, 0};
  assert(setrlimit(RLIMIT_CORE, &no_core) == 0);
  Crashes();
  SharingAndPins();
  WriterEviction();
  Failures();
  ManyPayloads();
  RetirementFailure();
  RetirementUnlinkFailure();
  ReclamationSyncFailures();
  RestartDeletionCredits();
  UncertainManifestBarrier();
  RejectedStartupBarrier();
  RecoveryAndUnknowns();
  LedgerFailures();
  IoOrderingAndShortWrites();
  SyncFailureAfterSourcesRead();
  LiveOrphanReclamation();
}
