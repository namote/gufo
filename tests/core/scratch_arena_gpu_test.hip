// GPU checks of transient pass scratch on HIP virtual memory
// (src/core/hip/scratch_arena*): carved ranges are usable by kernels only
// while mapped, keep their contents within a mapping, map and release
// repeatedly, and the reservation bounds Take. Ported from upstream #1265's
// tests/mem/scratch_arena_test.cpp (no resident ranges here).
//
// The remap stress (upstream #1308/#1429 evidence) maps, clears and writes
// the arena many times, as a wide pass does, through a backend that also maps
// every new page at a never-used witness address. After each map, a kernel
// must read the clear (zeros) through the arena, and the witness must hold
// what a kernel then wrote through the arena: a stale translation would read
// and write the freed previous page instead. There is deliberately no mode
// without the flush: its stale writes would land in memory the driver has
// freed, which another process (a production server) may own by then.
// Upstream measured that most unflushed remaps go stale beside another busy
// GPU process; run this beside one (a serving model, or a decode loop in a
// second process) for the strongest check. There is no positive control: 0
// stale rounds cannot prove the flush (rather than, say, the witness mapping
// calls) refreshed the translations; it shows only that the arena's own path
// reaches its new pages.
#include <hip/hip_runtime.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/scratch_arena.hpp"

namespace {

using gufo::hip::ScratchArena;

constexpr std::size_t kPage = ScratchArena::kPage;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

__global__ void Fill(std::uint32_t* data, std::size_t words,
                     std::uint32_t salt) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    data[i] = salt ^ static_cast<std::uint32_t>(i * 2654435761u);
}

void FillWords(void* data, std::size_t bytes, std::uint32_t salt) {
  Fill<<<256, 256>>>(static_cast<std::uint32_t*>(data), bytes / 4, salt);
  Check(hipGetLastError(), "fill launch");
  Check(hipDeviceSynchronize(), "fill");
}

__global__ void CountNonZero(const std::uint32_t* data, std::size_t words,
                             unsigned long long* count) {
  unsigned long long local = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    local += data[i] != 0;
  if (local)
    atomicAdd(count, local);
}

__global__ void CountMismatch(const std::uint32_t* data, std::size_t words,
                              std::uint32_t salt, unsigned long long* count) {
  unsigned long long local = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    local += data[i] != (salt ^ static_cast<std::uint32_t>(i * 2654435761u));
  if (local)
    atomicAdd(count, local);
}

bool Matches(const void* data, std::size_t bytes, std::uint32_t salt) {
  std::vector<std::uint32_t> host(bytes / 4);
  Check(hipMemcpy(host.data(), data, bytes, hipMemcpyDeviceToHost), "read");
  for (std::size_t i = 0; i < host.size(); ++i)
    if (host[i] != (salt ^ static_cast<std::uint32_t>(i * 2654435761u)))
      return false;
  return true;
}

void Require(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

// HIP virtual memory like VmmScratchPages(), plus a witness mapping of every
// new page at the next never-used slot of a large reservation (never-used
// addresses are not affected by stale translations: upstream fresh.txt).
class WitnessPages final : public ScratchArena::Pages {
public:
  WitnessPages(int device, std::size_t witness_bytes)
      : witness_bytes_(witness_bytes) {
    prop_.type = hipMemAllocationTypePinned;
    prop_.location.type = hipMemLocationTypeDevice;
    prop_.location.id = device;
    access_.location = prop_.location;
    access_.flags = hipMemAccessFlagsProtReadWrite;
    Check(hipMemAddressReserve(&witness_, witness_bytes_, kPage, nullptr, 0),
          "witness reservation");
  }
  ~WitnessPages() override {
    (void)hipMemAddressFree(witness_, witness_bytes_);
  }
  void* Reserve(std::size_t bytes, std::string*) override {
    void* base = nullptr;
    Check(hipMemAddressReserve(&base, bytes, kPage, nullptr, 0), "reserve");
    return base;
  }
  void Free(void* base, std::size_t bytes) noexcept override {
    (void)hipMemAddressFree(base, bytes);
  }
  bool Map(void* at, std::size_t bytes, std::uint64_t* handle,
           std::string*) override {
    Require(next_ + bytes <= witness_bytes_, "witness slots left");
    hipMemGenericAllocationHandle_t pages{};
    Check(hipMemCreate(&pages, bytes, &prop_, 0), "create");
    Check(hipMemMap(at, bytes, 0, pages, 0), "map");
    Check(hipMemSetAccess(at, bytes, &access_, 1), "access");
    auto* witness = static_cast<std::uint8_t*>(witness_) + next_;
    Check(hipMemMap(witness, bytes, 0, pages, 0), "witness map");
    Check(hipMemSetAccess(witness, bytes, &access_, 1), "witness access");
    witness_at_ = witness;
    witness_size_ = bytes;
    next_ += bytes;
    *handle =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pages));
    return true;
  }
  void Unmap(void* at, std::size_t bytes,
             std::uint64_t handle) noexcept override {
    (void)hipMemUnmap(at, bytes);
    // Never reused, so the witness slot needs no flush either.
    (void)hipMemUnmap(witness_at_, witness_size_);
    (void)hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(
        static_cast<std::uintptr_t>(handle)));
  }
  bool FlushTranslations() noexcept override {
    ++flushes_;
    return gufo::hip::FlushDeviceTranslations();
  }
  [[nodiscard]] void* witness() const noexcept { return witness_at_; }
  [[nodiscard]] std::size_t flushes() const noexcept { return flushes_; }

private:
  std::size_t witness_bytes_;
  hipMemAllocationProp prop_{};
  hipMemAccessDesc access_{};
  void* witness_{};
  std::size_t next_{};
  void* witness_at_{};
  std::size_t witness_size_{};
  std::size_t flushes_{};
};

// Returns the rounds in which the arena read or wrote a stale page.
int RemapStress(int rounds) {
  constexpr std::size_t kBytes = 9 * kPage;
  // WitnessPages keeps one witness: the arena must map one run.
  static_assert(kBytes <= ScratchArena::kMaxRunBytes);
  auto owned = std::make_unique<WitnessPages>(
      0, static_cast<std::size_t>(rounds) * kBytes);
  auto* pages = owned.get();
  std::string error;
  auto arena = ScratchArena::Reserve(std::move(owned), kBytes, &error);
  Require(arena != nullptr, "stress reservation");
  auto* rows = static_cast<std::uint32_t*>(arena->Take(kBytes, &error));
  Require(rows != nullptr, "stress carve");
  unsigned long long* counts = nullptr;
  Check(hipMalloc(&counts, 2 * sizeof(unsigned long long)), "counts");
  hipStream_t stream{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  constexpr std::size_t kWords = kBytes / 4;
  int stale = 0;
  for (int round = 0; round < rounds; ++round) {
    Require(arena->MapTransient(&error), "stress map");
    const auto salt = static_cast<std::uint32_t>(0x9e3779b9u * (round + 1));
    // As AcquireWidePasses(): clear the new pages, then run the pass.
    Check(hipMemsetAsync(rows, 0, kBytes, stream), "clear");
    Check(hipMemsetAsync(counts, 0, 2 * sizeof(unsigned long long), stream),
          "zero counts");
    CountNonZero<<<256, 256, 0, stream>>>(rows, kWords, counts);
    Fill<<<256, 256, 0, stream>>>(rows, kWords, salt);
    CountMismatch<<<256, 256, 0, stream>>>(
        static_cast<const std::uint32_t*>(pages->witness()), kWords, salt,
        counts + 1);
    Check(hipGetLastError(), "stress launch");
    unsigned long long host[2]{};
    Check(hipMemcpyAsync(host, counts, sizeof(host), hipMemcpyDeviceToHost,
                         stream),
          "read counts");
    Check(hipStreamSynchronize(stream), "stress round");
    if (host[0] != 0 || host[1] != 0)
      ++stale;
    // As ReleaseWidePasses(): drain, then unmap.
    arena->ReleaseTransient();
  }
  Require(pages->flushes() == static_cast<std::size_t>(rounds - 1),
          "one flush per remap");
  arena.reset();
  Check(hipStreamDestroy(stream), "stream destroy");
  Check(hipFree(counts), "counts free");
  return stale;
}

}  // namespace

int main() {
  Check(hipSetDevice(0), "device");
  std::string reason;
  auto pages = gufo::hip::VmmScratchPages(0, &reason);
  if (!pages) {
    // Callers then never run wide passes; nothing else to check.
    std::printf("scratch_arena_gpu_test: no virtual memory (%s)\n",
                reason.c_str());
    return 0;
  }
  std::string error;
  auto arena = ScratchArena::Reserve(std::move(pages), 300 * kPage, &error);
  Require(arena != nullptr, "reservation");

  auto* a = static_cast<std::uint8_t*>(arena->Take(3 * kPage, &error));
  auto* b = static_cast<std::uint8_t*>(arena->Take(200 * kPage, &error));
  Require(a != nullptr && b != nullptr, "carve");
  Require(reinterpret_cast<std::uintptr_t>(b) % kPage == 0, "alignment");
  Require(arena->transient_bytes() == 203 * kPage, "transient bytes");

  for (std::uint32_t round = 0; round < 3; ++round) {
    Require(arena->MapTransient(&error), "map");
    Require(arena->MapTransient(&error), "map again");
    FillWords(a, 3 * kPage, 10 + round);
    FillWords(b, 200 * kPage, 20 + round);
    Require(Matches(a, 3 * kPage, 10 + round), "first range contents");
    Require(Matches(b, 200 * kPage, 20 + round),
            "second range contents across mapping runs");
    arena->ReleaseTransient();
    Require(!arena->transient_mapped(), "released");
  }
  Require(arena->Take(98 * kPage, &error) == nullptr, "reservation bound");
  arena.reset();

  constexpr int kRounds = 300;
  const int stale = RemapStress(kRounds);
  std::printf("scratch_arena_gpu_test: remap stress: %d of %d rounds stale\n",
              stale, kRounds);
  Require(stale == 0, "remapped scratch reached its new pages every round");
  std::puts("scratch_arena_gpu_test: PASS");
  return 0;
}
