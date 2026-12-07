#include "src/core/hip/weight_upload.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/pinned_upload.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/core/weights/reencode.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kAlignment = 4096;
constexpr std::size_t kChunkBytes = 16ULL << 20;
constexpr std::size_t kReaders = 16;

hipError_t CopyChunk(void* destination, const void* source, std::size_t bytes,
                     hipStream_t stream) {
  const auto status =
      WeightUpload::CopyHost(destination, source, bytes, stream);
  return status == hipSuccess ? hipStreamSynchronize(stream) : status;
}

}  // namespace

hipError_t WeightUpload::RegisterReadOnly(void* source, std::size_t bytes,
                                          void** device) {
  auto status = hipHostRegister(
      source, bytes, hipHostRegisterMapped | hipHostRegisterReadOnly);
  if (status != hipSuccess)
    return status;
  status = hipHostGetDevicePointer(device, source, 0);
  if (status != hipSuccess)
    (void)hipHostUnregister(source);
  return status;
}

hipError_t WeightUpload::CopyHost(void* destination, const void* source,
                                  std::size_t bytes,
                                  std::optional<hipStream_t> stream) {
  return stream ? hipMemcpyAsync(destination, source, bytes,
                                 hipMemcpyHostToDevice, *stream)
                : hipMemcpy(destination, source, bytes, hipMemcpyHostToDevice);
}

namespace {

void CheckCopy(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

}  // namespace

PinnedUpload::PinnedUpload(hipStream_t stream, std::size_t bytes,
                           std::size_t slots, Pin pin)
    : stream_(stream), capacity_(bytes), slots_(slots), pin_(pin) {
  if (!bytes || !slots)
    throw std::invalid_argument("empty pinned upload staging");
  try {
    for (auto& slot : slots_) {
      CheckCopy(pin == Pin::kLongTerm
                    ? allocations_.Allocate(&slot.host, bytes)
                    : hipHostMalloc(&slot.host, bytes, hipHostMallocDefault));
      if (slots > 1)
        CheckCopy(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming));
    }
  } catch (...) {
    Release();
    throw;
  }
}

PinnedUpload::~PinnedUpload() {
  // A failed event record may still leave a transfer in flight.
  (void)hipStreamSynchronize(stream_);
  Release();
}

void PinnedUpload::Release() noexcept {
  for (auto& slot : slots_) {
    if (slot.done)
      (void)hipEventDestroy(slot.done);
    if (pin_ == Pin::kHip && slot.host)
      (void)hipHostFree(slot.host);
  }
}

void PinnedUpload::Copy(void* destination, const void* source,
                        std::size_t bytes) {
  auto* out = static_cast<std::byte*>(destination);
  const auto* in = static_cast<const std::byte*>(source);
  for (std::size_t offset = 0, i = 0; offset < bytes;
       i = (i + 1) % slots_.size()) {
    auto& slot = slots_[i];
    const auto count = std::min(capacity_, bytes - offset);
    if (slot.done)
      CheckCopy(hipEventSynchronize(slot.done));
    std::memcpy(slot.host, in + offset, count);
    CheckCopy(WeightUpload::CopyHost(out + offset, slot.host, count, stream_));
    CheckCopy(slot.done ? hipEventRecord(slot.done, stream_)
                        : hipStreamSynchronize(stream_));
    offset += count;
  }
}

struct WeightUpload::State {
  struct Shard {
    platform::PlatformFile fd{platform::kInvalidFile};
    std::uint64_t size{0};
    /// The shard's mapped address (CopyMapped); never read.
    const void* mapping{nullptr};
  };
  struct Slot {
    void* buffer{nullptr};
    hipStream_t stream{nullptr};
    // One unbuffered description per reader, reopened when the reader moves
    // to another shard: independent file objects keep concurrent readers off
    // one synchronous handle.
    platform::PlatformFile direct{platform::kInvalidFile};
    std::uint32_t direct_shard{0xffffffffu};
  };
  struct Task {
    std::uint32_t shard;
    std::uint64_t offset;
    std::size_t size;
    void* destination;
  };

  std::vector<Shard> shards;
  HostAllocations host_allocations;
  std::array<Slot, kReaders> slots{};
  std::vector<std::jthread> readers;
  std::mutex mutex;
  std::condition_variable changed;
  std::deque<Task> queue;
  std::size_t pending{0};
  bool stopping{false};
  std::string failure;

  ~State() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    changed.notify_all();
    // Workers finish queued and in-flight copies before their buffers or the
    // caller's destinations can be freed, even on a failed upload.
    readers.clear();
    for (auto& slot : slots) {
      platform::CloseFile(slot.direct);
      if (slot.stream != nullptr) {
        (void)hipStreamDestroy(slot.stream);
      }
    }
    for (const auto& shard : shards) {
      platform::CloseFile(shard.fd);
    }
  }

  bool Status(std::string* error) const {
    if (!failure.empty() && error != nullptr) {
      *error = failure;
    }
    return failure.empty();
  }

  void Fail(std::string message) {
    // Caller holds mutex (or workers have not started yet).
    if (failure.empty()) {
      failure = std::move(message);
    }
    pending -= queue.size();
    queue.clear();
    changed.notify_all();
  }

  std::string Transfer(const Task& task, Slot& slot) {
    const auto& shard = shards[task.shard];
    const void* payload = slot.buffer;
    std::error_code ec;
    bool read = false;
    // Each reader keeps an unbuffered description of the shard it reads, so
    // concurrent readers never queue on one synchronous handle: Windows
    // serializes synchronous I/O per file object, not per process.
    if (slot.direct_shard != task.shard) {
      platform::CloseFile(slot.direct);
      slot.direct = platform::kInvalidFile;
      slot.direct_shard = task.shard;
    }
    if (!platform::FileValid(slot.direct)) {
      slot.direct = platform::ReopenUnbuffered(shard.fd);
    }
    if (platform::FileValid(slot.direct)) {
      const auto begin = task.offset & ~(kAlignment - 1);
      const auto skip = static_cast<std::size_t>(task.offset - begin);
      const auto length =
          (skip + task.size + kAlignment - 1) & ~(kAlignment - 1);
      read = platform::ReadFullyAt(slot.direct, begin, slot.buffer, length,
                                   skip + task.size, ec);
      payload = static_cast<const char*>(slot.buffer) + skip;
    }
    if (!read) {
      // A failed unbuffered read retries through the buffered descriptor,
      // which reports its own error. Some filesystems accept unbuffered opens
      // but reject aligned reads, and Windows refuses an unbuffered read with
      // ERROR_NO_SYSTEM_RESOURCES when it cannot lock the pages in memory.
      ec = {};
      if (!platform::ReadFullyAt(shard.fd, task.offset, slot.buffer, task.size,
                                 task.size, ec)) {
        return "shard read failed: " + ec.message();
      }
      payload = slot.buffer;
      platform::Advise(shard.fd, platform::AdviseHint::kDontNeed, task.offset,
                       task.size);
    }
    const auto status =
        CopyChunk(task.destination, payload, task.size, slot.stream);
    if (status != hipSuccess) {
      return "weight upload failed: " + std::string(hipGetErrorString(status));
    }
    return {};
  }

  void Run(Slot& slot) {
    for (;;) {
      Task task{};
      {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return stopping || !queue.empty(); });
        if (queue.empty()) {
          return;
        }
        task = queue.front();
        queue.pop_front();
        changed.notify_all();
      }
      auto error = Transfer(task, slot);
      {
        std::lock_guard lock(mutex);
        --pending;
        if (!error.empty()) {
          Fail(std::move(error));
        }
      }
      changed.notify_all();
    }
  }
};

WeightUpload::WeightUpload() : state_(std::make_unique<State>()) {}
WeightUpload::~WeightUpload() = default;

bool WeightUpload::LoadStaged(const std::filesystem::path& path,
                              std::uint64_t offset, std::uint64_t bytes,
                              int device, hipStream_t stream,
                              std::span<std::byte> staging,
                              const std::function<bool()>& cancelled,
                              core::hip::DeviceBuffer<>& destination,
                              std::string* error) {
  const auto fail = [&](const std::string& reason) {
    if (error)
      *error = path.string() + ": " + reason;
    return false;
  };
  if (staging.empty() || bytes > SIZE_MAX || bytes > UINT64_MAX - offset)
    return fail("invalid staged weight extent");
  std::string message;
  struct File {
    platform::PlatformFile handle;
    ~File() { platform::CloseFile(handle); }
  } file{platform::OpenReadFile(path, &message)};
  if (!platform::FileValid(file.handle))
    return fail(message);
  auto status = hipSetDevice(device);
  if (status != hipSuccess)
    return fail(hipGetErrorString(status));
  core::hip::DeviceBuffer<> buffer;
  if (!buffer.Allocate(static_cast<std::size_t>(bytes), error))
    return false;
  for (std::size_t copied = 0; copied < buffer.bytes();) {
    if (cancelled())
      return fail("weight load cancelled");
    const auto count = std::min(staging.size(), buffer.bytes() - copied);
    std::error_code ec;
    if (!platform::ReadFullyAt(file.handle, offset + copied, staging.data(),
                               count, count, ec))
      return fail("shard read failed: " + ec.message());
    status = CopyChunk(buffer.get() + copied, staging.data(), count, stream);
    if (status != hipSuccess)
      return fail(hipGetErrorString(status));
    copied += count;
  }
  destination = std::move(buffer);
  return true;
}

std::unique_ptr<WeightUpload> WeightUpload::Create(
    std::span<const core::GgufMappedRegion> regions, std::string* error) {
  std::unique_ptr<WeightUpload> uploader(new WeightUpload());
  auto& s = *uploader->state_;
  for (const auto& region : regions) {
    auto& shard = s.shards.emplace_back();
    shard.fd = platform::DuplicateFile(region.file_descriptor);
    std::error_code ec;
    platform::FileInfo info{};
    if (!platform::FileValid(shard.fd) ||
        !platform::Stat(shard.fd, &info, ec) || info.size == 0 ||
        info.size != region.size) {
      s.Fail("cannot read the mapped GGUF shard");
      s.Status(error);
      return nullptr;
    }
    shard.size = info.size;
    shard.mapping = region.data;
  }
  for (auto& slot : s.slots) {
    if (s.host_allocations.Allocate(&slot.buffer, kChunkBytes + kAlignment) !=
            hipSuccess ||
        hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking) !=
            hipSuccess) {
      s.Fail("weight upload staging allocation failed");
      s.Status(error);
      return nullptr;
    }
  }
  try {
    for (auto& slot : s.slots) {
      s.readers.emplace_back([&s, &slot] { s.Run(slot); });
    }
  } catch (const std::system_error& e) {
    std::lock_guard lock(s.mutex);
    s.Fail("weight upload worker creation failed: " + std::string(e.what()));
    s.Status(error);
    return nullptr;
  }
  return uploader;
}

bool WeightUpload::Copy(std::uint32_t shard, std::uint64_t offset,
                        std::size_t size, void* device, std::string* error) {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  if (shard >= s.shards.size() || offset > s.shards[shard].size ||
      size > s.shards[shard].size - offset || (size != 0 && !device)) {
    s.Fail("weight upload range is outside its shard");
  }
  std::size_t done = 0;
  while (s.Status(error) && done < size) {
    s.changed.wait(lock, [&] {
      return !s.failure.empty() || s.queue.size() < 2 * kReaders;
    });
    if (!s.Status(error)) {
      break;
    }
    const auto count = std::min(size - done, kChunkBytes);
    s.queue.push_back(
        {shard, offset + done, count, static_cast<char*>(device) + done});
    ++s.pending;
    done += count;
    s.changed.notify_all();
  }
  return s.Status(error);
}

bool WeightUpload::CopyMapped(const void* source, std::size_t size,
                              void* device, std::string* error) {
  const auto address = reinterpret_cast<std::uintptr_t>(source);
  for (std::size_t i = 0; i < state_->shards.size(); ++i) {
    const auto& shard = state_->shards[i];
    const auto base = reinterpret_cast<std::uintptr_t>(shard.mapping);
    if (shard.mapping != nullptr && address >= base &&
        address - base < shard.size) {
      return Copy(static_cast<std::uint32_t>(i), address - base, size, device,
                  error);
    }
  }
  if (error)
    *error = "weight upload source is outside its mappings";
  return false;
}

bool WeightUpload::Put(Source source, std::size_t bytes, void* destination,
                       std::string* error) {
  if (source.file)
    return source.file->Copy(source.shard, source.offset, bytes, destination,
                             error);
  const auto status = CopyHost(destination, source.data, bytes);
  if (status != hipSuccess && error)
    *error = hipGetErrorString(status);
  return status == hipSuccess;
}

bool WeightUpload::PutRows(Source source, core::GgmlType stored,
                           core::GgmlType resident, std::size_t rows,
                           std::size_t columns, void* destination,
                           std::string* error, std::size_t destination_stride) {
  using core::GgmlType;
  using namespace core::weights;
  const auto fail = [&](std::string message) {
    if (error)
      *error = std::move(message);
    return false;
  };
  const auto in_stride = UploadedRowBytes(stored, columns);
  const auto packed = UploadedRowBytes(resident, columns);
  const auto out_stride = destination_stride ? destination_stride : packed;
  if (out_stride < packed ||
      (out_stride != packed && (resident != GgmlType::kF16 || out_stride % 2)))
    return fail("unsupported destination row stride");
  if ((!source.file && !source.data) || !destination || !rows || !in_stride ||
      !out_stride || rows > SIZE_MAX / std::max(in_stride, out_stride))
    return fail("invalid encoded weight shape");
  if (stored == resident && out_stride == packed)
    return Put(source, rows * in_stride, destination, error);

  const bool to_q8 = resident == GgmlType::kQ8_0 && CanEncodeQ8_0(stored);
  if (!to_q8 && ((resident != GgmlType::kBF16 && resident != GgmlType::kF16 &&
                  resident != GgmlType::kF32) ||
                 !quant::IsSupported(stored)))
    return fail("unsupported weight conversion");
  platform::PlatformFile fd = platform::kInvalidFile;
  if (source.file) {
    const auto& shards = source.file->state_->shards;
    if (source.shard >= shards.size() ||
        source.offset > shards[source.shard].size ||
        rows * in_stride > shards[source.shard].size - source.offset)
      return fail("weight conversion exceeds its shard");
    fd = shards[source.shard].fd;
  }
  // Keep the scratch bounded even for expansion from a block format.
  constexpr std::size_t chunk_bytes = 64U << 20;
  const auto chunk = std::min(
      rows,
      std::max<std::size_t>(1, chunk_bytes / std::max(in_stride, out_stride)));
  std::vector<std::uint8_t> input(
      fd == platform::kInvalidFile ? 0 : chunk * in_stride);
  std::vector<std::uint8_t> output(chunk * out_stride);
  const auto workers = std::clamp(std::thread::hardware_concurrency(), 1U, 16U);
  for (std::size_t first = 0; first < rows; first += chunk) {
    const auto count = std::min(chunk, rows - first);
    const auto bytes = count * in_stride;
    const auto offset = source.offset + first * in_stride;
    const std::uint8_t* in;
    if (fd != platform::kInvalidFile) {
      std::error_code ec;
      if (!platform::ReadFullyAt(fd, offset, input.data(), bytes, bytes, ec))
        return fail("weight read failed: " + ec.message());
      in = input.data();
      (void)platform::Advise(fd, platform::AdviseHint::kDontNeed, offset,
                             bytes);
    } else {
      in = static_cast<const std::uint8_t*>(source.data) + first * in_stride;
    }
    if (to_q8) {
      EncodeRowsQ8_0Parallel(stored, in, in_stride, count, columns,
                             output.data(), workers);
    } else {
      DecodeFloatRows(stored, resident, in, in_stride, count, columns,
                      output.data(), out_stride,
                      resident == GgmlType::kF16 ? workers : 1);
    }
    if (!Put({output.data()}, count * out_stride,
             static_cast<std::uint8_t*>(destination) + first * out_stride,
             error))
      return false;
  }
  return true;
}

bool WeightUpload::Finish(std::string* error) {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  s.changed.wait(lock, [&] { return s.pending == 0; });
  return s.Status(error);
}

}  // namespace gufo::hip
