#include "src/models/qwen4exp/ngram.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "src/core/platform/fs.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/quant/exl3/format.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/reencode.hpp"

namespace gufo::models::qwen4exp {
namespace {

constexpr std::size_t kPage = 4096;
// Next-chunk prefetch hides later gathers behind the current transformer
// pass, but a prefill's first chunk waits for its own gather. Readers block
// in `pread`, so the pool sets that gather's queue depth.
constexpr std::size_t kWorkers = 128;
constexpr std::size_t kReadBatch = 8;
constexpr std::size_t kBatchJobs = 1024;
constexpr std::size_t kCacheBytes = 128 * 1024 * 1024;
// An idle SSD leaves its active power state (upstream #1459): on a WD SN7100
// a 4 KiB direct read took 0.15 ms up to 24 ms after the previous one and
// 0.95 ms from 33 ms on. A decode step is longer than that, so every token's
// gather paid the wake-up while the GPU had already finished the layers
// before the PLE. While decode-sized gathers keep arriving, one page is read
// at this interval; the reads stop kWarmWindow after the last gather.
constexpr auto kWarmInterval = std::chrono::milliseconds(10);
constexpr auto kWarmWindow = std::chrono::milliseconds(250);

}  // namespace

void HashNgramRows(const Config& c, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows) {
  const std::uint32_t n = c.ple_ngram_size;
  const std::int64_t eos = c.ple_eos_token;
  std::array<std::uint64_t, Config::kMaxPleNgram> ctx{};
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    // The token's own EOS does not cut its context, only an older one does.
    ctx[0] = static_cast<std::uint64_t>(tokens[i]);
    bool cut = false;
    for (std::uint32_t s = 1; s < n; ++s) {
      const std::int32_t t = cut ? NgramHistory::kNone : history.prev[s - 1];
      cut = cut || t < 0 || t == eos;
      ctx[s] = static_cast<std::uint64_t>(cut ? eos : t);
    }
    std::uint32_t* out = rows.data() + i * c.ple_heads;
    for (std::uint32_t order = 2; order <= n; ++order) {
      std::uint64_t mixed = ctx[0] * c.ple_multipliers[0];
      for (std::uint32_t j = 1; j < order; ++j) {
        mixed ^= ctx[j] * c.ple_multipliers[j];
      }
      const std::uint32_t base = (order - 2) * c.ple_heads_per_ngram;
      for (std::uint32_t g = 0; g < c.ple_heads_per_ngram; ++g) {
        const std::uint32_t h = base + g;
        out[h] = static_cast<std::uint32_t>(mixed % c.ple_head_vocab[h]) +
                 c.ple_head_offsets[h];
      }
    }
    for (std::size_t s = history.prev.size(); s-- > 1;) {
      history.prev[s] = history.prev[s - 1];
    }
    history.prev[0] = tokens[i];
  }
}

NgramTable::~NgramTable() {
  (void)WaitRead();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  warm_.notify_all();
  for (auto& w : workers_) {
    w.join();
  }
  if (warmer_.joinable()) {
    warmer_.join();
  }
  if (file_ != platform::kInvalidFile) {
    platform::CloseFile(file_);
  }
  for (const auto file : segment_files_)
    platform::CloseFile(file);
}

std::unique_ptr<NgramTable> NgramTable::Open(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::GgmlType type, std::string* error_msg) {
  const auto* layout = core::weights::ResolveNgramRow(type, row_dim);
  if (!layout) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported n-gram table format";
    }
    return nullptr;
  }
  auto t =
      Prepare(file, file_offset, rows, row_dim, layout->decode,
              std::size_t{row_dim / layout->block} * layout->bytes, error_msg);
  if (t)
    t->Start();
  return t;
}

std::unique_ptr<NgramTable> NgramTable::Prepare(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::weights::NgramRowDecoder decode,
    std::size_t row_bytes, std::string* error_msg) {
  std::unique_ptr<NgramTable> t(new NgramTable());
  t->decode_ = decode;
  t->row_dim_ = row_dim;
  t->row_bytes_ = row_bytes;
  t->cache_count_ = std::bit_floor(kCacheBytes / t->row_bytes_);
  t->cache_sets_ = std::make_unique<CacheSet[]>((t->cache_count_ + 1) / 2);
  t->cache_rows_.resize(t->cache_count_ * t->row_bytes_);
  t->rows_ = rows;
  t->base_offset_ = file_offset;
  // Linux direct I/O avoids retaining every touched row in the page cache;
  // Windows uses cached concurrent reads of the otherwise mapped model.
  // When the platform cannot provide it, rows read buffered through a
  // duplicate: the table always owns the handle it closes.
  t->file_ = platform::ReopenRandomReadFile(file, t->direct_);
  if (!platform::FileValid(t->file_)) {
    t->file_ = platform::DuplicateFile(file);
  }
  if (t->file_ == platform::kInvalidFile) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open bound n-gram table";
    }
    return nullptr;
  }
  return t;
}

void NgramTable::Start() {
  for (std::size_t i = 0; i < kWorkers; ++i) {
    workers_.emplace_back([this] { Worker(); });
  }
  // Buffered rows come from the page cache, which has no wake-up to hide.
  // (A native EXL3 table's parts share the first part's device.)
  if (direct_) {
    warmer_ = std::thread([this] { KeepWarm(); });
  }
}

namespace {
std::string PleTensor(const Config& config) {
  return "model.language_model.layers." + std::to_string(config.ple_layer) +
         ".ple.ple_embedding.ngram_embedding";
}
}  // namespace

std::unique_ptr<NgramTable> NgramTable::ForModel(
    const std::filesystem::path& model_path, const core::GgufReader& reader,
    const ModelWeights& weights, const std::filesystem::path& table_source,
    std::string* error_msg) {
  if (!table_source.empty())
    try {
      return OpenRowShards(
          core::weights::FindRowShards(table_source, PleTensor(weights.config)),
          weights.config, error_msg);
    } catch (const std::exception& e) {
      if (error_msg)
        *error_msg = e.what();
      return nullptr;
    }
  if (reader.GetMetadataBool(quant::exl3::kNativeKey).value_or(false))
    try {
      return OpenExl3(quant::exl3::NgramTable::PackFiles(model_path),
                      weights.config, error_msg);
    } catch (const std::exception& e) {
      if (error_msg)
        *error_msg = e.what();
      return nullptr;
    }
  const auto& t = weights.ple_table;
  return Open(reader.GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
              t.rows, weights.config.ple_head_dim, t.type, error_msg);
}

void ValidateNativeNgram(const quant::exl3::NgramTable& native,
                         const Config& config) {
  if (config.ple_layer < 0 ||
      config.ple_heads > config.ple_head_offsets.size() ||
      config.ple_ngram_size > config.ple_multipliers.size())
    throw std::invalid_argument("model and table hash geometry differ");
  native.Validate(
      PleTensor(config), config.ple_rows, config.ple_head_dim,
      std::span(config.ple_head_offsets).first(config.ple_heads),
      std::span(config.ple_head_vocab).first(config.ple_heads),
      std::span(config.ple_multipliers).first(config.ple_ngram_size));
}

std::unique_ptr<NgramTable> NgramTable::OpenExl3(
    std::span<const std::filesystem::path> files, const Config& config,
    std::string* error_msg) {
  try {
    auto native = quant::exl3::NgramTable::Open(files, Config::kMaxPleHeads);
    ValidateNativeNgram(native, config);
    // The table owns the file descriptor before the temporary mapping is
    // released. Its geometry is final before the readers start.
    auto table = Prepare(native.files.front().PlatformHandle(), 0,
                         config.ple_rows, native.dim, nullptr,
                         2 * (1 + std::size_t{native.dim} * native.bits / 16),
                         error_msg);
    if (!table)
      return nullptr;
    std::vector<platform::PlatformFile> parts;
    for (const auto& part : native.files)
      parts.push_back(part.PlatformHandle());
    if (!table->OpenSegmentFiles(parts, error_msg))
      return nullptr;
    table->ring_bits_ = native.bits;
    table->segments_ = std::move(native.segments);
    table->head_offsets_ = std::move(native.offsets);
    table->head_bias_ = std::move(native.bias);
    for (unsigned i = 0; i < table->codebook_.size(); ++i)
      table->codebook_[i] = quant::exl3::HalfToDouble(
          quant::exl3::DecodeState(i, quant::exl3::Codebook::kMul1));
    table->Start();
    return table;
  } catch (const std::exception& e) {
    if (error_msg)
      *error_msg = e.what();
    return nullptr;
  }
}

bool NgramTable::OpenSegmentFiles(std::span<const platform::PlatformFile> parts,
                                  std::string* error_msg) {
  // Every part reads in one I/O mode, since reads are aligned for direct I/O
  // exactly when the table uses it. A part without direct I/O (another
  // filesystem) turns the whole table buffered.
  const auto close_all = [this] {
    for (const auto file : segment_files_)
      platform::CloseFile(file);
    segment_files_.clear();
  };
  for (const auto part : parts) {
    bool direct = false;
    auto handle = platform::ReopenRandomReadFile(part, direct);
    if (platform::FileValid(handle) && direct != direct_) {
      platform::CloseFile(handle);
      handle = platform::kInvalidFile;
    }
    if (!platform::FileValid(handle) && direct_) {
      close_all();
      direct_ = false;
      return OpenSegmentFiles(parts, error_msg);
    }
    if (!platform::FileValid(handle))
      handle = platform::DuplicateFile(part);
    if (!platform::FileValid(handle)) {
      const auto index = segment_files_.size();
      close_all();
      if (error_msg)
        *error_msg = "n-gram table: cannot open part " + std::to_string(index);
      return false;
    }
    segment_files_.push_back(handle);
  }
  return true;
}

std::unique_ptr<NgramTable> NgramTable::OpenRowShards(
    const core::weights::RowShards& shards, const Config& config,
    std::string* error_msg) {
  const auto fail = [&](const std::string& why) {
    if (error_msg)
      *error_msg = "n-gram table: " + why;
    return nullptr;
  };
  // Hashes address the first ple_rows rows; a table may be padded past them
  // (Qwen4's holds 160003584 rows for 160003086 hashed ones), as the GGUF
  // and native tables are.
  if (shards.width != config.ple_head_dim || shards.rows < config.ple_rows)
    return fail("table is " + std::to_string(shards.rows) + " x " +
                std::to_string(shards.width) + ", model needs " +
                std::to_string(config.ple_rows) + " x " +
                std::to_string(config.ple_head_dim));
  if (shards.shards.empty() || shards.files.empty() ||
      shards.rows > std::numeric_limits<std::uint32_t>::max())
    return fail("invalid row shards");
  const auto* layout = core::weights::ResolveNgramRow(
      shards.type, static_cast<unsigned>(shards.width));
  if (!layout)
    return fail("unsupported row format");
  std::vector<platform::PlatformFile> parts;
  const auto close = [&] {
    for (const auto part : parts)
      platform::CloseFile(part);
  };
  for (const auto& path : shards.files) {
    std::string why;
    parts.push_back(platform::OpenReadFile(path, &why));
    if (!platform::FileValid(parts.back())) {
      parts.pop_back();
      close();
      return fail("cannot open " + path.string() + ": " + why);
    }
  }
  // Rows never straddle a shard: each read stays inside one tensor, and the
  // direct-I/O window around it is page aligned in ReadOne.
  auto table = Prepare(
      parts.front(), 0, shards.rows, config.ple_head_dim, layout->decode,
      std::size_t{config.ple_head_dim / layout->block} * layout->bytes,
      error_msg);
  if (table && !table->OpenSegmentFiles(parts, error_msg))
    table.reset();
  close();
  if (!table)
    return nullptr;
  table->segments_ = shards.shards;
  table->source_files_ = shards.files;
  table->Start();
  return table;
}

void NgramTable::DecodeRow(const std::uint8_t* src, float* dst,
                           std::uint32_t row) const {
  if (ring_bits_) {
    std::uint16_t scale_bits;
    std::memcpy(&scale_bits, src, 2);
    const float scale = quant::exl3::HalfToDouble(scale_bits);
    const auto head =
        std::upper_bound(head_offsets_.begin(), head_offsets_.end(), row) -
        head_offsets_.begin() - 1;
    const unsigned words = row_dim_ * ring_bits_ / 16;
    const auto word = [&](unsigned i) {
      std::uint16_t value;
      std::memcpy(&value, src + 2 + 2 * (i % words), 2);
      return static_cast<std::uint32_t>(value);
    };
    const auto symbol = [&](unsigned i) {
      const unsigned bit = i * ring_bits_;
      const unsigned window = word(bit / 16) | (word(bit / 16 + 1) << 16);
      return (window >> (bit % 16)) & ((1U << ring_bits_) - 1);
    };
    unsigned state = 0;
    for (unsigned j = 1; j * ring_bits_ < 16; ++j)
      state |= symbol(row_dim_ - j) << ((j - 1) * ring_bits_);
    for (unsigned i = 0; i < row_dim_; ++i) {
      state = ((state << ring_bits_) | symbol(i)) & 65535;
      const float product = codebook_[state] * scale;
      // Upstream fetch_rows/fused embedding stores FP16 before projections.
      const float value = product + head_bias_[head * row_dim_ + i];
      dst[i] = quant::exl3::HalfToDouble(quant::exl3::HalfFromDouble(value));
    }
  } else {
    decode_(src, dst, row_dim_);
  }
}

bool NgramTable::ReadCached(std::uint32_t row, float* dst) {
  if (cache_count_ == 0) {
    return false;
  }
  const auto index = SetIndex(row);
  auto& set = cache_sets_[index];
  if (set.busy.test_and_set(std::memory_order_acquire))
    return false;
  const auto it = std::find(set.rows.begin(), set.rows.end(), row);
  const bool hit = it != set.rows.end();
  if (hit) {
    const auto way = it - set.rows.begin();
    DecodeRow(cache_rows_.data() + (2 * index + way) * row_bytes_, dst, row);
    set.victim = 1 - way;
  }
  set.busy.clear(std::memory_order_release);
  return hit;
}

void NgramTable::CacheRow(std::uint32_t row, const std::uint8_t* src) {
  if (cache_count_ == 0)
    return;
  const auto index = SetIndex(row);
  auto& set = cache_sets_[index];
  if (set.busy.test_and_set(std::memory_order_acquire))
    return;
  // A lookup that met a busy set can miss an already cached row.
  if (set.rows[0] != row && set.rows[1] != row) {
    const auto way = cache_count_ == 1 ? 0 : set.victim;
    std::memcpy(cache_rows_.data() + (2 * index + way) * row_bytes_, src,
                row_bytes_);
    set.rows[way] = row;
    set.victim = 1 - way;
  }
  set.busy.clear(std::memory_order_release);
}

bool NgramTable::ReadOne(std::uint32_t row, float* dst,
                         std::vector<std::uint8_t>& buf, NgramCounters* owner) {
  if (row >= rows_) {
    return false;
  }
  if (ReadCached(row, dst)) {
    if (owner != nullptr)
      owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  std::uint64_t offset = base_offset_ + row * row_bytes_;
  platform::PlatformFile file = file_;
  if (!segments_.empty()) {
    const auto it = std::upper_bound(
        segments_.begin(), segments_.end(), row,
        [](std::uint32_t r, const auto& segment) { return r < segment.first; });
    const auto& segment = *std::prev(it);
    offset = segment.offset + (row - segment.first) * row_bytes_;
    file = segment_files_[segment.file];
  }
  const std::uint64_t begin = direct_ ? offset & ~(kPage - 1) : offset;
  const std::uint64_t end =
      direct_ ? (offset + row_bytes_ + kPage - 1) & ~(kPage - 1)
              : offset + row_bytes_;
  const std::size_t length = end - begin;
  if (buf.size() < length + kPage) {
    buf.resize(length + kPage);
  }
  // O_DIRECT needs a page-aligned buffer; align inside the vector.
  auto* base =
      reinterpret_cast<std::uintptr_t>(buf.data()) % kPage == 0
          ? buf.data()
          : buf.data() +
                (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage);
  // The aligned window may run past the end of the file: only the row's own
  // bytes have to arrive.
  const std::size_t needed = (offset - begin) + row_bytes_;
  std::error_code ec;
  if (!platform::ReadFullyAt(file, begin, base, length, needed, ec))
    return false;
  if (owner != nullptr)
    owner->disk_reads_.fetch_add(1, std::memory_order_relaxed);
  // Cache only a complete row, still in its original quantized format.
  CacheRow(row, base + (offset - begin));
  DecodeRow(base + (offset - begin), dst, row);
  return true;
}

void NgramTable::KeepWarm() {
  std::vector<std::uint8_t> buf(2 * kPage);
  auto* page =
      buf.data() +
      (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage) % kPage;
  const std::uint64_t offset = base_offset_ & ~std::uint64_t{kPage - 1};
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    warm_.wait(lock, [&] { return stop_ || warm_armed_; });
    while (!stop_ && warm_armed_) {
      if (warm_.wait_for(lock, kWarmInterval, [&] { return stop_; }))
        break;
      if (std::chrono::steady_clock::now() >= warm_until_) {
        warm_armed_ = false;
        break;
      }
      // A gather in flight already keeps the device busy.
      if (active_ && pending_ != 0)
        continue;
      lock.unlock();
      std::error_code ec;
      (void)platform::ReadAt(file_, offset, page, kPage, ec);
      lock.lock();
    }
    if (stop_)
      return;
  }
}

void NgramTable::Worker() {
  std::vector<std::uint8_t> buf;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock,
               [&] { return stop_ || (active_ && next_job_ < jobs_.size()); });
    if (stop_) {
      return;
    }
    // Large gathers amortize the queue lock. Small gathers keep one read
    // per worker, so decode does not serialize its few rows into a batch.
    std::array<Job, kReadBatch> batch;
    const std::size_t count = std::min(
        jobs_.size() >= kBatchJobs ? kReadBatch : 1, jobs_.size() - next_job_);
    std::copy_n(jobs_.data() + next_job_, count, batch.data());
    next_job_ += count;
    lock.unlock();
    bool ok = true;
    for (std::size_t i = 0; i < count; ++i) {
      ok = ReadOne(batch[i].row, batch[i].dst, buf, batch[i].owner) && ok;
    }
    lock.lock();
    failed_ = failed_ || !ok;
    pending_ -= count;
    if (pending_ == 0) {
      done_.notify_all();
    }
  }
}

bool NgramTable::Read(std::span<const std::uint32_t> rows,
                      std::span<float> out) {
  return StartRead(rows, out) && WaitRead();
}

void NgramTable::ReserveGather(std::size_t rows) {
  const std::lock_guard lock(mutex_);
  if (active_)
    throw std::logic_error("cannot reserve an outstanding n-gram gather");
  if (rows > std::numeric_limits<std::size_t>::max() / 4)
    throw std::length_error("n-gram gather is too large");
  const auto capacity = std::bit_ceil(std::max<std::size_t>(2, rows * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  // Touch the reserved pages too: later, larger prefills should not fault
  // their scratch while cache backing is being populated.
  jobs_.resize(rows);
  jobs_.clear();
  copies_.resize(rows);
  copies_.clear();
}

bool NgramTable::StartRead(std::span<const std::uint32_t> rows,
                           std::span<float> out,
                           std::span<const NgramGatherOwner> owners) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t owned = 0;
  for (const auto& owner : owners)
    owned += owner.rows;
  if (active_ || rows.size() > out.size() / row_dim_ ||
      rows.size() > std::numeric_limits<std::size_t>::max() / 4 ||
      (!owners.empty() && owned != rows.size()) ||
      std::any_of(rows.begin(), rows.end(),
                  [this](std::uint32_t row) { return row >= rows_; })) {
    return false;
  }
  for (const auto& owner : owners) {
    if (owner.counters != nullptr)
      owner.counters->rows_.fetch_add(owner.rows, std::memory_order_relaxed);
  }
  // A node-based map allocates on every gather. Those allocations can wait
  // behind background cache page registration before any GPU work is queued.
  // Keep a flat table at most half full and clear only this gather's size;
  // decode after a large prefill must not scan the whole retained capacity.
  constexpr auto empty = std::numeric_limits<std::size_t>::max();
  const auto capacity =
      std::bit_ceil(std::max<std::size_t>(2, rows.size() * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  auto first = std::span(first_rows_).first(capacity);
  std::ranges::fill(first, empty);
  jobs_.clear();
  copies_.clear();
  jobs_.reserve(rows.size());
  copies_.reserve(rows.size());
  auto owner = owners.begin();
  std::size_t owner_end = owner != owners.end() ? owner->rows : rows.size();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    while (i == owner_end) {
      ++owner;
      owner_end += owner->rows;
    }
    NgramCounters* const counters =
        owner != owners.end() ? owner->counters : nullptr;
    const auto hash = std::uint64_t{rows[i]} * 0x9e3779b97f4a7c15ULL;
    auto slot = static_cast<std::size_t>(hash ^ (hash >> 32)) & (capacity - 1);
    while (first[slot] != empty && rows[first[slot]] != rows[i])
      slot = (slot + 1) & (capacity - 1);
    if (first[slot] == empty) {
      first[slot] = i;
      jobs_.push_back({rows[i], out.data() + i * row_dim_, counters});
    } else {
      copies_.push_back(
          {out.data() + first[slot] * row_dim_, out.data() + i * row_dim_});
      if (counters != nullptr)
        counters->dedup_rows_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (jobs_.size() >= kBatchJobs) {
    std::sort(jobs_.begin(), jobs_.end(),
              [](const Job& a, const Job& b) { return a.row < b.row; });
  } else {
    // Small cached gathers avoid waking the I/O pool for every decode
    // token. Large prefills still parallelize their row conversions.
    std::erase_if(jobs_, [this](const Job& job) {
      if (!ReadCached(job.row, job.dst))
        return false;
      if (job.owner != nullptr)
        job.owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    });
  }
  next_job_ = 0;
  pending_ = jobs_.size();
  failed_ = false;
  active_ = true;
  // Only a gather with actual reads (not all cache hits) arms the warmer.
  if (direct_ && rows.size() < kBatchJobs && !jobs_.empty()) {
    warm_until_ = std::chrono::steady_clock::now() + kWarmWindow;
    if (!warm_armed_) {
      warm_armed_ = true;
      warm_.notify_one();
    }
  }
  // A decode gather has a handful of reads: wake one reader per read, not
  // the whole pool. Readers keep taking jobs until the queue is empty.
  if (pending_ >= workers_.size()) {
    wake_.notify_all();
  } else {
    for (std::size_t i = 0; i < pending_; ++i)
      wake_.notify_one();
  }
  return true;
}

bool NgramTable::WaitRead() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!active_) {
    return false;
  }
  done_.wait(lock, [&] { return pending_ == 0; });
  if (!failed_) {
    for (const Copy& copy : copies_) {
      std::copy_n(copy.src, row_dim_, copy.dst);
    }
  }
  jobs_.clear();
  copies_.clear();
  active_ = false;
  return !failed_;
}

}  // namespace gufo::models::qwen4exp
