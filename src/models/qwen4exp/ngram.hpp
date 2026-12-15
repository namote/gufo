#ifndef GUFO_MODELS_QWEN4EXP_NGRAM_HPP_
#define GUFO_MODELS_QWEN4EXP_NGRAM_HPP_

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/ngram_table.hpp"
#include "src/core/weights/ngram_rows.hpp"
#include "src/core/weights/row_shards.hpp"
#include "src/models/qwen4exp/config.hpp"
#include "src/models/qwen4exp/weights.hpp"

namespace gufo::models::qwen4exp {

void ValidateNativeNgram(const quant::exl3::NgramTable& native,
                         const Config& config);

/// Newest-first tail of the previous tokens of one sequence, the complete
/// hash state of the PLE window. Copying it snapshots the state.
struct NgramHistory {
  static constexpr std::int32_t kNone = -1;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> prev{kNone, kNone};

  void Reset() noexcept { prev.fill(kNone); }
  bool operator==(const NgramHistory&) const = default;
};

/// Computes the table rows every token gathers: `ple_heads` rows per token,
/// head-major, exactly as the reference hashes them. An EOS anywhere in the
/// window cuts every older token; a missing predecessor also reads as EOS.
/// `history` is advanced past `tokens`.
void HashNgramRows(const Config& config, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows);

/// Rows a sequence gathered. Every row is a deduplicated copy of another row
/// in the same gather, a row-cache hit or a disk read, so
/// rows == dedup_rows + cache_hits + disk_reads once its gathers complete.
struct NgramTotals {
  std::uint64_t rows{0};
  std::uint64_t dedup_rows{0};
  std::uint64_t cache_hits{0};
  std::uint64_t disk_reads{0};
};

/// Per-sequence counters. Gathers and table readers update them concurrently.
class NgramCounters {
public:
  [[nodiscard]] NgramTotals Load() const noexcept {
    return {rows_.load(std::memory_order_relaxed),
            dedup_rows_.load(std::memory_order_relaxed),
            cache_hits_.load(std::memory_order_relaxed),
            disk_reads_.load(std::memory_order_relaxed)};
  }

private:
  friend class NgramTable;
  std::atomic<std::uint64_t> rows_{0};
  std::atomic<std::uint64_t> dedup_rows_{0};
  std::atomic<std::uint64_t> cache_hits_{0};
  std::atomic<std::uint64_t> disk_reads_{0};
};

/// The next `rows` rows of a gather belong to the sequence counted by
/// `counters`, which may be null.
struct NgramGatherOwner {
  std::size_t rows{0};
  NgramCounters* counters{nullptr};
};

/// Reads n-gram embedding rows from the GGUF shard with direct I/O and a
/// bounded cache of compressed rows. The table stays out of the page cache.
/// Rows are dequantized to F32 and laid out [token][head][ple_head_dim].
class NgramTable {
public:
  ~NgramTable();
  NgramTable(const NgramTable&) = delete;
  NgramTable& operator=(const NgramTable&) = delete;

  /// Borrows the bound GGUF descriptor during Open; retains its own handle,
  /// unbuffered where the platform allows it and a buffered duplicate
  /// otherwise.
  [[nodiscard]] static std::unique_ptr<NgramTable> Open(
      platform::PlatformFile file, std::uint64_t file_offset,
      std::uint64_t rows, std::uint32_t row_dim, core::GgmlType type,
      std::string* error_msg = nullptr);

  /// A native EXL3 table from its part files
  /// (quant::exl3::NgramTable::PackFiles).
  [[nodiscard]] static std::unique_ptr<NgramTable> OpenExl3(
      std::span<const std::filesystem::path> files, const Config& config,
      std::string* error_msg = nullptr);

  /// A table stored as safetensors row tensors (core::weights::FindRowShards)
  /// whose width and row count match the model's PLE geometry.
  [[nodiscard]] static std::unique_ptr<NgramTable> OpenRowShards(
      const core::weights::RowShards& shards, const Config& config,
      std::string* error_msg = nullptr);

  /// The PLE table of a bound model: `table_source` when given (OpenRowShards
  /// on the model's own n-gram tensor name, `--ngram-table`), else a native
  /// EXL3 pack's n-gram table files, otherwise the GGUF ple_table of `reader`.
  [[nodiscard]] static std::unique_ptr<NgramTable> ForModel(
      const std::filesystem::path& model_path, const core::GgufReader& reader,
      const ModelWeights& weights, const std::filesystem::path& table_source,
      std::string* error_msg = nullptr);

  /// Gathers `rows.size()` rows into `out` (rows.size() * row_dim floats).
  /// Duplicate ids are read once. Returns false on any failed read.
  [[nodiscard]] bool Read(std::span<const std::uint32_t> rows,
                          std::span<float> out);

  /// Prepare scratch before serving requests; does not read table rows.
  /// Only valid while no gather is outstanding.
  void ReserveGather(std::size_t rows);

  /// Starts a gather on the resident readers. The output must stay alive
  /// until WaitRead; only one gather may be outstanding on this table.
  /// `owners` partitions `rows` in order; empty leaves the gather uncounted.
  [[nodiscard]] bool StartRead(std::span<const std::uint32_t> rows,
                               std::span<float> out,
                               std::span<const NgramGatherOwner> owners = {});
  [[nodiscard]] bool WaitRead();

  [[nodiscard]] std::uint32_t RowDim() const noexcept { return row_dim_; }
  [[nodiscard]] std::uint64_t Rows() const noexcept { return rows_; }
  [[nodiscard]] std::size_t RowBytes() const noexcept { return row_bytes_; }
  /// The files OpenRowShards read the table from (empty otherwise).
  [[nodiscard]] std::span<const std::filesystem::path> SourceFiles()
      const noexcept {
    return source_files_;
  }

private:
  NgramTable() = default;

  /// The table with its final geometry (`row_bytes` per stored row) and its
  /// own handle of `file`, before any reader thread runs.
  [[nodiscard]] static std::unique_ptr<NgramTable> Prepare(
      platform::PlatformFile file, std::uint64_t file_offset,
      std::uint64_t rows, std::uint32_t row_dim,
      core::weights::NgramRowDecoder decode, std::size_t row_bytes,
      std::string* error_msg);
  /// Opens one handle per part file in the table's own I/O mode, so the
  /// aligned reads of direct I/O hold for every part.
  [[nodiscard]] bool OpenSegmentFiles(
      std::span<const platform::PlatformFile> parts, std::string* error_msg);
  /// Starts the resident readers (and the warmer for direct I/O).
  void Start();

  struct Job {
    std::uint32_t row;
    float* dst;
    NgramCounters* owner;
  };
  struct Copy {
    const float* src;
    float* dst;
  };
  // Reuse deduplication storage across gathers. Entries index the first
  // occurrence in the current input, so no row-cache state is retained here.
  std::vector<std::size_t> first_rows_;
  void DecodeRow(const std::uint8_t* src, float* dst, std::uint32_t row) const;
  bool ReadCached(std::uint32_t row, float* dst);
  bool ReadOne(std::uint32_t row, float* dst, std::vector<std::uint8_t>& buf,
               NgramCounters* owner);
  void Worker();
  /// While decode gathers arrive, reads one page every kWarmInterval so the
  /// SSD stays in its active power state (direct I/O only).
  void KeepWarm();

  // Two compressed rows share a lock and a least-recently-used victim.
  // A hit protects the row when another row maps to the same set.
  struct CacheSet {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::uint8_t victim{0};
    std::array<std::optional<std::uint32_t>, 2> rows{};
  };
  std::size_t SetIndex(std::uint32_t row) const {
    return ((row * 2654435761U) & (cache_count_ - 1)) / 2;
  }
  void CacheRow(std::uint32_t row, const std::uint8_t* src);
  std::unique_ptr<CacheSet[]> cache_sets_;
  std::vector<std::uint8_t> cache_rows_;
  std::size_t cache_count_{0};

  platform::PlatformFile file_{platform::kInvalidFile};
  bool direct_{false};
  std::uint64_t base_offset_{0};
  std::uint64_t rows_{0};
  std::uint32_t row_dim_{0};
  std::size_t row_bytes_{0};
  unsigned ring_bits_{0};
  /// Row runs of a table split over tensors or files; empty when the table
  /// is one run at base_offset_ of file_.
  std::vector<core::weights::RowShard> segments_;
  std::vector<std::filesystem::path> source_files_;
  /// One handle per table part (segments_[i].file indexes it).
  std::vector<platform::PlatformFile> segment_files_;
  std::vector<std::uint64_t> head_offsets_;
  std::vector<float> head_bias_;
  std::array<float, 65536> codebook_{};
  core::weights::NgramRowDecoder decode_{};

  // A small resident pool keeps decode-time reads from paying thread
  // creation; prefill batches fan out over the same workers.
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  std::vector<Job> jobs_;
  std::vector<Copy> copies_;
  std::size_t next_job_{0};
  std::size_t pending_{0};
  bool active_{false};
  bool failed_{false};
  bool stop_{false};
  std::thread warmer_;
  std::condition_variable warm_;
  bool warm_armed_{false};
  std::chrono::steady_clock::time_point warm_until_{};
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_NGRAM_HPP_
