// Internal to the component_text_cache*.cpp parts: the shared helpers
// and the Impl structs. Include nowhere else.
#ifndef GUFO_CORE_TEXT_COMPONENT_TEXT_CACHE_IMPL_HPP_
#define GUFO_CORE_TEXT_COMPONENT_TEXT_CACHE_IMPL_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <tuple>
#include <utility>

#include "src/cache/disk_catalog.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/logging.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/text/snapshot_pool.hpp"
#include "src/core/text/text_model_runner.hpp"

namespace gufo::server {
// Inline: the helpers have one definition shared by every part.
inline namespace component_text_cache_detail {
// Room for device-read pieces a disk write queues ahead. It is pinned RAM the
// ledger adds on top of the slot ceiling, so take at most 1/64 of that
// ceiling, in whole staging pieces; caches too small for two pieces read
// each piece in place.
inline std::size_t ReadAheadBytes(std::size_t ceiling) {
  const auto bytes = std::min(cache::kPersistenceReadAheadBytes,
                              ceiling / 64 / cache::kDefaultDiskStagingBytes *
                                  cache::kDefaultDiskStagingBytes);
  return bytes >= 2 * cache::kDefaultDiskStagingBytes ? bytes : 0;
}
// Host bookkeeping the cache charges to its ledger (index, histories,
// leases, the disk store and catalog, publication scratch): a fixed base plus
// a share of the disk budget, since the disk catalog grows with the disk
// cache (about 2 MiB per GiB of stored checkpoints in production). There is
// no RAM checkpoint tier (rewind points, held prompt ends and queued copies
// keep retained device rows and host copies in the snapshot pool's arenas):
// nothing else competes for this room, so it holds metadata only and never
// refuses it for cached payload.
constexpr std::size_t kMetadataBaseBytes = std::size_t{256} << 20;
constexpr std::size_t kMetadataDiskShare = 64;
// The smallest disk metadata allowance, for small test disk budgets.
constexpr std::size_t kMinDiskMetadataAllowanceBytes = std::size_t{16} << 20;
inline std::size_t SaturatingAdd(std::size_t a, std::size_t b) {
  return a > std::numeric_limits<std::size_t>::max() - b
             ? std::numeric_limits<std::size_t>::max()
             : a + b;
}
using Clock = std::chrono::steady_clock;
class SettledSignal final : public cache::CompletionSignal {
public:
  bool Ready() const noexcept override { return true; }
  cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
inline cache::InputIdentity Inputs(std::size_t count,
                                   const TextPromptContext* context) {
  std::vector<cache::InputPrefix> prefixes;
  if (context)
    for (const auto& p : context->cache_prefixes)
      prefixes.push_back({p.token_count, p.identity});
  return cache::InputIdentity(
      count, context ? context->cache_identity : cache::Identity{},
      std::move(prefixes));
}
inline cache::Identity At(const cache::InputIdentity& input,
                          std::size_t boundary) {
  const auto bytes = input.At(boundary);
  return {bytes.begin(), bytes.end()};
}
inline std::size_t PayloadBytes(const cache::DiskManifest& manifest) {
  std::size_t bytes = 0;
  for (const auto& component : manifest.components) {
    for (const auto& chunk : component.chunks)
      bytes += chunk.bytes;
    if (component.tail)
      bytes += component.tail->bytes;
    if (component.private_state)
      bytes += component.private_state->bytes;
  }
  return bytes;
}
// Pointer identity distinguishes executions. Two branches starting at the
// very same checkpoint still compute their own suffix rows.
struct ExecutionBranch {
  cache::CheckpointId restored_from{};
};
struct DurableCapture {
  cache::ResourceCharge metadata;
  std::shared_ptr<const ExecutionBranch> branch;
  std::weak_ptr<const void> publication;
  cache::DiskReadPin ancestor_pin;
  cache::DiskManifest manifest;
  std::vector<cache::PersistenceSource> sources;
  // An idle write-back of a live frontier: not limited by the disk step.
  bool write_back{};
  // A slot lease (SlotHold) or a host snapshot preserves this frontier
  // independently of any other slot. Only an accepted job covers a peer.
  bool keeps_frontier{};
  // Some sources are device rows the adapter retains for this write
  // (RetainRows); they return to a shared pool when it ends.
  bool device_rows{};
  // Whole bytes of the host arenas HostCopy took for this capture alone
  // (not a rewind point's, which the point keeps, nor ones shared with
  // other jobs' observed rows): superseding its queued write returns them
  // to the snapshot pool (DisplaceStagedCapture).
  std::size_t staged_arena_bytes{};
  // A held write that may start before older jobs (KeepUnderPressure).
  // False when older jobs still read rows of the slot it holds, which its
  // release would let a reset retire.
  bool jump{};
  // A rewind point written to disk (PersistRewind): idle, reassignment and
  // reset writes of it are not limited by the disk step. Also an off-step
  // prompt end (CheckpointPurpose::kPromptEnd).
  bool step_exempt{};
  // A prompt end's input identity with its image boundaries, to tell which
  // earlier prompt ends it continues (SupersedePromptEnds).
  cache::InputIdentity prompt_inputs;
  // Its sources are a rewind point's own pieces, which the point drops on a
  // reset of its slot: like a host snapshot, the job may be that boundary's
  // only copy, so it is kept under queue pressure.
  bool rewind{};
  // The state this write holds, for a request that restores it while the
  // write is still queued (Impl::QueuedPoint) instead of waiting for its
  // publication. Only immutable bytes the capture already took: host copies
  // (arenas), rows the adapter retains for it, and rows the slot lent it
  // (read through a pin, as the writer reads them, or from their host
  // copies after a reset). Weak references: the write alone keeps them, and
  // its end releases them as before. Not restorable when a piece is read
  // from a held slot, or inherited from an ancestor on disk.
  struct RestorePiece {
    cache::ComponentId component;
    bool private_state{};
    cache::Rows first{}, end{};
    std::size_t bytes{};
    // Host or retained device bytes, which `owner` keeps unchanged.
    const std::byte* data{};
    std::weak_ptr<const void> owner;
    // Or lent rows: `bytes` at byte `offset` of them.
    std::weak_ptr<cache::BorrowedRows> rows;
    std::size_t offset{};
    bool device{};
  };
  std::vector<cache::ComponentPosition> restore_positions;
  // In any order: a restore loads each piece by component and rows.
  std::vector<RestorePiece> restore_pieces;
  bool restorable{};
  // Under the cache mutex, from its queuing (Persist) to its end
  // (CompletedLocked): hold the host arenas through publication. Retained
  // device blocks and lent rows stay weak so the writer can give them back
  // as soon as it finishes reading them, before the disk syncs. Only an
  // actual restore takes its own references (HoldQueued).
  std::vector<std::shared_ptr<const void>> restore_owners;
  // Under the cache mutex: takes restore_pieces' host owners, or makes the
  // capture unrestorable when one is gone.
  void HoldRestorePieces() {
    restore_owners.clear();
    if (!restorable)
      return;
    restore_owners.reserve(restore_pieces.size());
    for (const auto& piece : restore_pieces) {
      const bool host = piece.data && !piece.device;
      restore_owners.push_back(host ? piece.owner.lock() : nullptr);
      if (host && !restore_owners.back()) {
        ReleaseRestorePieces();
        return;
      }
    }
  }
  void ReleaseRestorePieces() noexcept {
    restorable = false;
    restore_owners.clear();
  }
  // Whether no piece is rows a slot lent. Lent rows go once their slot moves
  // on, for instance when a request continues the slot's point in place, so
  // they may serve that one request only.
  [[nodiscard]] bool OwnsItsPieces() const {
    return std::ranges::all_of(restore_pieces,
                               [](const auto& piece) { return piece.data; });
  }
  // Under the cache mutex: whether it can be restored now (HoldRestorePieces
  // held its host owners, and its device and lent rows are still there).
  [[nodiscard]] bool RestorableNow() const {
    return restorable && restore_owners.size() == restore_pieces.size() &&
           std::ranges::none_of(restore_pieces, [](const auto& piece) {
             return piece.device ? piece.owner.expired()
                                 : !piece.data && piece.rows.expired();
           });
  }
  // A prompt end captured after its first token: it also decodes the next
  // token of that whole prompt.
  bool decodes{};
};
// A stable boundary kept in memory on its slot, for a conversation whose
// client sends its history back without the generated reply as the model
// produced it (dropped or discarded reasoning). The next prompt then diverges
// inside that reply, where the recurrent state cannot rewind, and the
// boundary is usually within the disk step of an earlier checkpoint. The
// point holds what a disk checkpoint of that boundary would: completed rows
// the adapter retains in device storage (the slot's own KV blocks, no copy),
// and host copies of the rest (private states, partial tails, rows it cannot
// retain). Nothing is lent from the slot, so later execution, restores and
// resets leave it intact. Restoring it into its slot re-maps the retained
// rows and copies only the host pieces back.
// Bytes charged against a counter until destroyed (or released).
struct ArenaCharge {
  std::atomic<std::size_t>* charged{};
  std::size_t bytes{};
  // Credit only the charge that this replacement will release.
  static bool Reserve(std::atomic<std::size_t>& room, std::size_t bytes,
                      std::size_t limit, std::size_t credit = 0) {
    auto used = room.load();
    do {
      if (bytes > limit || used - std::min(credit, used) > limit - bytes ||
          used > std::numeric_limits<std::size_t>::max() - bytes)
        return false;
    } while (!room.compare_exchange_weak(used, used + bytes));
    return true;
  }
  ArenaCharge() = default;
  ArenaCharge(const ArenaCharge&) = delete;
  ArenaCharge& operator=(const ArenaCharge&) = delete;
  ~ArenaCharge() {
    if (charged)
      charged->fetch_sub(bytes);
  }
};
// The host arenas of a rewind point, charged for whole arenas until the last
// holder (the point's pieces, or a disk job reading them) drops them.
struct RewindArenas {
  std::vector<std::shared_ptr<const void>> arenas;
  ArenaCharge charge;
};
enum class RewindWrite {
  kPrompt,        // A stable rewind, subject to disk spacing.
  kRetry,         // An exact retry point, still held on the slot.
  kOffStepRetry,  // A complete prompt inside the disk step.
  kIdle,          // Preserve the frontier, retry with backoff.
  kReleaseIdle,   // Require an exact copy before releasing the point.
  kPreserve,      // Reset or shutdown, independent of idle backoff.
};
inline bool HoldsRetryPoint(RewindWrite write) {
  return write == RewindWrite::kRetry || write == RewindWrite::kOffStepRetry;
}
struct RewindPoint {
  cache::ResourceCharge metadata;
  // A delayed write of this point still belongs to the original execution.
  std::shared_ptr<const ExecutionBranch> branch;
  std::vector<cache::Token> tokens;
  // Input identity at the boundary, and with the image boundaries within.
  cache::Identity input;
  cache::InputIdentity inputs;
  std::vector<cache::ComponentPosition> positions;
  cache::LineageId lineage;
  struct Piece {
    cache::ComponentId component;
    bool private_state{};
    cache::Rows first{}, end{};
    // Retained device rows (device) or a host arena.
    std::shared_ptr<const void> owner;
    std::span<const std::byte> bytes;
    bool device{};
  };
  // In component order, rows ascending.
  std::vector<Piece> pieces;
  std::size_t host_bytes{}, device_bytes{};
  // Snapshot-arena bytes its host pieces occupy (whole arenas), and their
  // holder, which each host piece's owner shares.
  std::size_t arena_bytes{};
  std::weak_ptr<RewindArenas> arenas;
  std::size_t host_pieces{};
  // Under the mutex: the arena bytes dropping this point returns, which is
  // none while a disk job still reads its pieces.
  [[nodiscard]] std::size_t ReleasableArenaBytes() const {
    const auto holders = arenas.use_count();
    return holders && static_cast<std::size_t>(holders) == host_pieces
               ? arena_bytes
               : 0;
  }
  // Only credit a replacement or eviction to the room that owns these
  // arenas. An in-flight restore on another slot can keep the point alive.
  [[nodiscard]] static std::size_t Reclaimable(
      const std::shared_ptr<RewindPoint>& point,
      const std::atomic<std::size_t>& room) {
    if (point.use_count() != 1)
      return 0;
    const auto bytes = point->ReleasableArenaBytes();
    const auto holder = point->arenas.lock();
    return holder && holder->charge.charged == &room ? bytes : 0;
  }
  // False for a request that keeps its prompt off the disk.
  bool persist{true};
  // A prompt end captured after its first token (a held prompt end): it
  // also decodes the next token of that whole prompt. A rewind point kept
  // as the held one (KeepSuperseded) does not.
  bool decodes{};
  // Id of the last disk job queued for it. Under the cache mutex check
  // pending_durable for that id, then check coverage again: the write
  // could have failed, been superseded or been evicted.
  std::uint64_t pending_checkpoint{};
  // One submitted idle write per committed turn, shared by write-back
  // and release maintenance. Even a failed/untracked/evicted publication
  // consumes it; another turn enables another attempt.
  std::optional<Clock::time_point> idle_attempt;
  // An idle write the queue refused (full, or over its pinned-byte budget)
  // is not retried before this time: maintenance runs every few seconds and
  // a busy writer may stay full for minutes.
  std::optional<Clock::time_point> idle_retry_at;
};
// One piece a capture writes from a slot (inherited chunks excepted).
struct SlotPiece {
  cache::ComponentId component;
  bool private_state;
  cache::Rows first, end;
  std::size_t bytes, alignment;
  cache::DiskFileId file;
  bool private_file;
};
// A reservation and the actual copy must pack pieces identically.
// Each piece starts on a page. An oversized piece gets its own arena.
struct ArenaPacking {
  static std::size_t PageBytes(std::size_t bytes) {
    constexpr std::size_t kPage = 4096;
    if (bytes > std::numeric_limits<std::size_t>::max() - (kPage - 1))
      throw cache::ResourceExhausted();
    return (bytes + kPage - 1) / kPage * kPage;
  }
  explicit ArenaPacking(const ComponentCacheResources& resources)
      : size(PageBytes(std::max<std::size_t>(
            resources.reassignment_snapshot_arena_bytes, 1))) {}
  const std::size_t size;
  struct Placement {
    std::size_t allocation, offset;
  };
  Placement Place(std::size_t bytes) {
    if (bytes > size) {
      next.reset();
      return {PageBytes(bytes), 0};
    }
    const bool start = !next || *next > size - bytes;
    const auto offset = start ? 0 : *next;
    next = offset + PageBytes(bytes);
    return {start ? size : 0, offset};
  }

private:
  std::optional<std::size_t> next;
};

// A host copy fills the same positions in the point whether the
// rows are copied during capture or deferred until commit.
struct RewindCopy {
  std::vector<SlotPiece> pieces;
  std::vector<std::size_t> indices;
  std::size_t bytes{};
  void Add(RewindPoint& point, SlotPiece piece) {
    indices.push_back(point.pieces.size());
    point.pieces.push_back({piece.component,
                            piece.private_state,
                            piece.first,
                            piece.end,
                            {},
                            {},
                            false});
    bytes += piece.bytes;
    pieces.push_back(piece);
  }
  void Attach(RewindPoint& point, const std::shared_ptr<RewindArenas>& arenas,
              std::size_t first) const {
    point.arenas = arenas;
    point.arena_bytes = arenas->charge.bytes;
    point.host_pieces += pieces.size();
    point.host_bytes += bytes;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      auto& piece = point.pieces[indices[i]];
      const auto* data =
          static_cast<const std::byte*>(arenas->arenas[first + i].get());
      piece.bytes = {data, pieces[i].bytes};
      piece.owner = std::shared_ptr<const void>(arenas, data);
    }
  }
};
class ComponentSnapshot final : public TextRunnerSnapshot {
public:
  std::shared_ptr<DurableCapture> durable;
  std::size_t bytes{};
  std::size_t PayloadBytes() const noexcept override { return bytes; }
};
inline void Check(cache::Completion completion) {
  if (completion.Wait() != cache::TransferResult::kSucceeded)
    throw std::runtime_error("component cache transfer failed");
}
// Every checkpoint candidate is a disk publication; a live frontier is not.
inline bool Published(const cache::PrefixCandidate& candidate) {
  return bool(candidate.durable);
}
// A learned (shared) boundary is written whatever its spacing. Like a grid
// capture, it does not consume the spacing allowance of the conversation's
// own next checkpoint.
// A copy of a live frontier (CaptureBeforeReset, WriteBackIdle) restores at
// any position: its state is the one live reuse would continue. A prompt
// checkpoint restores exactly only on the prefill alignment.
inline bool AnyPosition(const cache::PrefixCandidate& candidate) {
  return candidate.durable && candidate.durable->Manifest().purpose ==
                                  cache::CheckpointPurpose::kGenerated;
}
inline std::string_view PurposeName(cache::CheckpointPurpose purpose) {
  switch (purpose) {
    case cache::CheckpointPurpose::kPrompt:
      return "prompt";
    case cache::CheckpointPurpose::kGenerated:
      return "generated";
    case cache::CheckpointPurpose::kGrid:
      return "grid";
    case cache::CheckpointPurpose::kLearned:
      return "learned";
    case cache::CheckpointPurpose::kPromptEnd:
      return "prompt_end";
  }
  return "unknown";
}
inline bool SpacingAnchor(const cache::PrefixCandidate& candidate) {
  return candidate.durable &&
         SpacingAnchor(candidate.durable->Manifest().purpose);
}
// What the current exception says, for a log line in its handler.
inline std::string CurrentExceptionReason() {
  try {
    throw;
  } catch (const std::exception& error) {
    return error.what();
  } catch (...) {
    return "non-standard exception";
  }
}
class TransferBatch {
public:
  explicit TransferBatch(std::size_t capacity) : capacity_(capacity) {
    if (!capacity || capacity > jobs_.size())
      throw std::invalid_argument("invalid cache transfer batch size");
  }
  // Acquire returns null when the shared pool is momentarily exhausted. Settle
  // this batch's own leases before retrying, so a wide batch never fails a
  // transfer that a narrower one would have completed.
  template<class Acquire, class Submit>
  void Add(Acquire acquire, Submit submit) {
    if (size_ == capacity_)
      Finish();
    auto stream = acquire();
    if (!stream && size_) {
      Finish();
      stream = acquire();
    }
    if (!stream)
      throw std::runtime_error("component cache transfer pool exhausted");
    auto completion = submit(*stream);
    jobs_[size_++].emplace(Job{std::move(stream), std::move(completion)});
  }
  void Finish() {
    // Jobs keep their streams and completions together. On any exception,
    // destruction drains every remaining transfer before buffers unwind.
    for (std::size_t i = 0; i < size_; ++i) {
      Check(std::move(jobs_[i]->completion));
      jobs_[i].reset();
    }
    size_ = 0;
  }

private:
  struct Job {
    std::unique_ptr<cache::Stream> stream;
    cache::Completion completion;
  };
  std::array<std::optional<Job>, 16> jobs_;
  std::size_t capacity_, size_{};
};
}  // namespace component_text_cache_detail

struct ComponentTextCache::Impl {
  struct Entry {
    // Guard fallbacks outlive their slots. Capture and restore operations
    // obtain fresh one-completion leases from the shared transfer pool.
    std::unique_ptr<cache::Stream> preservation;
    std::unique_ptr<cache::LeasedSlot> slot;
    std::optional<cache::IndexEntryId> live;
    std::unique_ptr<cache::ExecutionHistory> history;
    // Identity of uninterrupted native execution; token equality alone does
    // not establish that a durable chunk belongs to this execution.
    std::shared_ptr<const ExecutionBranch> branch;
    std::shared_ptr<const cache::DiskDescription> durable;
    // The live frontier's prompt, to tell whether any checkpoint covers it.
    std::vector<cache::Token> live_tokens;
    // Its input identity, with the request's image-prefix boundaries: a
    // checkpoint inside the prompt carries the identity of the images before
    // it, so rebuilding this from the complete identity alone fails every
    // capture whose history ends before an image.
    cache::InputIdentity live_input;
    // Edges of replies within live_tokens, where a chat template trims
    // whitespace from message content: where a reply begins, and where it
    // ends or its final token begins. Kept across live continuations
    // (AlignToLiveFrontier, upstream #1158).
    std::vector<std::size_t> reply_starts, reply_ends;
    // Acquisition order; cold assignment replaces the oldest live frontier.
    std::uint64_t used{};
    bool busy{};
    // Paged rows: false once ReclaimRows emptied the slot, until it is leased.
    bool holds_rows{};
    // Busy because a queued disk write keeps the slot leased (SlotHold); it
    // returns to idle, with its live frontier, once the write finishes.
    bool writing{};
    // Length last handed to the writer on this branch. Do not retry
    // a failed slot hold until the frontier grows or the branch changes.
    std::size_t held_tried{};
    // Where the live frontier is, to lease it exactly for a capture.
    cache::BorrowedLocation live_location{};
    // When the live frontier was last committed.
    Clock::time_point idle_since{};
    // Length of the live frontier last queued by WriteBackIdle; reset with
    // the lineage (durable) when the slot starts another execution, and when
    // that write fails.
    std::size_t written_back{};
    // Length of the live frontier WriteBackIdle last tried, queued or not; it
    // retries once the frontier grows kUncoveredCaptureTokens past it.
    std::size_t write_back_tried{};
    // False when the request that left the live frontier asked to keep its
    // prompt off the disk (cache_persist=false): it is never captured.
    bool live_persist{true};
    // The rewind point of this slot's execution, a prefix of live_tokens;
    // dropped (after a disk write) whenever the slot is reset or restored.
    std::shared_ptr<RewindPoint> rewind;
    // The stable boundary of the request that left the live frontier.
    std::size_t live_stable{};
    // Its conversation sent a generated reply back rewritten: its requests
    // keep rewind points, and its idle and reassignment writes take the
    // rewind point instead of the frontier no later prompt continues.
    bool drops_reply{};
    // The current rewind boundary was published and released. Its generated
    // reply frontier must not become a replacement disk write on idle/reset.
    bool frontier_dead{};
    // A retry point on the live frontier. The complete prompt if it
    // can decode the retry, or a disk-backed stable prefix when the
    // last row must run. Like a rewind point it holds host arenas and
    // retained device rows. It stays until replaced, reset,
    // idle past reassignment_snapshot_idle or evicted for space. A disk
    // writer reads the same pieces. Publication makes this point the
    // first to yield space to other captures.
    std::shared_ptr<RewindPoint> prompt_end;
    // Without a disk: the rewind point a later one of this conversation
    // superseded (KeepSuperseded), charged to the held room like a held
    // prompt end and released with it (reset, idle, eviction).
    std::shared_ptr<RewindPoint> previous;

    // Under the cache mutex. Only the restored prefix survives a
    // branch change. An old write cannot cover the new execution.
    void SetBranch(std::shared_ptr<const ExecutionBranch> next,
                   std::span<const cache::Token> prefix = {}) {
      branch = std::move(next);
      if (prefix.empty() ||
          (durable && !Prefixes(durable->Manifest().tokens, prefix)))
        durable.reset();
      held_tried = written_back = write_back_tried = 0;
      frontier_dead = false;
    }
    void EraseLive(cache::PrefixIndex& index) {
      if (!live)
        return;
      index.Erase(*live);
      live.reset();
      live_tokens.clear();
    }
  };
  // Under the mutex: the idle slot whose rewind point or held prompt end
  // serves `prompt` deepest, beyond `live_floor` and at least at `floor`,
  // with its boundary and point.
  struct RewindChoice {
    std::size_t index, boundary;
    std::shared_ptr<RewindPoint> point;
    // The slot's held prompt end, not its rewind point.
    bool held{};
  };
  // With `whole`, a held prompt end equal to the whole prompt serves it too
  // (an unchanged retry, which decodes its next token from that state).
  [[nodiscard]] std::optional<RewindChoice> FindRewind(
      std::span<const cache::Token> prompt, const cache::InputIdentity& input,
      std::size_t live_floor = 0, std::size_t floor = 0,
      bool whole = false) const {
    std::optional<RewindChoice> best;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const auto& e = *entries[i];
      if (e.busy || !e.live || !e.holds_rows)
        continue;
      for (const auto& point : {e.rewind, e.prompt_end, e.previous}) {
        if (!point)
          continue;
        const auto n = point->tokens.size();
        // A kept earlier point serves as a held one does (it does not mark
        // the conversation as rewriting replies).
        const bool held = point != e.rewind;
        // Below the prompt end (the next token is decoded from it), aligned
        // (prefill continues it exactly), and still the slot's own history.
        // Only a complete prompt captured after the first token
        // can decode the next token of the same prompt.
        const bool exact =
            held && point->decodes && whole && n == prompt.size();
        if (!n || (n >= prompt.size() && !exact) ||
            (!exact && n % prefill_alignment != 0) || n <= live_floor ||
            n < floor || (best && n <= best->boundary) ||
            !Prefixes(point->tokens, prompt) ||
            !Prefixes(point->tokens, e.live_tokens) ||
            !std::ranges::equal(input.At(n), point->input))
          continue;
        best = RewindChoice{i, n, point, held};
      }
    }
    return best;
  }
  // An off-step prompt end a few tokens past a rewind point costs a
  // disk read where the point restores in place and prefills those tokens.
  // Use the same threshold for a pending write as for a published one.
  static std::size_t RewindFloor(const cache::DiskManifest& manifest) {
    const auto n = manifest.tokens.size();
    return manifest.purpose == cache::CheckpointPurpose::kPromptEnd &&
                   n > kUncoveredCaptureTokens
               ? n - kUncoveredCaptureTokens
               : n;
  }
  // A longer prompt can only continue an aligned prefill boundary, or
  // a generated frontier. A whole prompt has no more prefill.
  bool CanRestore(std::size_t boundary, std::size_t prompt_tokens, bool whole,
                  bool generated) const {
    return boundary < prompt_tokens
               ? boundary % prefill_alignment == 0 || generated
               : whole && boundary == prompt_tokens;
  }
  bool CanRestore(const cache::PrefixCandidate& candidate,
                  std::size_t prompt_tokens, bool whole) const {
    return !candidate.live && CanRestore(candidate.boundary, prompt_tokens,
                                         whole, AnyPosition(candidate));
  }
  struct IndexedReuse {
    Entry* slot{};
    std::size_t live{}, stored{}, rewind_floor{};
    std::size_t Reached() const { return std::max(live, stored); }
  };
  // Under the mutex: only the selected live frontier can continue in
  // place. An older stored checkpoint may still be usable if the deepest
  // one is unaligned. Admission and publication waits need the same choice.
  [[nodiscard]] IndexedReuse ReuseFrom(const cache::PrefixLookup& found,
                                       std::size_t prompt_tokens,
                                       bool whole) const {
    IndexedReuse result;
    if (found.selected && found.selected->live) {
      auto* slot = entries.at(found.selected->live->slot.value - 1).get();
      if (!slot->busy) {
        // Admission reserves this slot even when the final row must run.
        // In that case Acquire resets it instead of reusing the whole prompt.
        result.slot = slot;
        if (whole || found.selected->boundary < prompt_tokens)
          result.live = found.selected->boundary;
      }
    }
    for (const auto& candidate : found.candidates) {
      if (!CanRestore(candidate, prompt_tokens, whole))
        continue;
      result.stored = std::max<std::size_t>(result.stored, candidate.boundary);
      result.rewind_floor = std::max<std::size_t>(
          result.rewind_floor, candidate.durable
                                   ? RewindFloor(candidate.durable->Manifest())
                                   : candidate.boundary);
    }
    return result;
  }
  [[nodiscard]] std::optional<RewindChoice> FindRewind(
      const cache::PrefixLookup& found, std::span<const cache::Token> prompt,
      const cache::InputIdentity& input,
      const TextPromptContext* context) const {
    const bool whole = runner->ReusesWholePrompt(context);
    const auto reuse = ReuseFrom(found, prompt.size(), whole);
    return FindRewind(prompt, input, reuse.live, reuse.rewind_floor, whole);
  }
  // Under the mutex: the held prompt end of a busy slot that is this whole
  // prompt, in host memory only. An identical request admitted beside the
  // one continuing that slot's frontier restores it into another slot at
  // once, where it would otherwise wait for the prompt end's disk write (or
  // re-prefill its tail). Starting in the same step as its peer, it decodes
  // in step with it, as a restore from a RAM checkpoint would. Device-row
  // pieces stay with their slot, which is executing.
  // Without a disk, a busy slot's rewind point at this prompt's stable
  // boundary (StableBoundary, which replaces the held prompt end) serves it
  // too, within kUncoveredCaptureTokens of its end: the request prefills
  // the rest.
  [[nodiscard]] std::shared_ptr<RewindPoint> HeldElsewhere(
      std::span<const cache::Token> prompt, const cache::InputIdentity& input,
      bool whole) const {
    const auto host_only = [](const RewindPoint& point) {
      return point.device_bytes == 0 &&
             std::ranges::none_of(
                 point.pieces, [](const auto& piece) { return piece.device; });
    };
    std::shared_ptr<RewindPoint> best;
    for (const auto& e : entries) {
      if (!e->busy)
        continue;
      if (const auto& point = e->prompt_end;
          whole && point && point->decodes && host_only(*point) &&
          point->tokens.size() == prompt.size() &&
          std::ranges::equal(point->tokens, prompt) &&
          std::ranges::equal(input.At(prompt.size()), point->input))
        return point;
      const auto& point = e->rewind;
      if (queue || !point || !host_only(*point))
        continue;
      const auto n = point->tokens.size();
      if (!n || n >= prompt.size() || n % prefill_alignment != 0 ||
          n + kUncoveredCaptureTokens < prompt.size() ||
          (best && n <= best->tokens.size()) ||
          !Prefixes(point->tokens, prompt) ||
          !std::ranges::equal(input.At(n), point->input))
        continue;
      best = point;
    }
    return best;
  }
  // Under the mutex: the deepest queued disk write a request may restore
  // from its own captured bytes (DurableCapture::restorable) instead of
  // waiting for its publication: a prefix of `prompt` on the prefill
  // alignment (a live frontier copy at any position), or the whole prompt
  // when it decodes its next token. Only while it is queued, which holds
  // its pieces (DurableCapture::HoldRestorePieces).
  [[nodiscard]] std::shared_ptr<const DurableCapture> QueuedPoint(
      std::span<const cache::Token> prompt, const cache::InputIdentity& input,
      bool whole) const {
    std::shared_ptr<const DurableCapture> best;
    for (const auto& capture : pending_durable) {
      if (!capture || !capture->restorable)
        continue;
      const auto& tokens = capture->manifest.tokens;
      const auto n = tokens.size();
      if (!n ||
          !CanRestore(n, prompt.size(), whole && capture->decodes,
                      capture->manifest.purpose ==
                          cache::CheckpointPurpose::kGenerated) ||
          (best && n <= best->manifest.tokens.size()) ||
          capture->manifest.input != At(input, n) ||
          !Prefixes(tokens, prompt) || !capture->RestorableNow())
        continue;
      best = capture;
    }
    return best;
  }
  // What a restore from a queued write (QueuedPoint) holds from the choice
  // on, so the write ending meanwhile (the request's cold reset and
  // reassignment captures run before RestorePoint) cannot take its pieces:
  // each piece's owner or lent rows, in restore_pieces order. Holding
  // lent rows pins nothing; a reset of their slot gives them host copies.
  struct QueuedHold {
    std::shared_ptr<const DurableCapture> capture;
    std::vector<std::shared_ptr<const void>> owners;
    std::vector<std::shared_ptr<cache::BorrowedRows>> rows;
  };
  // Under the mutex: QueuedPoint, with its pieces held.
  [[nodiscard]] std::optional<QueuedHold> HoldQueued(
      std::span<const cache::Token> prompt, const cache::InputIdentity& input,
      bool whole) const {
    auto capture = QueuedPoint(prompt, input, whole);
    if (!capture)
      return std::nullopt;
    QueuedHold hold{capture, capture->restore_owners, {}};
    hold.rows.resize(capture->restore_pieces.size());
    for (std::size_t i = 0; i < hold.rows.size(); ++i) {
      const auto& piece = capture->restore_pieces[i];
      if (piece.device) {
        hold.owners[i] = piece.owner.lock();
        if (!hold.owners[i])
          return std::nullopt;
      } else if (!piece.data) {
        hold.rows[i] = piece.rows.lock();
        if (!hold.rows[i])
          return std::nullopt;
      }
    }
    return hold;
  }
  // The rewind point a request restores from `hold` (HoldQueued), not under
  // the mutex, or null when lent rows were retired (a reset without room for
  // their host copies). Lent rows are read as the writer reads them: through
  // a pin that holds their slot's reset back until the restore ends, or
  // from their host copies after one (copied to a scratch buffer). Nothing
  // else of a slot is read.
  [[nodiscard]] std::shared_ptr<RewindPoint> RestorePoint(
      const QueuedHold& hold) const {
    const auto& capture = *hold.capture;
    try {
      auto point = std::make_shared<RewindPoint>();
      point->tokens = capture.manifest.tokens;
      point->input = capture.manifest.input;
      point->positions = capture.restore_positions;
      point->pieces.reserve(capture.restore_pieces.size());
      for (std::size_t i = 0; i < capture.restore_pieces.size(); ++i) {
        const auto& piece = capture.restore_pieces[i];
        RewindPoint::Piece restored{piece.component,
                                    piece.private_state,
                                    piece.first,
                                    piece.end,
                                    {},
                                    {},
                                    false};
        if (piece.data) {
          restored.owner = hold.owners[i];
          restored.bytes = {piece.data, piece.bytes};
          restored.device = piece.device;
          (piece.device ? point->device_bytes : point->host_bytes) +=
              piece.bytes;
          point->pieces.push_back(std::move(restored));
          continue;
        }
        const auto& rows = *hold.rows[i];
        // Pinned in their slot, or (after a reset) copied from their host
        // copies, decided under the rows' lock; coverage only grows, so the
        // copy then succeeds. Only that path takes a scratch buffer.
        if (auto pin = rows.PinUnlessHosted(piece.offset, piece.bytes)) {
          auto held = std::make_shared<cache::RowPin>(std::move(*pin));
          restored.bytes = held->Bytes().subspan(piece.offset, piece.bytes);
          // In the slot (device rows), or materialized backing (host).
          (held->Location() ? point->device_bytes : point->host_bytes) +=
              piece.bytes;
          restored.owner = std::move(held);
        } else {
          auto copy = std::make_shared_for_overwrite<std::byte[]>(piece.bytes);
          if (!rows.CopyHosted(piece.offset,
                               std::span<std::byte>(copy.get(), piece.bytes)))
            throw std::logic_error("hosted rows lost their copies");
          restored.bytes = {copy.get(), piece.bytes};
          restored.owner = std::move(copy);
          point->host_bytes += piece.bytes;
        }
        point->pieces.push_back(std::move(restored));
      }
      return point;
    } catch (const std::exception& error) {
      try {
        Logger::Info("cache",
                     "schema=component-cache-v1 event=queued_restore_refused "
                     "checkpoint_id=" +
                         std::to_string(capture.manifest.checkpoint.value) +
                         " reason=\"" + error.what() + "\"");
      } catch (...) {
      }
      return {};
    }
  }
  // Under the mutex: whether `point` is the stable boundary of the request
  // that left the live frontier, so it, not the frontier, is what the
  // conversation's next prompt continues. An older point (the newest capture
  // was refused) leaves the frontier its own writes.
  static bool RewindCurrent(const Entry& e, const RewindPoint& point) {
    return e.live &&
           point.tokens.size() + kUncoveredCaptureTokens >= e.live_stable &&
           Prefixes(point.tokens, e.live_tokens);
  }
  // Under the mutex: whether `prompt` rewrites the generated reply of an
  // idle live frontier: it repeats that frontier's prompt through its stable
  // boundary but not the whole frontier.
  [[nodiscard]] bool RewritesReply(std::span<const cache::Token> prompt,
                                   const cache::InputIdentity& input) const {
    return std::ranges::any_of(entries, [&](const auto& e) {
      const auto n = e->live_stable;
      return !e->busy && e->live && n && n < e->live_tokens.size() &&
             n <= prompt.size() &&
             std::equal(e->live_tokens.begin(), e->live_tokens.begin() + n,
                        prompt.begin()) &&
             !Prefixes(e->live_tokens, prompt) &&
             std::ranges::equal(input.At(n), e->live_input.At(n));
    });
  }
  // A live frontier this many tokens or more past every checkpoint of its
  // prompt is captured before its slot is reset for another request.
  static constexpr std::size_t kUncoveredCaptureTokens = 64;
  // Back-off after the persistence queue refuses an idle rewind write.
  static constexpr std::chrono::seconds kIdleRetryDelay{30};
  static bool Prefixes(std::span<const cache::Token> prefix,
                       std::span<const cache::Token> tokens) {
    return prefix.size() <= tokens.size() &&
           std::equal(prefix.begin(), prefix.end(), tokens.begin());
  }
  // Tokens of the live frontier a durable checkpoint holds.
  static std::size_t Durable(const Entry& e) {
    return e.durable && Prefixes(e.durable->Manifest().tokens, e.live_tokens)
               ? e.durable->Manifest().tokens.size()
               : 0;
  }
  // Also counting a write-back still queued, as its completion will.
  static std::size_t Covered(const Entry& e) {
    return std::max(e.written_back, Durable(e));
  }
  struct Uncovered {
    std::size_t index;
    cache::BorrowedLocation location;
    std::vector<cache::Token> tokens;
    cache::InputIdentity input;
  };
  // Keeps an idle slot leased for a queued disk write that reads it, so its
  // rows stay unchanged; releasing it (when the worker drops the job) returns
  // the slot, live frontier intact, to admission.
  struct SlotHold {
    SlotHold(Impl* cache, Entry* entry, cache::SlotLease slot)
        : cache(cache), entry(entry), slot(std::move(slot)) {
      const std::lock_guard lock(cache->mutex);
      entry->writing = true;
    }
    SlotHold(const SlotHold&) = delete;
    ~SlotHold() {
      try {
        // The write only read the slot: its generation stays valid.
        slot.Commit();
      } catch (...) {
      }
      const std::lock_guard lock(cache->mutex);
      entry->writing = false;
      entry->busy = false;
    }
    Impl* cache;
    Entry* entry;
    cache::SlotLease slot;
  };
  // Under the mutex: preserve an existing write instead of capturing the
  // same frontier again. A slot reset cannot invalidate retained rows or
  // a host snapshot. A write that borrows rows still needs a separate copy.
  // Keep checks acceptance and protects against replacement in one step.
  [[nodiscard]] bool KeepFrontierWrite(const Entry& e) const {
    return std::ranges::any_of(pending_durable, [&](const auto& capture) {
      return capture &&
             capture->manifest.purpose ==
                 cache::CheckpointPurpose::kGenerated &&
             std::ranges::equal(capture->manifest.tokens, e.live_tokens) &&
             std::ranges::equal(capture->manifest.input,
                                e.live_input.At(e.live_tokens.size())) &&
             (capture->keeps_frontier || capture->OwnsItsPieces()) &&
             queue->Keep(capture->manifest.checkpoint);
    });
  }
  // A regular or learned boundary still being written can cover a reset
  // just as it would after publication, if it can resume a longer prompt
  // and no reset can invalidate its rows. A prompt end alone cannot
  // establish the stable fallback a later request needs.
  [[nodiscard]] bool NearbyBoundary(const Entry& e,
                                    const DurableCapture& capture) const {
    using enum cache::CheckpointPurpose;
    const auto& m = capture.manifest;
    const auto n = m.tokens.size();
    return (m.purpose == kPrompt || m.purpose == kLearned) && n &&
           n <= e.live_tokens.size() &&
           e.live_tokens.size() - n <= kUncoveredCaptureTokens &&
           n % prefill_alignment == 0 &&
           std::ranges::equal(m.input, e.live_input.At(n)) &&
           Prefixes(m.tokens, e.live_tokens) && capture.OwnsItsPieces();
  }
  // Under the mutex: the entry's live frontier when no checkpoint comes within
  // kUncoveredCaptureTokens of it.
  [[nodiscard]] std::optional<Uncovered> UncoveredLive(std::size_t i) const {
    const auto& e = *entries[i];
    // A regular boundary already has to survive pressure. Prefer it to a
    // shared prefix so a new group can still displace the covered prefix.
    const auto keep = [&](cache::CheckpointPurpose purpose) {
      return std::ranges::any_of(pending_durable, [&](const auto& capture) {
        return capture && capture->manifest.purpose == purpose &&
               NearbyBoundary(e, *capture) &&
               queue->Keep(capture->manifest.checkpoint);
      });
    };
    if (e.frontier_dead || !e.live ||
        e.live_tokens.size() < kUncoveredCaptureTokens ||
        index.HasCheckpoint({identity, e.live_tokens, e.live_input},
                            e.live_tokens.size() - kUncoveredCaptureTokens) ||
        KeepFrontierWrite(e) || keep(cache::CheckpointPurpose::kPrompt) ||
        keep(cache::CheckpointPurpose::kLearned))
      return {};
    return Uncovered{i, e.live_location, e.live_tokens, e.live_input};
  }
  std::shared_ptr<TextModelRunner> runner;
  std::string kv_cache_type = runner->Descriptor().kv_cache_type;
  std::uint32_t kv_layout_version = runner->Descriptor().kv_layout_version;
  const std::size_t prefill_alignment = std::max<std::size_t>(
      1, runner->Descriptor().capabilities.prefill_alignment);
  cache::ResourceLedger ledger;
  std::unique_ptr<ComponentCacheResources> resources;
  cache::Identity identity;
  cache::CompatibilityDigest digest;
  cache::DiskFileId nonce{};
  // Durable descriptions in the index retain a Store facade until index
  // teardown has finished using its publication pins.
  std::unique_ptr<cache::DiskStore> disk;
  cache::PrefixIndex index;
  mutable std::mutex mutex;
  // Supersede's completion takes mutex. Serialize arena displacements across
  // that callback so two captures cannot each remove the other's fallback.
  std::mutex displacement_mutex;
  // Snapshot-arena bytes the host pieces of rewind points occupy, whole
  // arenas, while a point or a disk job of one holds them (RewindArenas).
  std::atomic<std::size_t> rewind_arena_bytes{};
  [[nodiscard]] std::size_t RewindArenaBudget() const {
    return resources->reassignment_snapshot_bytes / 4;
  }
  // Held prompt ends without a disk job use this separate room (whole
  // arenas, at most HeldBudget()). Disk-backed points use rewind arenas.
  std::atomic<std::size_t> held_arena_bytes{};
  // held_capture_bytes, at most a quarter of the host snapshot budget.
  std::size_t held_budget{};
  [[nodiscard]] std::size_t HeldBudget() const {
    return snapshot_pool ? held_budget : 0;
  }
  std::vector<std::unique_ptr<Entry>> entries;
  std::uint64_t clock{};
  std::unique_ptr<cache::DiskCatalog> catalog;
  std::unique_ptr<cache::StreamedStore> streaming;
  // Under `mutex`: the queued prompt end a replay waits for
  // (PendingPublication), or 0. While it is still queued and the retry's
  // longest wait lasts, the writer does not yield to model work. One slot: a
  // later retry's write replaces it.
  std::uint64_t hurry{0};
  Clock::time_point hurry_until{};
  std::unique_ptr<cache::PersistenceQueue> queue;
  // Two batches can overlap when slots are reassigned before writes drain.
  // Each can queue a prompt boundary, its end and a generated frontier.
  static constexpr std::size_t kMinPersistenceDepth = 8;
  static std::size_t PersistenceDepth(std::size_t sessions) {
    const auto batch =
        SaturatingAdd(SaturatingAdd(sessions, sessions), sessions);
    return std::max(kMinPersistenceDepth, SaturatingAdd(batch, batch));
  }
  std::size_t persistence_depth{kMinPersistenceDepth};
  // The last WriteBackIdle skipped a frontier for its own pending write.
  std::atomic<bool> write_back_deferred{false};
  std::vector<std::shared_ptr<DurableCapture>> pending_durable;
  std::size_t disk_capacity{}, disk_step{};
  // Under the mutex: published off-step prompt ends (kPromptEnd), oldest
  // first. The latest end and a possible nearby fork point count against
  // the same kPromptEndsPerSession budget (SupersedePromptEnds).
  // Ids only: a prompt end retired another way leaves nothing charged here.
  std::vector<cache::CheckpointId> prompt_ends;
  static constexpr std::size_t kPromptEndsPerSession = 2;
  // Under the mutex: a metadata fit started above the allowance and not yet
  // an eighth below it (FitDiskMetadata).
  bool metadata_fitting{};
  // Under the mutex: a queued or active disk job reads device rows kept for
  // it (a capture's retained rows), which return to a shared pool when it
  // ends.
  [[nodiscard]] bool WritesHoldDeviceRows() const {
    return std::ranges::any_of(pending_durable, [](const auto& capture) {
      return capture && capture->device_rows;
    });
  }
  // Components whose completed chunks the adapter retains in device storage.
  std::vector<cache::ComponentId> device_components;
  // Host arenas of reassignment snapshots, null when disabled; the arenas a
  // queued job holds keep it alive.
  std::shared_ptr<SnapshotPool> snapshot_pool;
  cache::ResourceCharge metadata;
  // Under the mutex: whether a capture queued for the disk holds a prefix of
  // the query's prompt at or before its stable boundary, with its inputs.
  // Like a published checkpoint there, it is the fallback a later edit after
  // that boundary restores, so the request may consume a live frontier past
  // it (an unchanged retry continues its frontier instead of prefilling the
  // whole prompt again while the boundary is still on its way to disk).
  [[nodiscard]] bool PendingFallback(const cache::PrefixQuery& query) const {
    if (!query.stable_prefix_tokens)
      return false;
    return std::ranges::any_of(pending_durable, [&](const auto& capture) {
      // Any queued job attests, kept under pressure or not: an ordinary
      // capture a newer job replaces (and so never publishes) costs a later
      // edit after the boundary its reuse, as an evicted checkpoint would,
      // never correctness. Without the KV pool nothing is kept under
      // pressure, and an unchanged retry would prefill cold again.
      if (!capture)
        return false;
      const auto& tokens = capture->manifest.tokens;
      return !tokens.empty() && tokens.size() <= query.stable_prefix_tokens &&
             tokens.size() <= query.tokens.size() &&
             std::equal(tokens.begin(), tokens.end(), query.tokens.begin()) &&
             std::ranges::equal(query.input.At(tokens.size()),
                                capture->manifest.input);
    });
  }
  // A lookup only reads the index, but its result charges metadata: without
  // room it finds nothing, and the request runs cold instead of failing.
  // Queued captures attest a stable fallback (PendingFallback).
  [[nodiscard]] cache::PrefixLookup Lookup(cache::PrefixQuery query) const {
    try {
      if (PendingFallback(query))
        query.stable_prefix_tokens = 0;
      return index.Lookup(query);
    } catch (const std::exception& error) {
      try {
        Logger::Info("cache", std::string("schema=component-cache-v1 "
                                          "event=lookup_failed reason=") +
                                  error.what());
      } catch (...) {
      }
      return {};
    }
  }
  // Bytes a capture at `positions` copies out of the slot (private states,
  // tails and rows the device does not retain), beyond its lineage.
  [[nodiscard]] std::size_t CaptureCopyBytes(
      const cache::ExecutionHistory& history,
      std::span<const cache::ComponentPosition> positions) const {
    return history.NewPayloadBytes(positions, device_components);
  }

  Impl(std::shared_ptr<TextModelRunner> runner, std::size_t count,
       const std::optional<TextRunnerDiskCacheOptions>& options,
       std::size_t host_ceiling)
      : runner(std::move(runner)),
        // Disk transfers lease one fixed pinned staging buffer. Its size does
        // not change restore or write speed (#562), and a larger one only
        // takes pinned RAM and device heap from the sessions. Writes may also
        // queue device-read pieces ahead (ReadAheadBytes). Slots allocate
        // under the host ceiling; what they pin stays charged afterwards.
        ledger(
            {SaturatingAdd(SaturatingAdd(host_ceiling, MetadataBytes(options)),
                           options ? cache::kDefaultDiskStagingBytes +
                                         ReadAheadBytes(host_ceiling)
                                   : 0),
             SaturatingAdd(host_ceiling, MetadataBytes(options)),
             options ? cache::kDefaultDiskStagingBytes +
                           ReadAheadBytes(host_ceiling)
                     : 0,
             SaturatingAdd(host_ceiling, MetadataBytes(options))}),
        resources(this->runner->CreateComponentCacheResources(ledger)),
        identity(resources->adapter->CompatibilityIdentity()),
        index(ledger),
        persistence_depth(PersistenceDepth(count)),
        pending_durable(SaturatingAdd(persistence_depth, persistence_depth)) {
    metadata =
        ledger
            .Reserve(cache::ResourceCategory::kMetadata,
                     SaturatingAdd(sizeof(Impl),
                                   pending_durable.size() *
                                       sizeof(std::shared_ptr<DurableCapture>)))
            .Convert();
    held_budget =
        std::min(resources->held_capture_bytes, HostSnapshotBudgetBytes() / 4);
    if (resources->reassignment_snapshot_bytes &&
        (resources->snapshot_allocate || resources->staging))
      // Without a disk cache, held prompt ends stay with their slots: room
      // for them on top.
      snapshot_pool = std::make_shared<SnapshotPool>(
          SaturatingAdd(resources->reassignment_snapshot_bytes,
                        options ? 0 : held_budget),
          resources->reassignment_snapshot_idle,
          resources->snapshot_allocate ? resources->snapshot_allocate
                                       : resources->staging);
    for (const auto& d : resources->adapter->Components())
      if (resources->adapter->RetainsRows(d.id))
        device_components.push_back(d.id);
    crypto::Sha256Hasher hash;
    hash.Update(identity);
    digest = hash.Finish();
    if (!platform::FillRandomBytes(nonce))
      throw std::runtime_error("cannot obtain cache publication nonce");
    index.Register(identity, resources->adapter->Components(), digest);
    if (options) {
      const auto row_bytes =
          cache::MinimumStagingBytes(resources->adapter->Components());
      if (cache::kDefaultDiskStagingBytes < row_bytes)
        throw std::logic_error("a " + std::to_string(row_bytes) +
                               "-byte cache row exceeds the disk staging "
                               "buffer");
      if (options->staging_capacity_bytes)
        throw std::invalid_argument(
            std::string(kComponentCacheRejectsDiskStaging));
      // Take directory ownership before slots allocate, so a second server
      // fails before claiming their memory.
      disk = std::make_unique<cache::DiskStore>(ledger, options->directory,
                                                options->capacity_bytes);
    }
    for (std::size_t i = 0; i < count; ++i) {
      auto entry = std::make_unique<Entry>();
      entry->preservation = Stream();
      entry->slot = std::make_unique<cache::LeasedSlot>(
          ledger, *resources->adapter, *entry->preservation,
          cache::SlotId{i + 1});
      entries.push_back(std::move(entry));
    }
    if (options) {
      catalog = std::make_unique<cache::DiskCatalog>(
          ledger, *disk, index, DiskMetadataAllowance(*options));
      for (const auto& durable : disk->Entries()) {
        cache::ExecutionHistory::ObserveDurableId(
            durable.Manifest().checkpoint);
        if (durable.Manifest().compatibility == digest) {
          auto description = catalog->Find(durable.Manifest().checkpoint);
          (void)index.Insert(identity, description);
          if (description && durable.Manifest().purpose ==
                                 cache::CheckpointPurpose::kPromptEnd)
            prompt_ends.push_back(durable.Manifest().checkpoint);
        }
      }
      std::ranges::sort(prompt_ends, {}, &cache::CheckpointId::value);
    }
    // The slots allocated under the host ceiling; what they pinned stays
    // charged. Above that the ledger holds only metadata and disk staging:
    // there is no RAM checkpoint tier (held points use the snapshot pool).
    const auto pinned = resources->pinned_bytes ? resources->pinned_bytes() : 0;
    // A catalog already past its share keeps the base room above it, so
    // admissions are not refused from the start.
    const auto limit = std::min(
        ledger.Limits().ram_bytes,
        std::max(
            SaturatingAdd(pinned, MetadataBytes(options)),
            SaturatingAdd(ledger.Snapshot().ram_bytes, kMetadataBaseBytes)));
    const auto staging = ledger.Limits().staging_bytes;
    ledger.ConstrainLimits(
        {SaturatingAdd(limit, staging), limit, staging, limit});
    if (options) {
      streaming = std::make_unique<cache::StreamedStore>(
          ledger, *disk, cache::kDefaultDiskStagingBytes, resources->staging,
          resources->stream,
          resources->reserve_stream ? ReadAheadBytes(host_ceiling) : 0,
          resources->reserve_stream);
      disk_capacity = options->capacity_bytes;
      disk_step = options->min_checkpoint_step_tokens;
      disk->ReclaimOrphans();
      if (disk->Stats().managed_bytes > disk_capacity) {
        // A lowered --cache-disk-bytes keeps its meaning: reclaim orphans and
        // temporaries first, then evict the oldest checkpoints by creation
        // (startup has no use history) to fit.
        disk->WaitForReclamation();
        std::size_t evicted{};
        while (disk->Stats().managed_bytes > disk_capacity &&
               catalog->EvictOne())
          ++evicted;
        const auto managed = disk->Stats().managed_bytes;
        const auto fields = " managed_bytes=" + std::to_string(managed) +
                            " capacity_bytes=" + std::to_string(disk_capacity);
        if (evicted)
          Logger::Info("cache",
                       "schema=component-cache-v1 event=disk_evicted "
                       "reason=budget entries=" +
                           std::to_string(evicted) + fields);
        if (managed > disk_capacity)
          Logger::Warn(
              "cache",
              "schema=component-cache-v1 event=disk_over_budget" + fields);
      }
      FitRecoveredMetadata();
      // A restart with fewer sessions keeps the prompt-end bound. Orphan
      // reclamation holds the store lock meanwhile (retirement only tries it).
      if (prompt_ends.size() > kPromptEndsPerSession * entries.size()) {
        try {
          disk->WaitForReclamation();
        } catch (const std::exception&) {
        }
        SupersedePromptEnds(nullptr);
      }
      queue = std::make_unique<cache::PersistenceQueue>(
          // Sources pin no ledger-charged payload: they read the slot,
          // retained device rows or host snapshot arenas. The queue needs a
          // nonzero bound; one byte refuses any job that would.
          ledger, *streaming, persistence_depth, 1,
          [this] {
            const std::lock_guard lock(mutex);
            // A replay waits for a queued prompt end
            // (PendingPublication): the writes up to it do not yield. The
            // mark ends with its write (published, failed, superseded or
            // refused) or the retry's longest wait.
            if (hurry != 0) {
              if (Clock::now() < hurry_until &&
                  std::ranges::any_of(pending_durable, [&](const auto& c) {
                    return c && c->manifest.checkpoint.value == hurry;
                  }))
                return true;
              hurry = 0;
            }
            // A slot held for this queue's own write runs no model work.
            return std::ranges::none_of(entries, [](const auto& entry) {
              return entry->busy && !entry->writing;
            });
          },
          [this](cache::CheckpointId id, bool success,
                 const cache::TransferTiming& timing) {
            Completed(id, success, timing);
          },
          [this](const cache::DiskManifest& manifest) {
            return ReclaimDisk(manifest);
          });
    }
    WarmSnapshotArenas();
    Logger::Info(
        "cache",
        "schema=component-cache-v1 event=configured sessions=" +
            std::to_string(count) + " metadata_limit_bytes=" +
            std::to_string(limit) + " staging_capacity_bytes=" +
            std::to_string(ledger.Limits().staging_bytes) +
            " snapshot_capacity_bytes=" +
            std::to_string(
                snapshot_pool ? resources->reassignment_snapshot_bytes : 0) +
            " disk_capacity_bytes=" + std::to_string(disk_capacity) +
            " disk_metadata_allowance_bytes=" +
            std::to_string(catalog ? catalog->MetadataAllowance() : 0) +
            " disk_read_ahead_bytes=" +
            std::to_string(streaming ? streaming->ReadAheadBytes() : 0) +
            " slot_pinned_bytes=" + std::to_string(pinned));
  }
  // Takes, then returns to the pool, the snapshot arenas a capture of a
  // short prompt uses (its private states and partial tails, in standard
  // arenas, plus one for packing), so the first capture after load reuses
  // pooled arenas instead of pinning new ones before its first token. The
  // pool charges them as any capture's (it holds them until its idle trim);
  // a refusal only leaves the first capture to allocate. The pool's idle
  // trim (reassignment_snapshot_idle) frees them again if no capture comes
  // first, so this serves a first request within that period.
  void WarmSnapshotArenas() noexcept {
    if (resources->warm_snapshot_arenas)
      PoolShortCaptureArenas("snapshot_arenas_warmed");
  }
  SnapshotPool::Taken TakeSnapshotArenas(std::span<const std::size_t> sizes) {
    return snapshot_pool->Take(sizes, [&](std::size_t bytes) {
      return bytes <= HostSnapshotCeilingBytes() &&
             (!resources->snapshot_room || resources->snapshot_room(bytes));
    });
  }
  // Takes and returns one short capture's arenas (WarmSnapshotArenas): the
  // pool keeps at least that many free, reusing pooled ones and pinning only
  // the missing ones. Logs `event` with what it allocated.
  void PoolShortCaptureArenas(const char* event) noexcept {
    if (!snapshot_pool)
      return;
    try {
      const auto arena = ArenaPacking(*resources).size;
      std::vector<std::size_t> sizes;
      std::size_t packed = 0;
      const auto add = [&](std::size_t bytes) {
        if (!bytes)
          return;
        // A piece larger than an arena takes one of its own exact size,
        // which a warmed one rarely matches: not warmed.
        if (bytes <= arena)
          packed += ArenaPacking::PageBytes(bytes);
      };
      // A one-row prompt: every private state, and one row of each
      // component's tail.
      for (const auto& d : resources->adapter->Components())
        add(d.kind == cache::ComponentKind::kPrivateState
                ? cache::PrivateStateBytes(d, 1)
                : d.row_bytes);
      if (packed)
        sizes.insert(sizes.end(), (packed + arena - 1) / arena + 1, arena);
      const auto started = Clock::now();
      auto taken = TakeSnapshotArenas(sizes);
      if (taken.allocated || !taken.refused.empty())
        Logger::Info(
            "cache",
            std::string("event=") + event +
                " arenas=" + std::to_string(taken.arenas.size()) +
                " bytes=" + std::to_string(taken.allocated) + " refused=" +
                (taken.refused.empty() ? "none" : taken.refused) + " ms=" +
                std::to_string(std::chrono::duration<double, std::milli>(
                                   Clock::now() - started)
                                   .count()));
    } catch (...) {
    }
  }
  // Metadata room the ledger keeps (kMetadataBaseBytes, kMetadataDiskShare).
  static std::size_t MetadataBytes(
      const std::optional<TextRunnerDiskCacheOptions>& options) {
    return SaturatingAdd(
        kMetadataBaseBytes,
        options ? options->capacity_bytes / kMetadataDiskShare : 0);
  }
  // What disk checkpoints' own metadata may hold (cache::DiskCatalog's
  // allowance, upstream #1471): the disk share of the metadata room. The
  // base room stays for the index, histories and in-flight persistence, so
  // a deep conversation's quadratic manifests retire old checkpoints before
  // they fill the ledger and refuse every later publication and commit.
  static std::size_t DiskMetadataAllowance(
      const TextRunnerDiskCacheOptions& options) {
    return std::max(options.capacity_bytes / kMetadataDiskShare,
                    kMinDiskMetadataAllowanceBytes);
  }
  // A disk checkpoint retired for the metadata allowance (`reason`) decides
  // which conversations survive a restart: name it.
  void LogDiskEviction(const cache::DiskDescription& victim,
                       const char* reason) const {
    const auto& manifest = victim.Manifest();
    try {
      Logger::Info(
          "cache",
          std::string("schema=component-cache-v1 event=disk_evicted reason=") +
              reason +
              " checkpoint_id=" + std::to_string(manifest.checkpoint.value) +
              " tokens=" + std::to_string(manifest.tokens.size()) +
              " payload_bytes=" + std::to_string(PayloadBytes(manifest)) +
              " metadata_bytes=" + std::to_string(catalog->MetadataBytes()) +
              " allowance_bytes=" +
              std::to_string(catalog->MetadataAllowance()));
    } catch (...) {
    }
  }
  ~Impl() {
    // Settle immutable-source readers before slots/resources/index unwind.
    if (queue)
      queue->Drain();
    for (auto& entry : entries) {
      // Retained rows return to the backend before the slots unwind.
      entry->rewind.reset();
      entry->prompt_end.reset();
      entry->previous.reset();
    }
  }
  // Startup, after orphan reclamation (retirement refuses to run before it
  // when a manifest was rejected): recovered checkpoints over the disk
  // metadata allowance retire, oldest by creation first. Advisory: a
  // failure leaves them, and the server starts.
  void FitRecoveredMetadata() {
    if (!catalog->OverMetadataAllowance())
      return;
    try {
      disk->WaitForReclamation();
      if (const auto evicted = catalog->FitMetadata([&](const auto& victim) {
            LogDiskEviction(*victim, "metadata");
          }))
        Logger::Info(
            "cache",
            "schema=component-cache-v1 event=disk_evicted reason=metadata "
            "entries=" +
                std::to_string(evicted) + " metadata_bytes=" +
                std::to_string(catalog->MetadataBytes()) + " allowance_bytes=" +
                std::to_string(catalog->MetadataAllowance()));
    } catch (const std::exception& error) {
      Logger::Warn("cache",
                   std::string("schema=component-cache-v1 "
                               "event=disk_metadata_fit_failed reason=") +
                       error.what());
    }
    if (catalog->OverMetadataAllowance())
      Logger::Warn(
          "cache",
          "schema=component-cache-v1 event=disk_over_metadata_allowance "
          "metadata_bytes=" +
              std::to_string(catalog->MetadataBytes()) + " allowance_bytes=" +
              std::to_string(catalog->MetadataAllowance()));
  }
  // Queue worker, after a publication was tracked: once disk metadata is
  // over its allowance, retires least recently used checkpoints until it is
  // an eighth below (over later publications if needed: metadata_fitting),
  // at most kMetadataEvictions per publication. Each victim leaves the
  // catalog under the mutex; its unlinks and syncs (0.5-1 s for a deep
  // conversation) run after it is released (as in ReclaimDisk and
  // SupersedePromptEnds), so a decode step's capture checks never wait for
  // them. Advisory.
  void FitDiskMetadata() noexcept {
    try {
      {
        const std::lock_guard lock(mutex);
        if (!catalog || !(metadata_fitting || catalog->OverMetadataAllowance()))
          return;
        metadata_fitting = true;
      }
      for (std::size_t i = 0; i < cache::DiskCatalog::kMetadataEvictions; ++i) {
        cache::DiskRetirement retirement;
        {
          const std::lock_guard lock(mutex);
          std::shared_ptr<const cache::DiskDescription> evicted;
          if (!catalog->AboveMetadataTarget()) {
            metadata_fitting = false;
            return;
          }
          if (!catalog->EvictOne(&evicted, &retirement))
            return;
          if (evicted)
            LogDiskEviction(*evicted, "metadata");
        }
        retirement.Finish();
      }
    } catch (...) {
      // Retirement is advisory; a failed one leaves the checkpoints.
    }
  }
  // Persistence completion of checkpoint `id` (queue worker).
  void Completed(cache::CheckpointId id, bool success,
                 const cache::TransferTiming& timing) {
    std::shared_ptr<DurableCapture> completed;
    const bool published = CompletedLocked(id, success, timing, completed);
    if (!published)
      return;
    if (completed &&
        completed->manifest.purpose == cache::CheckpointPurpose::kPromptEnd)
      SupersedePromptEnds(completed.get());
    FitDiskMetadata();
  }
  // Queue worker, after off-step prompt end `capture` published: retires
  // the tracked prompt ends it continues (a strict prefix of it with the
  // same inputs), except the closest usable parent of a short branch.
  // Then, also without a capture (startup), retire the least recently used
  // beyond kPromptEndsPerSession per session. A prompt end that is a slot's
  // durable ancestor stays (that slot's next capture shares its chunk
  // files), as does a pinned or busy one; each is retried at the next
  // publication. One retirement per hold of the mutex, its disk work after
  // it, as FitDiskMetadata. Advisory.
  void SupersedePromptEnds(const DurableCapture* capture) noexcept {
    try {
      std::vector<std::pair<cache::CheckpointId, const char*>> victims;
      {
        const std::lock_guard lock(mutex);
        if (!catalog)
          return;
        // Prompt ends retired another way (LRU, metadata, invalidation)
        // leave the list; the others resolve for this pass only.
        std::vector<std::shared_ptr<const cache::DiskDescription>> listed;
        std::erase_if(prompt_ends, [&](const cache::CheckpointId id) {
          auto description = catalog->Find(id);
          if (!description)
            return true;
          listed.push_back(std::move(description));
          return false;
        });
        const auto published = [&](const cache::CheckpointId id) {
          return capture && id == capture->manifest.checkpoint;
        };
        if (capture && std::ranges::none_of(prompt_ends, published))
          return;  // Untracked: it supersedes nothing.
        const auto kept_by_slot = [&](const cache::CheckpointId id) {
          // Only a slot that continues: an idle slot without a live
          // frontier starts cold (and drops its ancestor) when leased.
          return std::ranges::any_of(entries, [&](const auto& e) {
            return (e->busy || e->live) && e->durable &&
                   e->durable->Manifest().checkpoint == id;
          });
        };
        std::vector<std::pair<std::uint64_t, cache::CheckpointId>> others;
        const cache::DiskManifest* parent = nullptr;
        for (const auto& description : listed) {
          const auto& m = description->Manifest();
          if (published(m.checkpoint))
            continue;
          if (capture && m.compatibility == digest &&
              m.tokens.size() < capture->manifest.tokens.size() &&
              Prefixes(m.tokens, capture->manifest.tokens) &&
              m.input == At(capture->prompt_inputs, m.tokens.size())) {
            // The next sibling can arrive after this write completes.
            // Within the rewind slack, keeping one long prefix serves
            // every sibling and the original conversation. A shorter
            // prompt can be replayed within the slack even from zero.
            const auto n = m.tokens.size();
            const auto* retire = &m;
            if (n > kUncoveredCaptureTokens &&
                n >= RewindFloor(capture->manifest) &&
                CanRestore(n, capture->manifest.tokens.size(), false, false) &&
                (!parent || n > parent->tokens.size()))
              std::swap(parent, retire);
            if (retire && !kept_by_slot(retire->checkpoint))
              victims.emplace_back(retire->checkpoint, "superseded");
            continue;
          }
          others.emplace_back(catalog->LastUsed(m.checkpoint), m.checkpoint);
        }
        const auto cap = kPromptEndsPerSession * entries.size();
        auto kept = prompt_ends.size() - victims.size();
        // Least recently used first; ties (unused since startup) oldest.
        std::ranges::sort(others, {}, [](const auto& other) {
          return std::pair{other.first, other.second.value};
        });
        // Prefer the fork to older leaves, within the same cap. Leave
        // catalog recency unchanged for unrelated evictions.
        if (parent)
          others.emplace_back(catalog->LastUsed(parent->checkpoint),
                              parent->checkpoint);
        for (const auto& [used, id] : others) {
          if (kept <= cap)
            break;
          (void)used;
          if (kept_by_slot(id))
            continue;
          victims.emplace_back(id, "prompt_end_cap");
          --kept;
        }
      }
      for (const auto& [id, reason] : victims) {
        cache::DiskRetirement retirement;
        {
          const std::lock_guard lock(mutex);
          std::shared_ptr<const cache::DiskDescription> retired;
          const auto result = catalog->Retire(id, &retired, &retirement);
          if (result == cache::DiskRetireResult::kBusy ||
              result == cache::DiskRetireResult::kPinned)
            continue;
          std::erase(prompt_ends, id);
          if (retired)
            Logger::Info(
                "cache",
                std::string("schema=component-cache-v1 event=disk_evicted "
                            "reason=") +
                    reason + " checkpoint_id=" + std::to_string(id.value) +
                    " tokens=" +
                    std::to_string(retired->Manifest().tokens.size()) +
                    " payload_bytes=" +
                    std::to_string(PayloadBytes(retired->Manifest())) +
                    (capture
                         ? " for_tokens=" +
                               std::to_string(capture->manifest.tokens.size())
                         : std::string()));
        }
        retirement.Finish();
      }
    } catch (...) {
      // Retirement is advisory; a failed one leaves the checkpoint.
    }
  }
  // Under the mutex; true when the publication succeeded (tracked or not).
  // `completed` receives the finished capture, when it was pending.
  bool CompletedLocked(cache::CheckpointId id, bool success,
                       const cache::TransferTiming& timing,
                       std::shared_ptr<DurableCapture>& completed) {
    const std::lock_guard lock(mutex);
    std::shared_ptr<const ExecutionBranch> branch;
    for (auto& capture : pending_durable)
      if (capture && capture->manifest.checkpoint == id) {
        completed = capture;
        branch = capture->branch;
        // Published or failed: restored from disk, or not at all.
        capture->ReleaseRestorePieces();
        capture.reset();
      }
    if (!success) {
      // A failed write-back no longer covers its frontier.
      if (completed && completed->write_back)
        for (auto& entry : entries)
          if (entry->branch == completed->branch &&
              entry->written_back == completed->manifest.tokens.size())
            entry->written_back = 0;
      Logger::Info("cache",
                   "schema=component-cache-v1 event=persistence_incomplete "
                   "checkpoint_id=" +
                       std::to_string(id.value) + " reason=\"" +
                       timing.failure + "\"");
      return false;
    }
    // The published manifest references the inherited chunks itself: the
    // ancestor need not stay pinned (a superseded prompt end it continues
    // could not retire otherwise).
    if (completed)
      completed->ancestor_pin = {};
    // Indexing the publication is optional: on failure (metadata room) the
    // file stays on disk, unused until a restart finds it, and requests run
    // as without it.
    try {
      Track(id, branch, timing);
    } catch (const std::exception& error) {
      Logger::Info("cache",
                   "schema=component-cache-v1 event=publication_untracked "
                   "checkpoint_id=" +
                       std::to_string(id.value) + " reason=\"" + error.what() +
                       "\"");
    }
    return true;
  }
  // Under the mutex: adopts the published checkpoint `id` in the catalog,
  // the index and the lineage of the execution it came from.
  void Track(cache::CheckpointId id,
             const std::shared_ptr<const ExecutionBranch>& branch,
             const cache::TransferTiming& timing) {
    // Retirement for the metadata allowance follows, outside the mutex
    // (FitDiskMetadata).
    catalog->Track(id);
    if (const auto description = catalog->Find(id)) {
      // A published checkpoint is the durable ancestor of the execution it
      // came from, so a later write-back of that slot reuses its chunk
      // files instead of writing them again.
      // Only that execution: conversations forked from one shared
      // checkpoint share its lineage and may share its tokens, but
      // computed their own rows. A busy entry's frontier is not known
      // yet (see Covered); an idle one must still extend it.
      const auto& tokens = description->Manifest().tokens;
      for (auto& entry : entries)
        if (branch && entry->branch == branch &&
            (entry->busy || Prefixes(tokens, entry->live_tokens)) &&
            (!entry->durable ||
             entry->durable->Manifest().tokens.size() < tokens.size()))
          entry->durable = description;
      (void)index.Insert(identity, description);
      if (description->Manifest().purpose ==
              cache::CheckpointPurpose::kPromptEnd &&
          std::ranges::find(prompt_ends, id) == prompt_ends.end())
        prompt_ends.push_back(id);
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=published tokens=" +
              std::to_string(description->Manifest().tokens.size()) +
              " checkpoint_id=" + std::to_string(id.value) + " payload_bytes=" +
              std::to_string(PayloadBytes(description->Manifest())) +
              " purpose=" +
              std::string(PurposeName(description->Manifest().purpose)) +
              " yield_ms=" + std::to_string(timing.yield_ns / 1e6) +
              " stream_wait_ms=" + std::to_string(timing.stream_wait_ns / 1e6) +
              " filesystem_ms=" + std::to_string(timing.filesystem_ns / 1e6) +
              " fsync_ms=" + std::to_string(timing.fsync_ns / 1e6) +
              " io_lock_ms=" + std::to_string(timing.io_lock_ns / 1e6) +
              " source_bytes=" + std::to_string(timing.bytes));
    }
  }
  // Frees disk room for `manifest` by evicting the least recently used
  // checkpoint. Only the queue worker writes the store, and it alone calls
  // this, so no other publication holds the store lock meanwhile.
  bool ReclaimDisk(const cache::DiskManifest& manifest) {
    // A checkpoint larger than the entire disk budget cannot be admitted by
    // deleting other conversations.
    const auto bytes = PayloadBytes(manifest);
    if (bytes > disk_capacity)
      return false;
    // Startup orphan reclamation holds the store lock asynchronously and
    // eviction only tries that lock, so a write racing it would be dropped.
    try {
      disk->WaitForReclamation();
    } catch (const std::exception& error) {
      Logger::Warn("cache", std::string("schema=component-cache-v1 "
                                        "event=disk_reclamation_failed "
                                        "reason=") +
                                error.what());
    }
    std::shared_ptr<const cache::DiskDescription> evicted;
    cache::DiskRetirement retirement;
    {
      const std::lock_guard lock(mutex);
      if (!catalog->EvictOne(&evicted, &retirement))
        return false;
    }
    // The victim left lookup under the mutex; its unlinks and syncs, which
    // credit the room this publication waits for, run outside it.
    retirement.Finish();
    if (evicted) {
      const auto& victim = evicted->Manifest();
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=disk_evicted reason=lru "
          "checkpoint_id=" +
              std::to_string(victim.checkpoint.value) +
              " tokens=" + std::to_string(victim.tokens.size()) +
              " payload_bytes=" + std::to_string(PayloadBytes(victim)) +
              " managed_bytes=" + std::to_string(disk->Stats().managed_bytes) +
              " capacity_bytes=" + std::to_string(disk_capacity) +
              " for_tokens=" + std::to_string(manifest.tokens.size()));
    }
    return true;
  }
  // Under the mutex: the idle slot a cold acquisition takes, or null.
  Entry* SelectCold() {
    Entry* entry = nullptr;
    // A frontier far beyond every checkpoint of its prompt is the only
    // copy of that work, as for a conversation whose captures are refused:
    // take it last. Then completed
    // preservation first: it needs no foreground copy. Among those, a live
    // frontier holds generated tokens no checkpoint covers, such as the
    // tool call the next turn replays. Take a slot without one, then a
    // shallow frontier before a deep one, then the least recently used.
    // Faster idle preservation must not make short side requests evict a
    // deep conversation merely because its backing copy finished earlier.
    constexpr std::size_t kUncoveredTokens = 4096;
    const auto uncovered = [&](const Entry& e) {
      if (!e.live || e.live_tokens.size() <= kUncoveredTokens)
        return false;
      return !index.HasCheckpoint({identity, e.live_tokens, e.live_input},
                                  e.live_tokens.size() - kUncoveredTokens);
    };
    using Rank = std::tuple<bool, bool, bool, bool, std::uint64_t>;
    const auto rank = [&](const Entry& e) {
      return Rank{uncovered(e), !e.slot->PreservationComplete(), bool(e.live),
                  e.live_tokens.size() >= kUncoveredTokens, e.used};
    };
    std::optional<Rank> selected_rank;
    for (auto& candidate : entries) {
      if (candidate->busy)
        continue;
      if (!entry) {
        entry = candidate.get();
        continue;
      }
      if (!selected_rank)
        selected_rank = rank(*entry);
      const auto candidate_rank = rank(*candidate);
      if (candidate_rank < *selected_rank) {
        entry = candidate.get();
        selected_rank = candidate_rank;
      }
    }
    // Keep ordinary cold selection unchanged. Only a cancelled executor
    // with outstanding work needs an alternative; do not query every
    // stream or look up exact checkpoint coverage on normal admissions.
    if (entry && !entry->slot->ExecutionComplete()) {
      if (!selected_rank)
        selected_rank = rank(*entry);
      Entry* ready = nullptr;
      std::optional<Rank> ready_rank;
      for (auto& candidate : entries) {
        if (candidate.get() == entry || candidate->busy ||
            !candidate->slot->ExecutionComplete())
          continue;
        const auto candidate_rank = rank(*candidate);
        // A ready slot must not sacrifice uncovered work or introduce
        // foreground preservation. Keep a deep generated tail unless an
        // exact checkpoint or another idle live copy still covers it.
        const auto live_copy = [&] {
          return candidate->history &&
                 std::ranges::any_of(entries, [&](const auto& other) {
                   return other != candidate && !other->busy && other->live &&
                          other->history &&
                          other->history->Lineage() ==
                              candidate->history->Lineage() &&
                          other->live_tokens == candidate->live_tokens &&
                          other->live_input.Matches(
                              candidate->live_input,
                              candidate->live_tokens.size());
                 });
        };
        if (std::tie(std::get<0>(candidate_rank), std::get<1>(candidate_rank)) >
                std::tie(std::get<0>(*selected_rank),
                         std::get<1>(*selected_rank)) ||
            (candidate->live &&
             candidate->live_tokens.size() >= kUncoveredTokens &&
             !index.HasCheckpoint(
                 {identity, candidate->live_tokens, candidate->live_input},
                 candidate->live_tokens.size()) &&
             !live_copy()))
          continue;
        if (!ready || candidate_rank < *ready_rank) {
          ready = candidate.get();
          ready_rank = candidate_rank;
        }
      }
      if (ready)
        entry = ready;
    }
    return entry;
  }
  std::unique_ptr<cache::Stream> Stream() {
    auto stream = resources->stream();
    if (!stream)
      throw std::runtime_error("component cache transfer pool exhausted");
    return stream;
  }
  // Inherit published files under a read pin. For a queued prefix or the
  // checkpoint restored from memory, share only the IDs of complete chunks.
  // Supply all their bytes too, even if the original write has finished:
  // it can fail or be evicted, and a pending retry needs its own sources.
  struct ChunkFiles {
    std::shared_ptr<const cache::DiskDescription> published;
    std::shared_ptr<const cache::DiskManifest> shared;

    std::span<const cache::DiskPayload> Inherit(cache::DiskComponent& component,
                                                cache::Rows completed) const {
      if (!completed)
        return {};
      const auto chunks = [&](const cache::DiskManifest& m)
          -> std::span<const cache::DiskPayload> {
        const auto previous =
            std::ranges::find_if(m.components, [&](const auto& c) {
              return c.descriptor.id == component.descriptor.id;
            });
        if (previous == m.components.end())
          return {};
        return std::span(previous->chunks)
            .first(std::min<std::size_t>(
                previous->chunks.size(),
                completed / component.descriptor.rows_per_chunk));
      };
      if (published) {
        const auto prior = chunks(published->Manifest());
        component.chunks.assign(prior.begin(), prior.end());
      }
      return shared ? chunks(*shared) : std::span<const cache::DiskPayload>{};
    }
  };
  ChunkFiles SelectChunkFiles(const Entry& entry, DurableCapture& capture,
                              const cache::InputIdentity& inputs,
                              const RewindPoint* point = nullptr) {
    auto& target = capture.manifest;
    const auto matches = [&](const cache::DiskManifest& m) {
      return Prefixes(m.tokens, target.tokens) &&
             std::ranges::equal(m.input, inputs.At(m.tokens.size()));
    };
    ChunkFiles files;
    {
      const std::lock_guard lock(mutex);
      capture.branch = point ? point->branch : entry.branch;
      if (!capture.branch)
        return files;
      if (entry.branch == capture.branch)
        files.published = entry.durable;
      // A checkpoint can finish publishing while the restore is in flight.
      const auto id = capture.branch->restored_from;
      if (id.value)
        if (auto restored = catalog->Find(id);
            restored && matches(restored->Manifest()))
          files.shared = {restored, &restored->Manifest()};
      for (const auto& prior : pending_durable)
        if (prior &&
            (prior->branch == capture.branch ||
             prior->manifest.checkpoint == id) &&
            (!files.shared ||
             prior->manifest.tokens.size() > files.shared->tokens.size()) &&
            matches(prior->manifest))
          files.shared = {prior, &prior->manifest};
    }
    if (files.published) {
      if (matches(files.published->Manifest()))
        capture.ancestor_pin = files.published->Pin();
      if (capture.ancestor_pin)
        target.lineage = files.published->Manifest().lineage;
      else
        files.published.reset();
    }
    if (files.shared) {
      if (!files.published)
        target.lineage = files.shared->lineage;
      else if (files.shared->lineage != target.lineage)
        files.shared.reset();
    }
    return files;
  }
  cache::DiskFileId PayloadFile(std::span<const cache::DiskPayload> queued,
                                std::size_t chunk, bool private_file) const {
    if (!private_file && chunk < queued.size())
      return queued[chunk].file;
    return File(0, cache::ExecutionHistory::AllocateCheckpointId().value);
  }
  cache::DiskFileId File(std::uint64_t kind, std::uint64_t id) const {
    crypto::Sha256Hasher hash;
    hash.Update(nonce);
    std::array<std::uint8_t, 16> suffix{};
    for (std::size_t i = 0; i < 8; ++i) {
      suffix[i] = static_cast<std::uint8_t>(kind >> (8 * i));
      suffix[8 + i] = static_cast<std::uint8_t>(id >> (8 * i));
    }
    hash.Update(suffix);
    const auto bytes = hash.Finish();
    cache::DiskFileId file;
    std::copy_n(bytes.begin(), file.size(), file.begin());
    return file;
  }
  // Apply the same spacing rule before copying a snapshot and again
  // at submission, since another job can publish between the two.
  bool ViolatesDiskSpacing(const DurableCapture& capture) {
    const auto& m = capture.manifest;
    return !capture.write_back && !capture.step_exempt &&
           m.purpose != cache::CheckpointPurpose::kLearned &&
           WithinDiskStep(m.tokens, m.input);
  }
  // Whether Persist would queue `capture` now: a snapshot is not copied for
  // a job it would refuse.
  bool CanQueue(const DurableCapture& capture, bool keep) {
    if (ViolatesDiskSpacing(capture))
      return false;
    {
      const std::lock_guard lock(mutex);
      if (std::ranges::find(pending_durable, nullptr) == pending_durable.end())
        return false;
    }
    return queue->CanAccept(capture.manifest, keep);
  }
  // Under the mutex: whether a deeper queued write of the same
  // conversation (branch, inputs) holds `capture`'s tokens: displacing
  // `capture` then leaves that conversation a fallback at least as deep (a
  // cancelled request's retry, a restart), so a conversation's deepest
  // queued write is never displaced. As for the queue's own redundancy, a
  // generated reply (a write-back) covers no prompt end: a client that drops
  // the reply diverges at the prompt end. Keep a regular prompt boundary
  // on the branch as well. An off-step end or reply alone cannot attest
  // the stable fallback a restart needs to use the deeper record.
  [[nodiscard]] bool CoveredWrite(const DurableCapture& capture) const {
    using enum cache::CheckpointPurpose;
    const auto& m = capture.manifest;
    bool deeper = false;
    bool fallback = m.purpose != kPrompt;
    for (const auto& other : pending_durable) {
      if (!other || other.get() == &capture || !other->branch ||
          other->branch != capture.branch || other->manifest.input != m.input)
        continue;
      const auto& next = other->manifest;
      if (next.tokens.size() <= m.tokens.size()) {
        if (next.purpose == kPrompt && Prefixes(next.tokens, m.tokens))
          fallback = true;
      } else if (Prefixes(m.tokens, next.tokens) &&
                 !(m.purpose == kPromptEnd && next.purpose == kGenerated)) {
        deeper = true;
        if (next.purpose == kPrompt)
          fallback = true;
      }
      if (deeper && fallback)
        return true;
    }
    return false;
  }
  // Supersedes one queued write among `candidates` (the arena bytes each
  // returns) for `bytes` of room a capture of `incoming` lacks
  // (PersistenceQueue::Supersede: one for one, the oldest that covers them
  // alone and that queue pressure may replace), and logs it. `tokens` are
  // the candidates' token counts, for the log.
  bool Displace(const cache::DiskManifest& incoming, bool keep,
                std::span<const cache::PersistenceQueue::Candidate> candidates,
                std::span<const std::size_t> tokens, std::size_t bytes,
                const char* room) {
    const auto victim = queue->Supersede(incoming, keep, candidates, bytes);
    if (!victim)
      return false;
    try {
      const auto at = std::ranges::find(
          candidates, *victim, &cache::PersistenceQueue::Candidate::checkpoint);
      Logger::Info(
          "cache",
          std::string("schema=component-cache-v1 event=disk_displaced room=") +
              room + " checkpoint_id=" + std::to_string(victim->value) +
              " tokens=" + std::to_string(tokens[at - candidates.begin()]) +
              " arena_bytes=" + std::to_string(at->bytes) +
              " lacking_bytes=" + std::to_string(bytes) +
              " for_tokens=" + std::to_string(incoming.tokens.size()));
    } catch (...) {
    }
    return true;
  }
  // A capture whose host copy the snapshot pool refused for room ("cap")
  // supersedes one queued write holding arenas taken for it alone
  // (staged_arena_bytes) that covers the room it lacks (Displace), as a
  // full queue admits a new job one for one: the queue's depth counts
  // writes, not the arenas they hold, and a fresh capture is worth more
  // than an older replaceable one. Only a write a deeper queued one of its
  // conversation covers (CoveredWrite), not one a request waits for
  // (PersistenceQueue::Replaceable), and only for a
  // capture the queue would take (CanQueue).
  // Whether one went. Its arenas may still not return in time (a restore
  // reading them, another capture taking the room first): the capture is
  // then refused as before. A failed allocation displaces nothing.
  bool DisplaceStagedCapture(const DurableCapture& incoming, bool keep,
                             std::size_t bytes) noexcept try {
    const std::unique_lock displacement(displacement_mutex, std::try_to_lock);
    if (!displacement || !queue || !CanQueue(incoming, keep))
      return false;
    std::vector<cache::PersistenceQueue::Candidate> staged;
    std::vector<std::size_t> tokens;
    {
      const std::lock_guard lock(mutex);
      for (const auto& capture : pending_durable)
        if (capture && capture->staged_arena_bytes && CoveredWrite(*capture)) {
          staged.push_back(
              {capture->manifest.checkpoint, capture->staged_arena_bytes});
          tokens.push_back(capture->manifest.tokens.size());
        }
    }
    return !staged.empty() &&
           Displace(incoming.manifest, keep, staged, tokens, bytes, "arenas");
  } catch (const std::exception&) {
    return false;
  }
  bool WithinDiskStep(std::span<const cache::Token> tokens,
                      const cache::Identity& input) {
    const std::lock_guard lock(mutex);
    auto found =
        Lookup({identity, tokens, cache::InputIdentity(tokens.size(), input)});
    std::size_t prior = 0;
    for (const auto& candidate : found.candidates)
      if (Published(candidate) && SpacingAnchor(candidate))
        prior = std::max(prior, static_cast<std::size_t>(candidate.boundary));
    const auto compatible = [&](auto prefix, const auto& prefix_input) {
      return prefix_input == input && prefix.size() <= tokens.size() &&
             std::equal(prefix.begin(), prefix.end(), tokens.begin());
    };
    for (const auto& capture : pending_durable)
      if (capture && SpacingAnchor(capture->manifest.purpose) &&
          compatible(capture->manifest.tokens, capture->manifest.input))
        prior = std::max(prior, capture->manifest.tokens.size());
    return prior && tokens.size() - prior < disk_step;
  }
  // Off-step prompt ends and shared boundaries need only one write. For
  // a shared boundary, a pending copy must itself be a learned point that
  // can serve peers now and outlive the source slot.
  bool HoldsExactly(std::span<const cache::Token> tokens,
                    const cache::InputIdentity& inputs,
                    std::optional<cache::CheckpointPurpose> purpose = {}) {
    const std::lock_guard lock(mutex);
    return HoldsExactlyLocked(tokens, inputs, purpose);
  }
  bool HoldsExactlyLocked(
      std::span<const cache::Token> tokens, const cache::InputIdentity& inputs,
      std::optional<cache::CheckpointPurpose> purpose = {}) const {
    const auto input = inputs.At(tokens.size());
    if (index.HasCheckpoint({identity, tokens, inputs}, tokens.size(), purpose))
      return true;
    return std::ranges::any_of(pending_durable, [&](const auto& capture) {
      return capture && std::ranges::equal(capture->manifest.input, input) &&
             std::ranges::equal(capture->manifest.tokens, tokens) &&
             (!purpose ||
              (capture->manifest.purpose == *purpose &&
               capture->OwnsItsPieces() && capture->RestorableNow()));
    });
  }
  std::size_t Persist(std::shared_ptr<DurableCapture> capture) {
    if (capture->sources.empty())
      return 0;
    // A capture that is not queued says why (upstream #1478): an off-step
    // prompt end missing from disk is otherwise silent.
    const auto skipped = [&](const char* reason) {
      try {
        Logger::Info(
            "cache",
            std::string("schema=component-cache-v1 event=persistence_skipped "
                        "reason=") +
                reason + " tokens=" +
                std::to_string(capture->manifest.tokens.size()) + " purpose=" +
                std::string(PurposeName(capture->manifest.purpose)));
      } catch (...) {
      }
      return std::size_t{0};
    };
    if (ViolatesDiskSpacing(*capture))
      return skipped("disk_step");
    auto job = cache::PersistenceJob(
        ledger, File(1, capture->manifest.checkpoint.value), capture->manifest,
        std::move(capture->sources));
    if (capture->keeps_frontier || capture->rewind)
      job.KeepUnderPressure(capture->jump);
    std::size_t pending_slot;
    bool duplicate;
    // A write-back covers its frontier from before submission: the job may
    // fail, and its callback clear the mark, before TrySubmit returns.
    Entry* covered = nullptr;
    std::size_t uncovered = 0;
    {
      const std::lock_guard lock(mutex);
      // Concurrent requests can capture the same boundary before
      // either submits it. Recheck while registering the pending write.
      const auto& m = capture->manifest;
      duplicate = (m.purpose == cache::CheckpointPurpose::kPromptEnd &&
                   HoldsExactlyLocked(m.tokens, capture->prompt_inputs)) ||
                  (m.purpose == cache::CheckpointPurpose::kLearned &&
                   HoldsExactlyLocked(
                       m.tokens, cache::InputIdentity(m.tokens.size(), m.input),
                       m.purpose));
      const auto position = duplicate
                                ? pending_durable.end()
                                : std::ranges::find(pending_durable, nullptr);
      pending_slot = position - pending_durable.begin();
      if (position != pending_durable.end()) {
        // Reserve the owners first. A failed allocation must leave the
        // position free, since no writer will complete this capture.
        capture->HoldRestorePieces();
        // A retry may start waiting as soon as this becomes visible, even
        // before TrySubmit takes the job.
        capture->publication = job.Publication();
        *position = capture;
      }
      if (position != pending_durable.end() && capture->write_back)
        for (auto& entry : entries)
          if (capture->branch && entry->branch == capture->branch) {
            covered = entry.get();
            uncovered = std::exchange(covered->written_back,
                                      capture->manifest.tokens.size());
          }
    }
    // Logged outside the cache mutex.
    if (pending_slot == pending_durable.size())
      return skipped(duplicate ? "covered" : "pending_full");
    if (!queue->TrySubmit(std::move(job))) {
      {
        const std::lock_guard lock(mutex);
        if (pending_durable[pending_slot] == capture)
          pending_durable[pending_slot].reset();
        capture->ReleaseRestorePieces();
        if (covered && covered->branch == capture->branch &&
            covered->written_back == capture->manifest.tokens.size())
          covered->written_back = uncovered;
      }
      return skipped("queue_refused");
    }
    return PayloadBytes(capture->manifest);
  }
  // Preserve the point independently of the slot. A retry still has
  // its in-memory copy, so its job can yield to queue pressure.
  std::size_t PersistRewind(Entry& entry,
                            const std::shared_ptr<RewindPoint>& point,
                            RewindWrite write,
                            std::string_view reason = {}) noexcept {
    if (!point || !point->persist || !queue || !resources->copy_observed_rows)
      return 0;
    const bool keep = !HoldsRetryPoint(write);
    const bool idle =
        write == RewindWrite::kIdle || write == RewindWrite::kReleaseIdle;
    const bool exact_boundary = !keep || write == RewindWrite::kReleaseIdle;
    const bool off_step = write == RewindWrite::kOffStepRetry;
    const bool step_exempt =
        off_step || idle || write == RewindWrite::kPreserve;
    if (idle)
      reason = "idle";
    else if (reason.empty())
      reason = point->decodes ? "prompt_end" : "prompt";
    const auto n = point->tokens.size();
    try {
      {
        const std::lock_guard lock(mutex);
        if ((point->pending_checkpoint &&
             std::ranges::any_of(pending_durable,
                                 [&](const auto& capture) {
                                   return capture &&
                                          capture->manifest.checkpoint.value ==
                                              point->pending_checkpoint;
                                 })) ||
            index.HasCheckpoint(
                {identity, point->tokens, point->inputs},
                exact_boundary
                    ? n
                    : (n > kUncoveredCaptureTokens ? n - kUncoveredCaptureTokens
                                                   : 0)))
          return 0;
        if (idle &&
            (point->idle_attempt == entry.idle_since ||
             (point->idle_retry_at && Clock::now() < *point->idle_retry_at)))
          return 0;
      }
      if (!step_exempt && WithinDiskStep(point->tokens, point->input))
        return 0;
      const auto descriptors = resources->adapter->Components();
      auto durable = std::make_shared<DurableCapture>();
      durable->metadata =
          ledger
              .Reserve(cache::ResourceCategory::kMetadata,
                       sizeof(DurableCapture) + n * sizeof(cache::Token) +
                           point->input.size() +
                           descriptors.size() * sizeof(cache::DiskComponent) +
                           point->pieces.size() *
                               (sizeof(cache::DiskPayload) +
                                sizeof(cache::PersistenceSource) + 256))
              .Convert();
      durable->step_exempt = step_exempt;
      durable->rewind = keep;
      auto& manifest = durable->manifest;
      manifest.checkpoint = cache::ExecutionHistory::AllocateCheckpointId();
      manifest.lineage = point->lineage;
      manifest.compatibility = digest;
      manifest.input = point->input;
      manifest.tokens = point->tokens;
      manifest.purpose = off_step ? cache::CheckpointPurpose::kPromptEnd
                                  : cache::CheckpointPurpose::kPrompt;
      const auto files =
          SelectChunkFiles(entry, *durable, point->inputs, point.get());
      if (off_step)
        durable->prompt_inputs = point->inputs;
      durable->sources.reserve(point->pieces.size());
      durable->restore_pieces.reserve(point->pieces.size());
      bool restorable = true;
      auto piece = point->pieces.begin();
      for (const auto& d : descriptors) {
        const auto p = std::ranges::find(point->positions, d.id,
                                         &cache::ComponentPosition::id);
        if (p == point->positions.end())
          throw std::logic_error("incomplete rewind point positions");
        cache::DiskComponent component{.descriptor = d, .position = *p};
        const auto completed =
            d.kind == cache::ComponentKind::kAppendRows
                ? p->valid_rows / d.rows_per_chunk * d.rows_per_chunk
                : 0;
        const auto pending = files.Inherit(component, completed);
        const cache::Rows inherited =
            component.chunks.size() * d.rows_per_chunk;
        // Rows inherited from the ancestor are only on disk.
        if (inherited)
          restorable = false;
        for (; piece != point->pieces.end() && piece->component == d.id;
             ++piece) {
          if (!piece->private_state && piece->end <= inherited)
            continue;
          durable->restore_pieces.push_back({piece->component,
                                             piece->private_state,
                                             piece->first,
                                             piece->end,
                                             piece->bytes.size(),
                                             piece->bytes.data(),
                                             piece->owner,
                                             {},
                                             0,
                                             piece->device});
          const bool private_file =
              piece->private_state || piece->first >= completed;
          const auto bytes = piece->bytes.size();
          const auto file =
              PayloadFile(pending, component.chunks.size(), private_file);
          const cache::DiskPayload payload{file, bytes, 0};
          if (piece->private_state)
            component.private_state = payload;
          else if (private_file)
            component.tail = payload;
          else
            component.chunks.push_back(payload);
          const auto alignment =
              piece->private_state ? std::size_t{1} : d.row_bytes;
          if (piece->device) {
            durable->device_rows = true;
            durable->sources.emplace_back(file, alignment, piece->owner,
                                          piece->bytes,
                                          resources->copy_observed_rows);
          } else {
            durable->sources.emplace_back(private_file, file, bytes, alignment,
                                          piece->owner, piece->bytes);
          }
        }
        manifest.components.push_back(std::move(component));
      }
      if (piece != point->pieces.end())
        throw std::logic_error("rewind point pieces out of component order");
      durable->restore_positions = point->positions;
      durable->restorable = restorable;
      durable->decodes = point->decodes;
      // A refusal is logged as deferred and, when idle, not retried before
      // kIdleRetryDelay; only a submitted write is logged as persisted.
      const auto checkpoint = manifest.checkpoint.value;
      const auto queued = CanQueue(*durable, keep) ? Persist(durable) : 0;
      if (!queued) {
        if (idle) {
          const std::lock_guard lock(mutex);
          point->idle_retry_at = Clock::now() + kIdleRetryDelay;
        }
        Logger::Info("cache",
                     "schema=component-cache-v1 event=rewind_persist_deferred "
                     "reason=" +
                         std::string(reason) + " tokens=" + std::to_string(n));
        return 0;
      }
      {
        // A job that already completed is no longer pending: the next
        // attempt rechecks the index instead. A completed (even failed) job
        // still consumes the idle allowance.
        const std::lock_guard lock(mutex);
        point->pending_checkpoint = checkpoint;
        if (idle)
          point->idle_attempt = entry.idle_since;
        point->idle_retry_at.reset();
      }
      Logger::Info("cache",
                   "schema=component-cache-v1 event=rewind_persisted "
                   "reason=" +
                       std::string(reason) + " tokens=" + std::to_string(n) +
                       " checkpoint_id=" + std::to_string(checkpoint) +
                       " queued_bytes=" + std::to_string(queued) +
                       " kept=" + (keep ? "true" : "false"));
      return queued;
    } catch (const std::exception& error) {
      try {
        Logger::Info("cache",
                     "schema=component-cache-v1 event=rewind_persist_failed "
                     "tokens=" +
                         std::to_string(n) + " reason=\"" + error.what() +
                         "\"");
      } catch (...) {
      }
      return 0;
    }
  }
  // Without a disk, a rewind point that a later one of its conversation
  // supersedes stays as its slot's previous point (Entry::previous),
  // replacing an older one, when the held room (HeldBudget) takes it: a
  // request that edits the earlier turn's tail (a regenerate of it, or a
  // prompt that diverges from that turn's stable boundary) still restores it
  // in place. The slot so keeps two points, the newest and the one before.
  // Its arenas move from the rewind budget to the held one (it was admitted
  // whole to the former, so no per-point cap applies); a point refused there
  // goes as before. Returns the replaced point, for the caller to release
  // outside the lock, and sets `event` to the line to log there.
  std::shared_ptr<RewindPoint> KeepSuperseded(
      Entry& entry, std::shared_ptr<RewindPoint>& point, std::string& event) {
    const std::lock_guard lock(mutex);
    if (queue || !point || !HeldBudget())
      return {};
    const auto refuse = [&](const char* why) {
      event = std::string(
                  "schema=component-cache-v1 "
                  "event=rewind_keep_refused reason=") +
              why + " tokens=" + std::to_string(point->tokens.size()) +
              " arena_bytes=" + std::to_string(point->arena_bytes);
      return std::shared_ptr<RewindPoint>{};
    };
    const auto bytes = point->arena_bytes;
    // Only arenas the point alone holds (no disk job reads them).
    if (point->ReleasableArenaBytes() != bytes)
      return refuse("shared_arenas");
    // The older point it replaces returns its arenas once released.
    const auto credit =
        entry.previous ? entry.previous->ReleasableArenaBytes() : 0;
    if (bytes) {
      const auto arenas = point->arenas.lock();
      if (!arenas || arenas->charge.charged != &rewind_arena_bytes ||
          arenas->charge.bytes != bytes)
        return refuse("charge");
      if (!ArenaCharge::Reserve(held_arena_bytes, bytes, HeldBudget(), credit))
        return refuse("held_budget");
      rewind_arena_bytes.fetch_sub(bytes);
      arenas->charge.charged = &held_arena_bytes;
    }
    event = "schema=component-cache-v1 event=rewind_kept_held tokens=" +
            std::to_string(point->tokens.size()) +
            " host_bytes=" + std::to_string(point->host_bytes);
    return std::exchange(entry.previous, std::move(point));
  }
  // Takes the rewind point of `entry` before its slot is reset or restored:
  // written to disk first (unless covered), then dropped, so the retained
  // rows return to the backend with the slot's.
  // No new write for a held prompt end. An outstanding disk job owns
  // the pieces it still needs.
  void DropRewind(Entry& entry, std::string_view reason) noexcept {
    std::shared_ptr<RewindPoint> point, held, kept;
    {
      const std::lock_guard lock(mutex);
      point = std::exchange(entry.rewind, {});
      held = std::exchange(entry.prompt_end, {});
      kept = std::exchange(entry.previous, {});
    }
    held.reset();
    kept.reset();
    if (point)
      (void)PersistRewind(entry, point, RewindWrite::kPreserve, reason);
  }
};

struct ComponentTextCache::Lease::Impl {
  ComponentTextCache::Impl* cache;
  ComponentTextCache::Impl::Entry* entry;
  cache::SlotLease slot;
  std::unique_ptr<TextRunnerState> state;
  cache::InputIdentity input;
  std::vector<cache::Token> prompt;
  std::size_t cached{}, stable{};
  double restore_time{};
  bool active{true};
  // A restore is a hit only after its decode check succeeds.
  enum class Source { kCold, kLive, kDisk, kRewind, kInPlaceRewind };
  Source source{Source::kCold};
  [[nodiscard]] bool Rewound() const {
    return source == Source::kRewind || source == Source::kInPlaceRewind;
  }
  // False keeps this lease's prompt off the disk: it captures nothing.
  bool persist{true};
  // False for a request that reads no stored state (cache_prompt=false):
  // its prefill passes must not depend on what the cache holds.
  bool reuse{true};
  // The deepest spacing checkpoint this request queued itself (0 if none).
  std::size_t own_anchor{};
  SnapshotPurpose purpose{SnapshotPurpose::kContinuation};
  // Only prompt captures keep retry points. Prompts and idle writes
  // can lend rows. Reset requires independent copies or a slot hold.
  enum class CaptureMode { kPrompt, kIdle, kReset, kResetOrHold };
  CaptureMode mode{CaptureMode::kPrompt};
  // Idle writes and uncovered frontiers bypass disk spacing.
  bool write_back{};
  // CaptureDurable moved `slot` into a SlotHold: the caller neither commits
  // it nor returns the entry to idle.
  bool held{};
  std::vector<cache::Token> capture_tokens;
  // Reply edges of the live frontier this lease continues.
  std::vector<std::size_t> reply_starts, reply_ends;
  // The conversation rewrites generated replies (RewritesReply, or it was
  // served from a rewind point, or its slot is marked): this request keeps a
  // rewind point at its stable boundary.
  bool rewind_wanted{};
  // A request that must run the final prompt row cannot retry from a
  // complete prompt end. Match admission's decision for this context.
  bool whole_prompt{true};
  // The rewind point this request captured, its slot's at Commit.
  std::shared_ptr<RewindPoint> rewind_point;
  // The reservation and its arenas travel with the rows, including
  // when every piece is deferred and the point has no host owner yet.
  struct DeferredRows {
    RewindCopy copy;
    std::shared_ptr<RewindArenas> arenas;
    std::size_t reserved{};
  } deferred_rows;
  // Copies deferred_rows into the point's arenas before the slot is
  // committed; drops the point when they do not fit or the copy fails.
  void CompleteRewindRows() noexcept;
  // The retry point this request captured, its slot's at Commit.
  std::shared_ptr<RewindPoint> held_point;
  ContinuationLookup lookup_result;
  ComponentCacheMetrics metrics;
  Impl(ComponentTextCache::Impl* cache, ComponentTextCache::Impl::Entry* entry,
       cache::SlotLease slot, std::span<const cache::Token> prompt,
       cache::InputIdentity input, std::size_t stable)
      : cache(cache),
        entry(entry),
        slot(std::move(slot)),
        state(cache->runner->BindComponentState(*cache->resources->adapter,
                                                this->slot.Execution())),
        input(std::move(input)),
        prompt(prompt.begin(), prompt.end()),
        stable(stable) {}
  std::unique_ptr<TextRunnerSnapshot> CaptureDurable();
  // Whether a capture at `boundary` becomes this request's rewind point: a
  // boundary past the reused one and before the prompt end.
  [[nodiscard]] bool RewindEligible(std::size_t boundary) const {
    return (rewind_wanted || (!cache->queue && StableBoundary(boundary))) &&
           cache->snapshot_pool && mode == CaptureMode::kPrompt &&
           boundary > cached && boundary < prompt.size();
  }
  // Without a disk, this request's stable boundary (its last turn's, on the
  // prefill alignment) is its rewind point too: the conversation's next
  // prompt, or one whose assistant framing differs, diverges after it, and
  // nothing else keeps it. It replaces the held prompt end (NearRewind), so
  // the request still captures once; an unchanged retry prefills the few
  // framing tokens after it.
  [[nodiscard]] bool StableBoundary(std::size_t boundary) const {
    // A short prefix costs less to replay than to capture.
    return stable >= ComponentTextCache::Impl::kUncoveredCaptureTokens &&
           boundary <= stable && stable - boundary < cache->prefill_alignment;
  }
  // Whether capture_tokens is this request's whole prompt, captured for the
  // request itself (not a live frontier, write-back or learned boundary):
  // within the disk step it is written as an off-step prompt end.
  [[nodiscard]] bool CompletePrompt() const {
    return PromptCapture(purpose) && std::ranges::equal(capture_tokens, prompt);
  }
  [[nodiscard]] bool PromptCapture(SnapshotPurpose kind) const {
    return mode == CaptureMode::kPrompt &&
           kind != SnapshotPurpose::kBranchPoint &&
           kind != SnapshotPurpose::kHistory;
  }
  // Whether this request's rewind point lies within kUncoveredCaptureTokens
  // before `boundary`: it already serves a retry there in place, and goes to
  // disk before its slot is reset.
  // A held stable prefix also covers a retry on this slot. An in-place
  // restore keeps the point, a restore from another slot does not.
  [[nodiscard]] bool NearRewind(std::size_t boundary) const {
    const auto near = [&](std::size_t tokens) {
      return tokens + ComponentTextCache::Impl::kUncoveredCaptureTokens >=
             boundary;
    };
    return (rewind_point && near(rewind_point->tokens.size())) ||
           (held_point && !held_point->decodes &&
            near(held_point->tokens.size())) ||
           (source == Source::kInPlaceRewind &&
            (!cache->queue || !whole_prompt) && StableBoundary(cached) &&
            near(cached));
  }
  // Hold a retry point past the reused boundary. If the final row must
  // run, take the stable prefix only when already writing it to disk.
  // This never asks the planner for an extra prefill split.
  [[nodiscard]] bool RetryEligible(std::size_t boundary,
                                   SnapshotPurpose capture_purpose) const {
    if (!PromptCapture(capture_purpose) || boundary <= cached)
      return false;
    if (WritesToDisk() && !whole_prompt)
      return boundary < prompt.size() && StableBoundary(boundary) &&
             boundary % cache->prefill_alignment == 0;
    return boundary == prompt.size() && !NearRewind(boundary);
  }
  // Whether this request's captures go to the disk: a cache with one, and a
  // request that does not keep its prompt off it (cache_persist=false).
  [[nodiscard]] bool WritesToDisk() const { return persist && cache->queue; }
  // Where nothing goes to the disk it is kept in memory only: a cache
  // without a disk (HeldBudget), or a request that keeps its prompt off the
  // disk (rewind arenas), so a follow-up that rewrites the reply still
  // restores the prompt end of a recurrent state.
  [[nodiscard]] bool HeldEligible(std::size_t boundary,
                                  SnapshotPurpose capture_purpose) const {
    return cache->HeldBudget() && !WritesToDisk() &&
           RetryEligible(boundary, capture_purpose);
  }
  // A retry shares the disk capture's pieces if the adapter retains
  // rows. Without a disk, only the held budget is available for retries.
  std::unique_ptr<TextRunnerSnapshot> CaptureRewind(RewindWrite write);
  // Drop a held point in this room in LRU order. Staging and the slot
  // itself reclaim only published copies. Skip the slot's own point while
  // its bytes are already credited toward its replacement.
  bool EvictHeld(const std::atomic<std::size_t>& room, bool backed_only,
                 bool replacing = false);
  // Restores `point` into this lease's slot. Throws on failure; the caller
  // resets the slot.
  void Rewind(const RewindPoint& point);
  // Copies every piece from the slot into host arenas and adds them to
  // `durable` as host sources. Returns why it did not (the capture then
  // keeps the slot), or empty.
  struct SnapshotStats {
    double alloc_ms{}, copy_ms{};
    std::size_t reused_bytes{}, allocated_bytes{}, arenas{};
    // Observed rows of queued disk jobs given host copies: shared with the
    // frontier's pieces, or read again (extra).
    std::size_t observed{}, shared_bytes{}, extra_bytes{};
    // The queue check, planning, and attaching host copies to observed rows.
    double queue_ms{}, plan_ms{}, attach_ms{}, sources_ms{};
    std::size_t pieces{};
    // Bytes of the arenas taken, page and arena padding included.
    std::size_t taken_bytes{};
  };
  std::string SnapshotSlot(std::span<const SlotPiece> pieces,
                           DurableCapture& durable, SnapshotStats& stats);
  // Copies `pieces` from the slot to host arenas (as host sources of
  // `durable`, when given). With `observed`, share the copies with disk
  // readers of the same slot rows. A reset also copies any missing rows.
  // A rewind only shares complete ranges. Returns a failure reason or
  // empty on success (including when there is nothing to copy).
  // Append each host copy to `rewind`, when given, in piece order.
  // Readers sharing its rows keep the point's arena charge alive.
  // With `durable`, a pool without room supersedes older queued writes for
  // it (DisplaceStagedCapture); `keep` when its job will be kept under
  // pressure (KeepUnderPressure).
  std::string HostCopy(std::span<const SlotPiece> pieces,
                       DurableCapture* durable, SnapshotStats& stats,
                       bool observed = true,
                       const std::shared_ptr<RewindArenas>& rewind = {},
                       const std::function<bool(std::size_t)>& admit = {},
                       bool keep = false);
};

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_COMPONENT_TEXT_CACHE_IMPL_HPP_
