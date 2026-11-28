// A host-memory Inkling 2 Mini engine for the CPU cache tests.
//
// fake_engine.cpp defines the Engine and Session members the cache adapter
// uses (engine.hpp) and the HIP copies of SessionStateAccess
// (state_access.cpp) on host buffers, so a test links the real
// Inkling2CacheAdapter (cache_adapter.cpp) and the real component layout
// (state_layout.cpp) without a GPU. Session buffers have the real shapes:
// 8 global visits of max_context rows and 40 window rings of 1024 + ubatch
// rows (2 KiB rows), and 48 convolution histories of 6656 x 3 F32.
//
// The global streams live on real demand-mapped regions (src/ext), so the
// cache tests exercise page retention, copy-on-write and restore staging;
// every write goes through Session::BackRows first, as in the engine, and
// MemfdPages counts any write to a remapped address before its barrier.
//
// Forward is a deterministic hash: each token reads, per visit, one
// pseudo-random word of the convolution history, one row of the global
// stream (any earlier row) or of the window ring (one of the last 1,024),
// and writes its own K/V rows and convolution words from the result. A wrong
// restored row, window row or convolution word therefore changes every later
// row and the logits, so "restore + tail" equals "one call over the whole
// prompt" only when the restore is exact.
#pragma once

#include <cstdint>
#include <memory>

#include "src/ext/session_state.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/tests/cache/memfd_pages.hpp"

namespace gufo::models::inkling2::testing {

struct FakeEngineOptions {
  std::uint32_t max_context = 4096;
  /// Engine::ubatch(): the rings hold 1024 + ubatch rows.
  std::uint32_t ubatch = 512;
  /// Inkling2Config::n_vocab_text (logits floats).
  std::uint32_t vocab = 512;
  /// The 16 global K/V streams are mem::Regions on a MemfdPages backend
  /// (the real session_state.cpp and session_rows.cpp): demand-mapped pages
  /// that checkpoints retain, or (false) whole host allocations.
  bool demand = true;
  /// The ledger and host sampler (a test host with plenty of memory when
  /// empty).
  mem::StatePagesOptions state{};
  /// Storage of the global visits. KVarN: each global visit keeps a plane of
  /// kKvarnPlaneRows rows (sink and tail ring, KvarnFp16Row) and records on a
  /// demand-mapped region; a token reads an earlier position from the plane
  /// or, once its group ended at or before the token (KvarnReadGroups), from
  /// the group's record, and a group's record (a hash of its 128 plane rows)
  /// is written when its last row is.
  KvType kv = KvType::kFp16;
};

/// The page backend of a fake engine.
[[nodiscard]] MemfdPages& PagesOf(const Engine& engine);

[[nodiscard]] std::shared_ptr<Engine> CreateFakeEngine(
    const FakeEngineOptions& options = {});

/// Digest of everything a continuation of `s` reads: position, logits, every
/// convolution word, global rows [0, position) (KVarN: the records of every
/// complete group and the plane rows valid at the position) and window rows
/// [WindowFirstRow(position), position).
[[nodiscard]] std::uint64_t ContinuationDigest(const Session& s);

/// The next RowsIn or ConvVisitIn throws, as a failed device load.
void FailNextLoad();

}  // namespace gufo::models::inkling2::testing
