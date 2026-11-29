// Host arithmetic of Inkling's demand-mapped session state: the row blocks
// the runner reports to row admission, the pages a request reserves, and the
// default context (plan/inkling2/I6A-DESIGN.md §3.3, §5).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace gufo::models::inkling2 {

/// Rows of one stream in a 2 MiB page (2 KiB rows): one row block. KVarN
/// sessions use the positions one record page holds instead
/// (Engine::block_rows()).
inline constexpr std::size_t kBlockRows = 1024;

struct RowBlockCounts {
  std::size_t total_blocks{0};
  std::size_t free_blocks{0};
};
/// Blocks of `pages_per_block` pages (one page of every growing stream):
/// the ledger's capacity, and what is still free of it and of the host
/// (`available_pages`, StatePages::AvailablePages()).
[[nodiscard]] RowBlockCounts RowBlocksOf(std::size_t capacity_pages,
                                         std::size_t available_pages,
                                         std::size_t pages_per_block);

/// Pages a session that maps `mapped_pages` must still reserve to write rows
/// [0, rows) plus `margin_blocks` blocks of `block_rows` rows, never past the
/// context (with its `guard_rows` key-tile margin).
[[nodiscard]] std::size_t PagesToReserve(std::size_t rows, std::size_t context,
                                         std::size_t guard_rows,
                                         std::size_t mapped_pages,
                                         std::size_t pages_per_block,
                                         std::size_t margin_blocks,
                                         std::size_t block_rows = kBlockRows);

/// Ledger capacity for `sessions` sessions at `context` tokens: the server
/// admits a full-context request as MappedBlocks(context) blocks, which
/// counts the key-tile margin past the last row (`guard_rows`).
[[nodiscard]] std::size_t CapacityPages(std::size_t sessions,
                                        std::size_t pages_per_block,
                                        std::size_t context,
                                        std::size_t guard_rows,
                                        std::size_t block_rows = kBlockRows);

/// The ledger capacity under --kv-pool-bytes: `full_pages` (CapacityPages
/// of every session) capped at the whole pages of `pool_bytes` (zero: no
/// cap). The pool must hold `session_pages`, one full-context session (the
/// row-admission guarantor's reservation); else zero, with `error`.
[[nodiscard]] std::size_t PoolCapacityPages(std::size_t full_pages,
                                            std::size_t session_pages,
                                            std::uint64_t pool_bytes,
                                            std::string* error = nullptr);

struct DefaultContextInputs {
  std::uint32_t native_context{1048576};
  /// Whether session state is demand-mapped on this device.
  bool demand{false};
  /// Host memory now (MemAvailable less CmaFree, MemTotal); nullopt where
  /// unknown.
  std::optional<std::uint64_t> host_available, host_total;
  /// What the load still takes: the weights (file bytes) and every
  /// session's fixed state.
  std::uint64_t weight_bytes{0};
  std::size_t sessions{1};
  std::uint64_t fixed_session_bytes{0};
  /// Growing state per token (32 KiB; 36 KiB with DSpark; KVarN: its record
  /// pages plus the prefill workspace).
  std::uint64_t bytes_per_token{0};
  /// Zero: mem::HostFloorBytes of host_total.
  std::uint64_t floor_bytes{0};
};
struct DefaultContext {
  std::uint32_t context{0};
  /// Why: "native", "memory", "no_host_sample", "whole_state".
  std::string reason;
};
/// The context a server without --context serves: native when the host,
/// after the weights and every session's fixed state, holds one session's
/// full context above the host floor (the request row admission guarantees);
/// else the largest of 524,288 .. 32,768 that it holds (32,768 at least).
/// Without demand mapping, 262,144 (the whole-allocation default of I2).
[[nodiscard]] DefaultContext ChooseDefaultContext(
    const DefaultContextInputs& inputs);

}  // namespace gufo::models::inkling2
