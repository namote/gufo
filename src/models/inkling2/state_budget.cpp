#include "src/models/inkling2/state_budget.hpp"

#include <algorithm>
#include <array>

#include "src/core/text/capacities.hpp"
#include "src/ext/session_state.hpp"

namespace gufo::models::inkling2 {

RowBlockCounts RowBlocksOf(std::size_t capacity_pages,
                           std::size_t available_pages,
                           std::size_t pages_per_block) {
  if (pages_per_block == 0)
    return {};
  return {.total_blocks = capacity_pages / pages_per_block,
          .free_blocks = available_pages / pages_per_block};
}

std::size_t PagesToReserve(std::size_t rows, std::size_t context,
                           std::size_t guard_rows, std::size_t mapped_pages,
                           std::size_t pages_per_block,
                           std::size_t margin_blocks, std::size_t block_rows) {
  if (block_rows == 0)
    return 0;
  const std::size_t most = (context + guard_rows + block_rows - 1) / block_rows;
  const std::size_t blocks =
      std::min((rows + block_rows - 1) / block_rows + margin_blocks, most);
  const std::size_t pages = blocks * pages_per_block;
  return pages > mapped_pages ? pages - mapped_pages : 0;
}

std::size_t CapacityPages(std::size_t sessions, std::size_t pages_per_block,
                          std::size_t context, std::size_t guard_rows,
                          std::size_t block_rows) {
  if (block_rows == 0)
    return 0;
  return sessions * pages_per_block *
         ((context + guard_rows + block_rows - 1) / block_rows);
}

std::size_t PoolCapacityPages(std::size_t full_pages, std::size_t session_pages,
                              std::uint64_t pool_bytes, std::string* error) {
  if (pool_bytes == 0)
    return full_pages;
  const std::uint64_t pool_pages = pool_bytes / mem::kPageBytes;
  if (pool_pages < session_pages) {
    if (error)
      *error = "--kv-pool-bytes " + std::to_string(pool_bytes) + " holds " +
               std::to_string(pool_pages) + " state pages of " +
               std::to_string(mem::kPageBytes) + " bytes; one full-context " +
               "session needs " + std::to_string(session_pages) + " (" +
               std::to_string(std::uint64_t{session_pages} * mem::kPageBytes) +
               " bytes)";
    return 0;
  }
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(full_pages, pool_pages));
}

DefaultContext ChooseDefaultContext(const DefaultContextInputs& in) {
  constexpr std::uint32_t kWholeDefault = 262144;
  if (!in.demand)
    return {std::min(kWholeDefault, in.native_context), "whole_state"};
  if (!in.host_available || !in.host_total)
    return {in.native_context, "no_host_sample"};
  const std::uint64_t floor =
      in.floor_bytes ? in.floor_bytes : mem::HostFloorBytes(*in.host_total);
  auto room = core::WeightBudget{in.weight_bytes}.Remaining(*in.host_available);
  room -= std::min(room, floor);
  room = in.sessions && in.fixed_session_bytes > room / in.sessions
             ? 0
             : room - in.sessions * in.fixed_session_bytes;
  const auto fits = [&](std::uint32_t context) {
    return !context || in.bytes_per_token <= room / context;
  };
  if (fits(in.native_context))
    return {in.native_context, "native"};
  constexpr std::array<std::uint32_t, 5> kSteps{524288, 262144, 131072, 65536,
                                                32768};
  for (const auto c : kSteps)
    if (c < in.native_context && fits(c))
      return {c, "memory"};
  return {std::min<std::uint32_t>(32768, in.native_context), "memory"};
}

}  // namespace gufo::models::inkling2
