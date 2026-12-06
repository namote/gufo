#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"
namespace gufo::hip::kv {
/// Entry `index` of a block table. kUniform: `index` is the same in every
/// lane of the wave, so the read is one scalar load (constant address space).
/// It then waits on its own counter instead of behind the wave's outstanding
/// K/V prefetches, which a vector load of the table would have to do.
template<bool kUniform>
__device__ __forceinline__ std::uint32_t BlockTableEntry(
    const std::uint32_t* table, std::uint32_t index) {
  if constexpr (kUniform) {
    // Only a C-style cast converts between address spaces.
    using ConstantU32 = const __attribute__((address_space(4))) std::uint32_t;
    const auto* constant = (ConstantU32*)table;  // NOLINT
    return constant[__builtin_amdgcn_readfirstlane(index)];
  } else {
    return table[index];
  }
}

template<bool Uniform = false>
__device__ __forceinline__ std::size_t RecordRow(const unsigned* pages,
                                                 unsigned group) {
  if (!pages)
    return group;
  return std::size_t{
             BlockTableEntry<Uniform>(pages, group / kKvarnGroupsPerBlock)} *
             kKvarnGroupsPerBlock +
         group % kKvarnGroupsPerBlock;
}
}  // namespace gufo::hip::kv
