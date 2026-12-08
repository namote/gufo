#pragma once

#include <algorithm>
#include <limits>
#include <string>
#include <type_traits>

#include "src/core/quant/exl3/experts.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"

namespace gufo::quant::exl3 {

inline constexpr unsigned kPrefillTileRows = 64;
constexpr bool OverlapSharedPrefill(std::size_t rows) {
  return rows >= 512;
}

struct WorkspaceShape {
  unsigned hidden, experts, used, ff, shared_ff, widest, query;
  std::size_t slice_width;
};

struct DenseWorkspace {
  std::uint16_t* input{};
  std::size_t elements{};
  hip::Exl3RotateProblem* rotations{};
  hip::Exl3GemmProblem* gemms{};
  std::span<std::uint16_t> weights;
};

struct RowWorkspace {
  float* rotated{};
  std::size_t rotated_elements{};
  float* slice{};
  std::size_t slice_elements{};
  DenseWorkspace dense, shared;
  Exl3PrefillScratch prefill{};
  std::size_t bucket_bytes{};
};

// The same field traversal sizes the arena and binds the device buffers.
struct BucketLayout {
  unsigned assignments{}, buckets{};
  std::size_t bytes{};

  void Visit(const WorkspaceShape& s, Exl3PrefillScratch& p, auto field) const {
    const std::size_t n = assignments;
    field(p.offsets, std::size_t{s.experts} + 1);
    field(p.slots, n);
    field(p.buckets, buckets);
    field(p.bucket_count, 1);
    field(p.input, n * std::max(s.hidden, s.ff));
    field(p.out, n * s.hidden);
    field(p.down_exponents, n);
    field(p.inverse, n);
  }
};

inline BucketLayout PlanBuckets(const WorkspaceShape& s, unsigned rows,
                                std::string* error) {
  const auto fail = [error](const char* message) {
    if (error)
      *error = message;
    return BucketLayout{};
  };
  if (!rows || !s.used || s.used > s.experts || !s.hidden || !s.ff)
    return fail("invalid EXL3 prefill scratch geometry");
  const std::uint64_t pairs = std::uint64_t{rows} * s.used;
  const auto buckets =
      hip::moe::BucketCapacity(pairs, s.experts, kPrefillTileRows);
  // The bucket descriptor is the z coordinate of a HIP launch.
  if (pairs > std::numeric_limits<unsigned>::max() || buckets > 65535)
    return fail("EXL3 prefill scratch exceeds device descriptor limits");
  BucketLayout layout{unsigned(pairs), unsigned(buckets)};
  Exl3PrefillScratch shape{};
  bool fits = true;
  layout.Visit(s, shape, [&](auto* p, std::size_t count) {
    if (count >
        (std::numeric_limits<std::size_t>::max() - layout.bytes) / sizeof(*p))
      fits = false;
    else
      layout.bytes += count * sizeof(*p);
  });
  return fits ? layout
              : fail("EXL3 prefill scratch byte size overflows size_t");
}

inline void BindRows(RowWorkspace& w, const WorkspaceShape& s, unsigned rows,
                     const BucketLayout& plan, const Exl3Scratch& decode,
                     DenseWorkspace dense, DenseWorkspace shared,
                     auto allocate) {
  auto bind = [&](auto*& ptr, std::size_t n) {
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(
        allocate(n * sizeof(*ptr)));
  };
  const auto count = std::max<std::size_t>(rows, hip::kExl3FastMaxRows);
  w.rotated_elements = count * s.widest;
  w.slice_elements = count * s.slice_width;
  bind(w.rotated, w.rotated_elements);
  bind(w.slice, w.slice_elements);
  shared.input = nullptr;
  shared.elements = 0;
  if (OverlapSharedPrefill(rows) && shared.rotations) {
    shared.elements =
        rows * std::max(2 * std::size_t{s.hidden}, std::size_t{s.shared_ff});
    bind(shared.input, shared.elements);
  }
  w.shared = shared;
  w.prefill.max_assignments = plan.assignments;
  w.prefill.max_buckets = plan.buckets;
  w.bucket_bytes = plan.bytes;
  plan.Visit(s, w.prefill, bind);
  dense.elements = std::size_t{plan.assignments} * std::max(s.hidden, s.ff);
  dense.input = w.prefill.input;
  if (decode.projection.fast_input_elements > dense.elements) {
    dense.input = decode.projection.fast_input;
    dense.elements = decode.projection.fast_input_elements;
  }
  w.dense = dense;
}

// Per-stream state survives row-arena changes. Allocate both descriptor tables
// at load so concurrent shared and routed expert work use distinct arguments.
inline void BindDecode(const WorkspaceShape& s, unsigned vocab,
                       unsigned draft_extras, unsigned max_rows,
                       std::size_t dense_elements, Exl3Scratch& main,
                       Exl3Scratch& side, DenseWorkspace& dense,
                       DenseWorkspace& shared, auto allocate) {
  auto bind = [&](auto*& ptr, std::size_t n) {
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(
        allocate(n * sizeof(*ptr)));
  };
  auto& p = main.projection;
  constexpr auto rows = hip::kExl3FastRotatedRows,
                 group = hip::kExl3FastMaxGroup;
  p.weight_elements =
      std::max(std::size_t{kHadamardSize} * s.widest, dense_elements / 2);
  p.fast_input_elements = group * rows * s.widest;
  p.fast_counter_count =
      std::max<std::size_t>(vocab, group * s.query) / kHadamardSize;
  p.fast_down_input_elements = rows * std::max(s.ff, s.shared_ff);
  bind(p.weight, p.weight_elements);
  bind(p.fast_input, p.fast_input_elements);
  bind(p.fast_counters, p.fast_counter_count);
  bind(p.fast_down_input, p.fast_down_input_elements);
  main.rotated_input_elements = p.fast_input_elements;
  bind(main.rotated_input, main.rotated_input_elements);
  auto& sp = side.projection;
  sp.fast_input_elements = rows * s.hidden;
  sp.fast_counter_count =
      std::max(group * s.query, s.slice_width) / kHadamardSize;
  side.slice_elements = rows * s.slice_width;
  bind(sp.fast_input, sp.fast_input_elements);
  bind(sp.fast_counters, sp.fast_counter_count);
  bind(side.slice, side.slice_elements);
  const auto assignments = hip::kExl3FastMaxRows * s.used;
  bind(main.routed_input,
       assignments * std::max(2 * std::size_t{s.hidden}, std::size_t{s.ff}));
  bind(main.tiles, assignments);
  bind(main.tile_count, 1);
  bind(main.route_arrivals, 1);
  bind(main.down_exponents, assignments);
  bind(main.head_segments, std::size_t{draft_extras} + 1);
  bind(main.head_values, vocab + std::size_t{draft_extras} * kHadamardSize);
  bind(dense.rotations, group);
  bind(dense.gemms, group);
  dense.weights = p.HalfWeights();
  if (OverlapSharedPrefill(max_rows)) {
    bind(shared.rotations, group);
    bind(shared.gemms, group);
    std::uint16_t* weights{};
    const auto shared_elements = std::size_t{s.hidden} * s.shared_ff;
    if (shared_elements)
      bind(weights, shared_elements);
    shared.weights = {weights, weights ? shared_elements : 0};
  }
}
}  // namespace gufo::quant::exl3
