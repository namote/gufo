#pragma once

#include <array>
#include <optional>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/residual/shape.hpp"
#include "src/kernels/rocm/w8a8/shape.hpp"

namespace gufo::hip::residual {

constexpr bool HcDownF16Tiles(unsigned rows, unsigned cols) {
  return w8a8::SiluHalfShape(rows, cols);
}
constexpr bool HcFusedProjectionSupported(unsigned streams, unsigned hidden,
                                          unsigned rank) {
  return streams == 4 && hidden && hidden % 32 == 0 &&
         HcDownF16Tiles(rank, streams * hidden);
}
constexpr bool HcDownSiluF16Supported(unsigned streams, unsigned rank,
                                      unsigned rows, unsigned cols) {
  return streams == 4 && rank && rows == rank && cols && cols % streams == 0;
}
constexpr bool HcDownSiluQ8(unsigned streams, unsigned rank, unsigned rows,
                            unsigned cols) {
  return streams && rank == rows && w8a8::SiluQ8Shape(rows, cols);
}
constexpr bool HcWideMixerGeometry(unsigned streams, unsigned hidden) {
  return streams == 4 && hidden % 32 == 0;
}

struct MixMatrix {
  core::GgmlType format{};
  unsigned rows{}, cols{};
  bool present{};
};

struct MixShape {
  unsigned streams, hidden, rank;
  MixMatrix down, up;

  constexpr bool FullPair() const {
    return down.rows == rank && down.cols == streams * hidden &&
           up.rows == streams * hidden && up.cols == rank;
  }
};

// The two launchers in the wide rewrite share the same storage and shape
// contract. Their intermediate is a half-precision low-rank row.
template<class Down, class Up>
struct WideMix {
  Down down;
  Up up;
};

enum class MixStep {
  kFused,
  kWide,
  kTiledDown,
  kPackedDown,
  kHalfDown,
  kBatchHalfDown,
  kPackedUp,
  kHalfGateUp
};

struct MixLookup {
  MixStep step;
  MixShape shape;
};

inline constexpr std::string_view kHcMix = "hc_mix";
using MixFormat = std::optional<core::GgmlType>;
struct MixFormats {
  MixFormat down, up;
  constexpr bool operator==(const MixFormats&) const = default;
};

template<class Launchers>
using MixRegistry =
    core::weights::KernelRegistry<MixLookup, const Launchers*, MixFormats>;

// All mixer steps are registered under one operation. A rewrite selects the
// relevant step, with null formats marking operands that step does not read.
template<class Launchers>
constexpr auto MixEntries(const Launchers& kernels) {
  using T = core::GgmlType;
  using E = typename MixRegistry<Launchers>::Entry;
  using S = MixStep;
  return std::array{
      E{{kHcMix, {T::kQ8_0, T::kQ8_0}, "combine_and_mix"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kFused && s.FullPair() &&
                 FusedHcMixer(s.streams, s.hidden, s.rank);
        },
        &kernels},
      E{{kHcMix, {T::kQ8_0, T::kQ8_0}, "wide_mix"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kWide && s.FullPair() &&
                 HcFusedProjectionSupported(s.streams, s.hidden, s.rank);
        },
        &kernels},
      E{{kHcMix, {T::kQ8_0, {}}, "tiled_down"},
        [](MixLookup q) {
          return q.step == S::kTiledDown && q.shape.down.cols &&
                 q.shape.down.cols % 32 == 0;
        },
        &kernels},
      E{{kHcMix, {T::kQ8_0, T::kQ8_0}, "packed_down_silu"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kPackedDown && s.up.cols == s.rank &&
                 HcDownSiluQ8(s.streams, s.rank, s.down.rows, s.down.cols);
        },
        &kernels},
      E{{kHcMix, {T::kF16, T::kF16}, "half_down_silu"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kHalfDown &&
                 HcDownSiluF16Supported(s.streams, s.rank, s.down.rows,
                                        s.down.cols);
        },
        &kernels},
      E{{kHcMix, {T::kF16, {}}, "batch_half_down_silu"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kBatchHalfDown &&
                 HcDownSiluF16Supported(s.streams, s.rank, s.down.rows,
                                        s.down.cols);
        },
        &kernels},
      E{{kHcMix, {{}, T::kQ8_0}, "packed_up"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kPackedUp && s.rank && s.rank % 32 == 0 &&
                 s.up.cols == s.rank;
        },
        &kernels},
      E{{kHcMix, {{}, T::kQ8_0}, "half_gate_up"},
        [](MixLookup q) {
          const auto& s = q.shape;
          return q.step == S::kHalfGateUp && s.streams == 4 &&
                 s.hidden % 4 == 0 && s.up.rows && s.up.rows % 8 == 0 &&
                 s.up.cols && s.up.cols % 32 == 0;
        },
        &kernels}};
}

template<class Launchers>
constexpr const Launchers* ResolveMix(const MixRegistry<Launchers>& registry,
                                      MixStep step, MixShape shape) {
  MixFormats formats{
      shape.down.present ? MixFormat(shape.down.format) : std::nullopt,
      shape.up.present ? MixFormat(shape.up.format) : std::nullopt};
  switch (step) {
    case MixStep::kTiledDown:
    case MixStep::kBatchHalfDown:
      formats.up.reset();
      break;
    case MixStep::kPackedUp:
    case MixStep::kHalfGateUp:
      formats.down.reset();
      break;
    default:
      break;
  }
  return registry.Resolve(kHcMix, formats, {step, shape});
}

constexpr bool MixReadsFloatInject(MixMatrix matrix) {
  return matrix.present && matrix.format == core::GgmlType::kF32;
}

}  // namespace gufo::hip::residual
