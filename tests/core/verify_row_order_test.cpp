// Host specifications of the lane-local and wave reduction orders used by
// the decode RowGemm instances. Use the same inputs for scalar and tiled rows.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "src/kernels/rocm/gemm/row_shape.hpp"
#include "src/kernels/rocm/ggml/lane_order.hpp"

namespace {
using Wave = std::array<float, 32>;
template<unsigned Rows>
using Tile = std::array<Wave, Rows>;

bool Same(float a, float b) {
  return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

float Sample(unsigned i) {
  return std::ldexp(float(int(i * 47 % 101) - 50), int(i % 27) - 19);
}

void Butterfly(Wave& wave, unsigned step) {
  for (; step; step >>= 1) {
    const Wave prior = wave;
    for (unsigned lane = 0; lane < wave.size(); ++lane)
      wave[lane] = prior[lane] + prior[lane ^ step];
  }
  for (float& sum : wave)
    if (sum == 0.0F)
      sum = 0.0F;
}

// PackedRows uses ForAffineStrips: one lane's low/high K16 fragments
// separated by K32 share a decoded strip. The offset applies once per K32.
template<unsigned Rows>
Tile<Rows> RoutedGate(unsigned expert, unsigned first, unsigned count) {
  Tile<Rows> sums{};
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned strip = lane; strip < 80; strip += 32) {
      const unsigned j = strip * 2 - strip % 2;
      for (unsigned half = 0; half < 2; ++half) {
        const float weight_scale =
            0.7138671875F * float(1 + (strip + expert + half) % 63);
        const float offset = 0.0030670166015625F * float((strip + expert) % 9);
        for (unsigned t = 0; t < count; ++t) {
          const unsigned block = j / 2 + half, row = first + t;
          const float dx = 0.10101318359375F * float(1 + (row + block) % 7);
          const int dot =
              int((block * 5881 + row * 37 + expert) % 19001) - 9500;
          const float sum_x = Sample(block + row * 55);
          float& sum = sums[t][lane];
          sum = std::fma(weight_scale * dx, float(dot), sum);
          if (j % 2 == 0 && offset != 0)
            sum = std::fma(-offset, sum_x, sum);
        }
      }
    }
  }
  return sums;
}

// PackedRows over unmapped rows (the Q6_K head): one lane walks its Q6
// strips, two K16 halves per strip, and applies each decoded half to every
// token of the job before the next half, in the one-token order.
template<unsigned Rows>
Tile<Rows> PackedHead(unsigned first, unsigned count, unsigned strips) {
  Tile<Rows> sums{};
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned strip = lane; strip < strips; strip += 32) {
      const unsigned sub = strip % 8, low = sub / 4 * 8 + sub % 4;
      for (unsigned half = 0; half < 2; ++half) {
        const unsigned j = strip / 8 * 16 + low + half * 4;
        const float weight_scale = 0.0072021484375F * float(1 + j % 61);
        for (unsigned t = 0; t < count; ++t) {
          const unsigned row = first + t;
          const float dx = 0.10101318359375F * float(1 + (row + j / 2) % 7);
          const int dot = int((j * 7919 + row * 131) % 16001) - 8000;
          float& sum = sums[t][lane];
          sum = std::fma(weight_scale * dx, float(dot), sum);
        }
      }
    }
  }
  return sums;
}

// The indexed Q5_1 down stripe shares the input across output channels;
// the scalar version reaches the same sub16 dot via QuantWarpBlockDot.
template<unsigned Channels>
Tile<Channels> RoutedDown(unsigned token, unsigned first, unsigned count) {
  Tile<Channels> sums{};
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned sub = lane; sub < 40; sub += 32) {
      std::array<float, 16> x;
      for (unsigned j = 0; j < 16; ++j)
        x[j] = Sample(sub * 16 + j + token * 71);
      for (unsigned r = 0; r < count; ++r) {
        const unsigned row = first + r;
        float& sum = sums[r][lane];
        for (unsigned j = 0; j < 16; ++j) {
          const float w =
              std::fma(0.03778076171875F, float((sub + row * 7 + j) % 32),
                       -0.1337890625F);
          sum = std::fma(w, x[j], sum);
        }
      }
    }
  }
  return sums;
}

template<unsigned Width, unsigned Tokens, unsigned Strips, bool Chain>
Tile<Tokens> Linear(unsigned first, unsigned count, unsigned k,
                    unsigned offset = 0) {
  Tile<Tokens> sums{};
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned base = lane * Width; base < k; base += Strips * 32 * Width) {
      for (unsigned strip = 0; strip < Strips; ++strip) {
        const unsigned col = base + strip * 32 * Width;
        if (col >= k)
          break;
        for (unsigned t = 0; t < count; ++t) {
          float& sum = sums[t][lane];
          float part = Chain ? sum : 0.0F;
          for (unsigned j = 0; j < Width; ++j) {
            const float w = col + j < k ? Sample(offset + col + j) : 0.0F;
            const float x =
                col + j < k ? Sample(offset + col + j + (first + t) * 7) : 0.0F;
            part = std::fma(w, x, part);
          }
          sum = Chain ? part : sum + part;
        }
      }
    }
  }
  return sums;
}

template<unsigned Tokens>
std::array<float, Tokens> SplitLinear(unsigned first, unsigned count,
                                      unsigned k) {
  const unsigned depth = k / 2;
  auto front = Linear<4, Tokens, 4, true>(first, count, depth);
  auto back = Linear<4, Tokens, 4, true>(first, count, depth, depth);
  std::array<float, Tokens> result{};
  for (unsigned t = 0; t < count; ++t) {
    Butterfly(front[t], 16);
    Butterfly(back[t], 16);
    result[t] = front[t][0] + back[t][0];
  }
  return result;
}

// Wide unsplit LinearRows (WideRowShape) read eight strips per lane step in the
// one-strip column order: each token equals the one-strip, one-token row.
bool WideOrder() {
  using gufo::hip::gemm::WideRowShape;
  static_assert(WideRowShape(2048) && WideRowShape(8192));
  static_assert(!WideRowShape(1024) && !WideRowShape(3072) && !WideRowShape(0));
  for (unsigned k : {2048U, 4096U}) {
    for (unsigned count = 1; count <= 4; ++count) {
      const auto wide = Linear<8, 4, 8, false>(3, count, k);
      for (unsigned t = 0; t < count; ++t) {
        const auto narrow = Linear<8, 1, 1, false>(t + 3, 1, k);
        for (unsigned lane = 0; lane < 32; ++lane)
          if (!Same(wide[t][lane], narrow[0][lane]))
            return false;
      }
    }
  }
  return true;
}

bool SplitOrder() {
  using gufo::hip::gemm::SplitF16RowShape;
  static_assert(SplitF16RowShape(16, 512));
  static_assert(!SplitF16RowShape(17, 512));
  static_assert(!SplitF16RowShape(16, 640));
  static_assert(!SplitF16RowShape(0, 512));
  for (unsigned k : {512U, 1024U, 1536U, 4096U}) {
    for (unsigned count = 1; count <= 4; ++count) {
      const auto multi = SplitLinear<4>(3, count, k);
      for (unsigned t = 0; t < count; ++t)
        if (!Same(multi[t], SplitLinear<1>(t + 3, 1, k)[0]))
          return false;
    }
  }
  // The old unsplit width put x[4] behind 2^24 in lane zero, losing it.
  Wave split{}, flat{};
  split[0] = flat[0] = 0x1p24F;
  split[1] = 1.0F;
  split[2] = flat[1] = -0x1p24F;
  Butterfly(split, 16);
  Butterfly(flat, 16);
  return Same(split[0], 1.0F) && Same(flat[0], 0.0F);
}

template<unsigned Rows, class Singleton>
bool Match(Tile<Rows> multi, unsigned count, Singleton singleton) {
  for (unsigned t = 0; t < count; ++t) {
    auto scalar = singleton(t);
    Butterfly(scalar, 16);
    Butterfly(multi[t], 16);
    for (unsigned lane = 0; lane < 32; ++lane)
      if (!Same(scalar[lane], multi[t][lane]))
        return false;
  }
  return true;
}

bool RoutedDownTileOrder(unsigned count) {
  constexpr unsigned channels = 8, first = 21;
  constexpr std::array<unsigned, 2> slots{4, 39};
  for (unsigned active = 1; active <= slots.size(); ++active) {
    const unsigned stripe = 4 / active;
    Tile<channels * slots.size()> sums{};
    for (unsigned lane = 0; lane < 32; ++lane)
      for (unsigned sub = lane; sub < 40; sub += 32)
        for (unsigned base = 0; base < channels; base += stripe)
          for (unsigned j = 0; j < 16; ++j)
            for (unsigned r = base; r < base + stripe; ++r) {
              const unsigned row = first + std::min(r, count - 1);
              const float w =
                  std::fma(0.03778076171875F, float((sub + row * 7 + j) % 32),
                           -0.1337890625F);
              for (unsigned t = 0; t < active; ++t) {
                auto& sum = sums[r * slots.size() + t][lane];
                sum = std::fma(w, Sample(sub * 16 + j + slots[t] * 71), sum);
              }
            }
    for (unsigned t = 0; t < active; ++t) {
      const auto single = RoutedDown<channels>(slots[t], first, count);
      Tile<channels> tiled{};
      for (unsigned r = 0; r < count; ++r)
        tiled[r] = sums[r * slots.size() + t];
      if (!Match<channels>(tiled, count, [&](unsigned r) { return single[r]; }))
        return false;
    }
  }
  return true;
}

bool RoutedAndLinear() {
  Wave zeros;
  zeros.fill(-0.0F);
  Butterfly(zeros, 16);
  if (!Same(zeros[0], 0.0F))
    return false;
  Wave tiny{};
  tiny[0] = -std::numeric_limits<float>::denorm_min();
  Butterfly(tiny, 16);
  if (!Same(tiny[0], -std::numeric_limits<float>::denorm_min()))
    return false;
  // One concrete 11x lowering moved the dot before the GGML scale code.
  const float d = 0.7138671875F, dx = 0.10101318359375F, code = 45.F;
  const float dot = 7983.F, acc = 0.7890625F;
  if (Same(std::fma((d * dx) * dot, code, acc),
           std::fma((d * code) * dx, dot, acc)))
    return false;
  // Carrying the Q5_1 lane sum into K16 differs from reducing K16 first.
  float carried = 0x1p24F, separate = 0.0F;
  const std::array<float, 16> strip{1.0F, -0x1p24F, 1.0F};
  for (float x : strip) {
    carried = std::fma(1.0F, x, carried);
    separate = std::fma(1.0F, x, separate);
  }
  if (!Same(carried, 1.0F) || !Same(separate + 0x1p24F, 2.0F))
    return false;
  for (unsigned count = 1; count <= 8; ++count) {
    if (count <= 4 &&
        !Match<4>(RoutedGate<4>(11, 3, count), count,
                  [](unsigned t) { return RoutedGate<1>(11, t + 3, 1)[0]; }))
      return false;
    for (unsigned strips : {16U, 64U, 80U})
      if (!Match<8>(PackedHead<8>(5, count, strips), count,
                    [strips](unsigned t) {
                      return PackedHead<1>(t + 5, 1, strips)[0];
                    }))
        return false;
    if (!RoutedDownTileOrder(count) ||
        !Match<8>(RoutedDown<8>(4, 21, count), count,
                  [](unsigned r) { return RoutedDown<1>(4, r + 21, 1)[0]; }))
      return false;
    for (unsigned k : {653U, 768U, 1024U}) {
      if (!Match<8>(Linear<8, 8, 1, false>(3, count, k), count,
                    [k](unsigned t) {
                      return Linear<8, 1, 1, false>(t + 3, 1, k)[0];
                    }) ||
          !Match<8>(Linear<4, 8, 2, true>(3, count, k), count, [k](unsigned t) {
            return Linear<4, 1, 4, true>(t + 3, 1, k)[0];
          }))
        return false;
    }
  }
  return true;
}

// The routed row stripe (Q8_0, Q4_K, Q5_K by K32 unit) runs a row of at
// most 16 units in half a wave: lanes 16-31 hold the next row, each half adds
// the +0 the one-row sum adds from its empty upper lanes, then sums its 16
// lanes. Each half equals the one-row sum of its row bit for bit.
bool HalfWaveRows() {
  for (unsigned seed = 0; seed < 64; ++seed) {
    for (unsigned units : {1U, 8U, 16U}) {
      Wave even{}, odd{}, halves{};
      for (unsigned lane = 0; lane < units; ++lane) {
        even[lane] = Sample(lane * 13 + seed);
        odd[lane] = Sample(lane * 29 + seed * 7 + 3);
      }
      if (seed % 4 == 1)
        even[0] = -0.0F;
      if (seed % 4 == 2) {
        odd.fill(0.0F);
        odd[units - 1] = -0.0F;
      }
      for (unsigned lane = 0; lane < 16; ++lane) {
        halves[lane] = even[lane] + 0.0F;
        halves[lane + 16] = odd[lane] + 0.0F;
      }
      Butterfly(even, 16);
      Butterfly(odd, 16);
      Butterfly(halves, 8);
      for (unsigned lane = 0; lane < 16; ++lane)
        if (!Same(halves[lane], even[0]) || !Same(halves[lane + 16], odd[0]))
          return false;
    }
  }
  return true;
}

// A row of the F32 recurrent state: four lanes, 32 elements per lane.
using State = std::array<float, 128>;
void GdnRows(State& state, unsigned first, float* out, unsigned rows) {
  for (unsigned t = first; t < first + rows; ++t) {
    Wave prediction{}, result{};
    State key;
    for (unsigned i = 0; i < state.size(); ++i) {
      key[i] = Sample(i + t * 3) / 65536.F;
      state[i] *= 0.97F;
      auto& lane = prediction[i / 32];
      lane = std::fma(state[i], key[i], lane);
    }
    Butterfly(prediction, 2);
    for (unsigned i = 0; i < state.size(); ++i) {
      const unsigned lane = i / 32;
      const float gain = 0.89F * (0.03F - prediction[lane]);
      state[i] = std::fma(gain, key[i], state[i]);
      result[lane] = std::fma(state[i], Sample(i + t * 7), result[lane]);
    }
    Butterfly(result, 2);
    *out++ = result[0];
  }
}

bool Recurrent() {
  State multi{}, scalar{};
  std::array<float, 8> out;
  GdnRows(multi, 0, out.data(), out.size());
  for (unsigned t = 0; t < out.size(); ++t) {
    float one;
    GdnRows(scalar, t, &one, 1);
    if (!Same(one, out[t]))
      return false;
  }
  for (unsigned i = 0; i < multi.size(); ++i)
    if (!Same(multi[i], scalar[i]))
      return false;
  return true;
}

// PackedRowDot gives two lanes each K32 and walks K in ascending groups.
// Fused HC may fetch two strips per iteration at width one.
template<unsigned Rows, unsigned Group>
Tile<Rows> Packed(unsigned first, unsigned count, unsigned blocks) {
  Tile<Rows> sums{};
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned b = lane / 2; b < blocks; b += Group * 16) {
      for (unsigned g = 0; g < Group; ++g) {
        const unsigned block = b + g * 16;
        const float dw = 0.017852783203125F * float(1 + block % 7);
        for (unsigned t = 0; t < count; ++t) {
          const unsigned token = first + t;
          const float dx = 0.10101318359375F * float(1 + (block + token) % 5);
          const int dot =
              int((block * 3481 + lane * 591 + token * 89) % 180001) - 90000;
          sums[t][lane] = std::fma(dw * dx, float(dot), sums[t][lane]);
        }
      }
    }
  }
  return sums;
}

template<unsigned Rows>
bool PackedOrder() {
  constexpr unsigned slots = std::bit_ceil(Rows), lanes = 32 / slots;
  for (unsigned blocks : {3U, 20U, 32U, 64U}) {
    for (unsigned count = 1; count <= Rows; ++count) {
      const auto packed = Packed<Rows, 1>(7, count, blocks);
      Tile<slots> tile{};
      for (unsigned t = 0; t < count; ++t) {
        tile[t] = packed[t];
        const auto scalar = blocks % 32 == 0
                                ? Packed<1, 2>(7 + t, 1, blocks)[0]
                                : Packed<1, 1>(7 + t, 1, blocks)[0];
        for (unsigned lane = 0; lane < 32; ++lane)
          if (!Same(scalar[lane], tile[t][lane]))
            return false;
      }
      auto distributed = tile;
      for (unsigned step = 16; step >= lanes; step >>= 1) {
        const auto previous = distributed;
        const unsigned middle = step / lanes;
        for (unsigned t = 0; t < middle; ++t) {
          for (unsigned lane = 0; lane < 32; ++lane) {
            // Lane xor step sends the other half of its token pair.
            const unsigned token = t + ((lane & step) ? middle : 0);
            distributed[t][lane] =
                previous[token][lane] + previous[token][lane ^ step];
          }
        }
      }
      Butterfly(distributed[0], lanes / 2);
      for (unsigned t = 0; t < count; ++t) {
        Butterfly(tile[t], 16);
        for (unsigned lane = t * lanes; lane < (t + 1) * lanes; ++lane)
          if (!Same(distributed[0][lane], tile[t][lane]))
            return false;
      }
    }
  }
  return true;
}
// The one-row GEMV's sub-block sequence per lane (QuantWarpBlockDot):
// ForAffineStrips, ForQ6Strips, or ForQuantSub16.
using gufo::hip::Sub16Order;
using Lanes = std::array<std::vector<unsigned>, 32>;
Lanes DecodeSubs(Sub16Order order, unsigned subs) {
  Lanes lanes;
  for (unsigned lane = 0; lane < 32; ++lane) {
    if (order == Sub16Order::kLinear) {
      for (unsigned sub = lane; sub < subs; sub += 32)
        lanes[lane].push_back(sub);
      continue;
    }
    for (unsigned strip = lane; strip < subs / 2; strip += 32) {
      const unsigned sub = strip % 8;
      for (unsigned half = 0; half < 2; ++half)
        lanes[lane].push_back(order == Sub16Order::kAffineStrips
                                  ? strip * 2 - sub % 2 + half * 2
                                  : strip / 8 * 16 + sub / 4 * 8 + sub % 4 +
                                        half * 4);
    }
  }
  return lanes;
}

// SmallBatchKQuantExactFp32GEMMKernel's walk: stages of 32 * Tiles
// sub-blocks, Phases = 32 / logical lanes, slot = tile * 32 + lane, and the
// sub-block LaneSub16 assigns to stage position phase * lanes + slot.
template<unsigned LogicalLanes, unsigned Tiles>
Lanes GroupedSubs(Sub16Order order, unsigned subs) {
  constexpr unsigned phases = 32 / LogicalLanes;
  Lanes lanes;
  const unsigned end =
      order == Sub16Order::kLinear ? subs : (subs + 63) / 64 * 64;
  for (unsigned base = 0; base < end; base += 32 * Tiles)
    for (unsigned phase = 0; phase < phases; ++phase)
      for (unsigned tile = 0; tile < Tiles; ++tile)
        for (unsigned lane = 0; lane < LogicalLanes; ++lane) {
          const unsigned pos = phase * LogicalLanes + tile * 32 + lane;
          const unsigned sub =
              gufo::hip::LaneSub16(order, base / 32 + pos / 32, pos % 32);
          // The logical lane of the one-row wave this slot reproduces.
          if (sub < subs)
            lanes[pos % 32].push_back(sub);
        }
  return lanes;
}

// The per-lane K16 steps (AffineSub16Step, ScaledSub16Step), then the wave
// sum. Sixteen-lane groups
// keep the two halves apart and add them as the butterfly's first step.
float LaneDot(Sub16Order order, const std::vector<unsigned>& subs,
              unsigned row) {
  float sum = 0.0F;
  for (unsigned sub : subs) {
    const float scale = 0.0072021484375F * float(1 + (sub + row) % 61);
    const float minimum = 0.0030670166015625F * float((sub * 3 + row) % 9);
    float dot = 0.0F, xsum = 0.0F;
    for (unsigned j = 0; j < 16; ++j) {
      const float q = float((sub * 7 + j * 5 + row) % 32);
      const float x = Sample(sub * 16 + j + row * 13);
      dot = std::fma(q, x, dot);
      xsum += x;
    }
    sum = order == Sub16Order::kAffineStrips
              ? sum + std::fma(scale, dot, -(minimum * xsum))
              : sum + scale * dot;
  }
  return sum;
}

template<unsigned LogicalLanes, unsigned Tiles>
bool GroupedRow(Sub16Order order, unsigned subs) {
  const auto decode = DecodeSubs(order, subs);
  const auto grouped = GroupedSubs<LogicalLanes, Tiles>(order, subs);
  if (decode != grouped)
    return false;
  for (unsigned row = 0; row < 3; ++row) {
    Wave scalar, phases[2]{};
    for (unsigned lane = 0; lane < 32; ++lane) {
      scalar[lane] = LaneDot(order, decode[lane], row);
      phases[lane / LogicalLanes % 2][lane % LogicalLanes] =
          LaneDot(order, grouped[lane], row);
    }
    Butterfly(scalar, 16);
    Wave tile = phases[0];
    if (LogicalLanes == 16)
      for (unsigned lane = 0; lane < 16; ++lane) {
        tile[lane] = phases[0][lane] + phases[1][lane];
        tile[lane + 16] = phases[1][lane] + phases[0][lane];
      }
    Butterfly(tile, LogicalLanes == 16 ? 8 : 16);
    if (!Same(scalar[0], tile[0]))
      return false;
  }
  return true;
}

bool GroupedOrder() {
  // The grouped kernel carries a strip's second sub-block from the even step
  // to the odd one: that sub-block is the even one plus a fixed distance.
  for (auto order : {Sub16Order::kAffineStrips, Sub16Order::kQ6Strips}) {
    const unsigned second =
        gufo::hip::LaneSub16(order, 1, 0) - gufo::hip::LaneSub16(order, 0, 0);
    for (unsigned step = 0; step < 8; step += 2)
      for (unsigned lane = 0; lane < 32; ++lane)
        if (gufo::hip::LaneSub16(order, step + 1, lane) !=
            gufo::hip::LaneSub16(order, step, lane) + second)
          return false;
  }
  // K is a multiple of 256: 16 sub-blocks per super-block, partial stages.
  for (unsigned blocks : {1U, 3U, 4U, 5U, 16U, 21U}) {
    const unsigned subs = blocks * 16;
    for (auto order : {Sub16Order::kLinear, Sub16Order::kAffineStrips,
                       Sub16Order::kQ6Strips})
      if (!GroupedRow<32, 1>(order, subs) || !GroupedRow<32, 2>(order, subs) ||
          !GroupedRow<32, 4>(order, subs) || !GroupedRow<16, 1>(order, subs))
        return false;
  }
  return true;
}
}  // namespace

int main() {
  if (!GroupedOrder()) {
    std::fputs("grouped GGML verification row order differs\n", stderr);
    return 1;
  }
  if (!RoutedAndLinear() || !HalfWaveRows() || !SplitOrder() || !WideOrder() ||
      !Recurrent()) {
    std::fputs("routed, linear, or GDN verification row order differs\n",
               stderr);
    return 1;
  }
  if (!PackedOrder<1>() || !PackedOrder<2>() || !PackedOrder<3>() ||
      !PackedOrder<4>() || !PackedOrder<5>() || !PackedOrder<6>() ||
      !PackedOrder<7>() || !PackedOrder<8>()) {
    std::fputs("packed Q8 verification row order differs\n", stderr);
    return 1;
  }
}
