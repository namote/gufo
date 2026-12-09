#pragma once
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/raster.hpp"
#include "src/kernels/rocm/w8a8/blocked_gemm.hpp"

namespace gufo::hip {
template<int TokTiles, bool StoreActivationSum>
__device__ __forceinline__ void BlockedSwiGluQuantEpilogue(
    const float (*acc_lo)[8], const float (*acc_hi)[8], float* scratch_lo,
    float* scratch_hi, const float* __restrict__ gate,
    void* __restrict__ q8_out, std::size_t batch, std::size_t m,
    std::size_t r_base, std::size_t t_base, int lane_id) {
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const std::size_t num_blocks = m / 32;
  const std::size_t blk = r_base / 32;
#pragma unroll
  for (int j = 0; j < TokTiles; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      scratch_lo[(sub_lane * 16) + (2 * l) + half_id] = acc_lo[j][l];
      scratch_hi[(sub_lane * 16) + (2 * l) + half_id] = acc_hi[j][l];
    }
    __builtin_amdgcn_wave_barrier();
    const std::size_t t0 = t_base + static_cast<std::size_t>(j * 16);
    std::int8_t* tile =
        Q8ActTile(q8_out, num_blocks, t0 / kQ8ActTileTokens, blk);
    // Every gate load for this tile is issued before any of the dependent math.
    // This epilogue runs after the K loop, so unlike the GEMM body there is no
    // other work left to hide memory latency behind: one load per step would
    // serialize sixteen round trips per tile, which measured as most of the
    // epilogue's cost. Sixteen floats per lane is sixteen registers, and the
    // block's whole gate panel (64 KiB) is far too large to stage instead.
    // A token past the batch contributes nothing and must not read `gate` out
    // of bounds; its tile slot is zeroed by ZeroQ8ActTailKernel, exactly as on
    // the separate-pass route.
    float g_lo[8];
    float g_hi[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int flat = (s * 32) + lane_id;
      const std::size_t tok = t0 + static_cast<std::size_t>(flat >> 4);
      const std::size_t row_base =
          (tok * m) + r_base + static_cast<std::size_t>(flat & 15);
      const bool live = tok < batch;
      g_lo[s] = live ? gate[row_base] : 0.0F;
      g_hi[s] = live ? gate[row_base + 16] : 0.0F;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int flat = (s * 32) + lane_id;
      const int tl = flat >> 4;
      const int row = flat & 15;
      const std::size_t tok = t0 + static_cast<std::size_t>(tl);
      const bool live = tok < batch;
      float v_lo = 0.0F;
      float v_hi = 0.0F;
      if (live) {
        v_lo = activation::GatedValue(g_lo[s], g_lo[s]) * scratch_lo[flat];
        v_hi = activation::GatedValue(g_hi[s], g_hi[s]) * scratch_hi[flat];
      }
      float max_abs = fmaxf(fabsf(v_lo), fabsf(v_hi));
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, 16));
      }
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q_lo = static_cast<std::int8_t>(roundf(v_lo * id));
      const auto q_hi = static_cast<std::int8_t>(roundf(v_hi * id));
      if (live) {
        tile[(tl * 16) + row] = q_lo;
        tile[256 + (tl * 16) + row] = q_hi;
        if (row == 0) {
          *reinterpret_cast<float*>(
              tile + kQ8ActScaleOffset +
              (static_cast<std::size_t>(tl) * sizeof(float))) = d;
        }
      }
      if constexpr (StoreActivationSum) {
        int qsum = static_cast<int>(q_lo) + static_cast<int>(q_hi);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          qsum += __shfl_xor(qsum, off, 16);
        }
        if (live && row == 0) {
          float* sums = Q8ActSumSidecar(q8_out, batch, m);
          sums[(((t0 / kQ8ActTileTokens * num_blocks) + blk) *
                kQ8ActTileTokens) +
               static_cast<std::size_t>(tl)] = d * static_cast<float>(qsum);
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

template<int BM, int BN, int BK, int WM, int WN, bool FusedSwiGluQuant = false,
         bool StoreActivationSum = false, bool SiluHalf = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    gemm::TileRaster raster, const void* __restrict__ w,
    const void* __restrict__ x_blocks,
    std::conditional_t<SiluHalf, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k,
    const float* __restrict__ swiglu_gate = nullptr,
    void* __restrict__ q8_out = nullptr, float scale = 1.0F) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  constexpr unsigned kOutputStride = SiluHalf ? 36 : 32;
  constexpr unsigned kOutputBytes = 8 * 16 * kOutputStride * sizeof(float);
  constexpr unsigned kABytes = BK * kRowTiles * 32 * sizeof(int32x4_t);
  constexpr unsigned kDwBytes = BK * kRowTiles * 16 * sizeof(float);
  constexpr unsigned kBBytes = BK * kTokTiles * 32 * sizeof(int32x4_t);
  constexpr unsigned kDxBytes = BK * kTokTiles * 16 * sizeof(float);
  constexpr unsigned kInputBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kWaveRowTiles % 2 == 0);
  __shared__ __attribute__((aligned(16))) unsigned char
      lds[kInputBytes > kOutputBytes ? kInputBytes : kOutputBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const auto coords = raster.Get(blockIdx.x);
  const std::size_t r_block = static_cast<std::size_t>(coords.x) * BM;
  const std::size_t t_block = static_cast<std::size_t>(coords.y) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage. Fetching one stage ahead lets the
  // latency of the scattered 34-byte block_q8_0 reads overlap the WMMA work
  // instead of gating the LDS fill.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  // opt-c179-gemm-addressing. An ISA dump of this kernel put only 64 of its
  // 2752 instructions in WMMA: ~309 were exec-mask manipulation
  // (`s_and_saveexec_b32` / `s_or_b32` / `s_and_b32`) from the per-thread
  // bounds guards below, and ~265 were 64-bit address arithmetic
  // (`v_mad_u64_u32`, `v_add_co_u32`) from recomputing `(r * num_blocks) + kb`
  // per stage. Both go away here:
  //
  //   * Every 64-bit base is hoisted out of the K loop, so a stage advance is a
  //     32-bit add.
  //   * Out-of-range rows and K blocks are CLAMPED rather than branched, and
  //     their *scale* is zeroed with a multiply. The epilogue then multiplies
  //     by dw = 0, so an out-of-range row contributes exactly zero with no
  //     divergence -- bit-identical to zero-filling the operands, because
  //     0 * dx * float(c) is 0 for any finite c.
  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  // The last macro tile may end at a 16-token scratch allocation boundary.
  const auto token_tile = tt_block + static_cast<std::size_t>(b_tile);
  const bool b_live = b_tile < kTokTiles;
  const auto* b_base = Q8ActTile(
      x_blocks, num_blocks, min(token_tile, (batch - 1) / kQ8ActTileTokens), 0);

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

    // Unroll the K blocks of a stage only if there are two. In a fully
    // unrolled BK=4 stage, the scheduler can move the LDS operand reads of all
    // blocks above the WMMAs of the first block. Clang 23 does this. Then the
    // kernel needs more than 256 VGPRs and spills.
#pragma unroll(BK <= 2 ? BK : 1)
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // The token-tile operands are read one tile at a time, inside the j loop,
      // rather than all kWaveTokTiles of them up front. Hoisting them held
      // 4 x (2 int32x4 + 1 float) = 36 extra VGPRs live across the whole WMMA
      // block, which is what pushed a BK=2 stage into 500 bytes/lane of
      // scratch.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaQuant<32>(a0[i], b0, c);
          c = WmmaQuant<32>(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
      // Keep the LDS operand reads of the next K block below the WMMAs of this
      // K block. This prevents the same spill in an unrolled BK=2 stage. The
      // arithmetic order does not change.
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  // The K panels are dead after the last stage. Reuse them for the stores.
  if constexpr (FusedSwiGluQuant) {
    static_assert(!FusedSwiGluQuant ||
                  (kWaveRowTiles == 2 && kABytes >= 8 * 256 * sizeof(float) &&
                   kBBytes >= 8 * 256 * sizeof(float)));
    BlockedSwiGluQuantEpilogue<kWaveTokTiles, StoreActivationSum>(
        acc[0], acc[1],
        reinterpret_cast<float*>(&s_a[0][0][0]) + (wave_id * 256),
        reinterpret_cast<float*>(&s_b[0][0][0]) + (wave_id * 256), swiglu_gate,
        q8_out, batch, m, r_block + static_cast<std::size_t>(wave_row * 32),
        t_block + static_cast<std::size_t>(wave_tok * kWaveTokTiles * 16),
        lane_id);
    return;
  }
  const auto output = [=](float v) {
    if constexpr (SiluHalf) {
      const float scaled = scale * v;
      return __float2half_rn(activation::SiluF(scaled));
    } else {
      return v;
    }
  };
  // Pair the row tiles so each wave stores a full 32-channel span per token.
  float* scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
  const unsigned channel = (lane_id & 1) * 16;
  const unsigned token = lane_id / 2;
  const float* src = scratch + token * kOutputStride + channel;
  const bool aligned =
      reinterpret_cast<std::uintptr_t>(y) % alignof(float4) == 0 && m % 4 == 0;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const unsigned at = sub_lane * kOutputStride + 2 * l + half_id;
        scratch[at] = acc[i][j][l];
        scratch[at + 16] = acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 = r_block + (wave_row * kWaveRowTiles + i) * 16;
      const std::size_t tok =
          t_block + (wave_tok * kWaveTokTiles + j) * 16 + token;
      if (tok < batch && r0 + 32 <= m && aligned) {
        auto* dst = y + tok * m + r0 + channel;
#pragma unroll
        for (int q = 0; q < 16; q += 4) {
          const float4 v = *reinterpret_cast<const float4*>(src + q);
          if constexpr (SiluHalf) {
            *reinterpret_cast<__half2*>(dst + q) =
                __halves2half2(output(v.x), output(v.y));
            *reinterpret_cast<__half2*>(dst + q + 2) =
                __halves2half2(output(v.z), output(v.w));
          } else {
            *reinterpret_cast<float4*>(dst + q) = v;
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + channel + q;
          if (r < m)
            y[tok * m + r] = output(src[q]);
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Launch geometry of W8A8BlockedWmmaGEMMKernel: one workgroup per output
/// tile, ordered by gemm::TileRaster.
template<int BM, int BN>
struct BlockedLaunch {
  dim3 grid;
  gemm::TileRaster raster;
  static BlockedLaunch For(std::size_t tokens, std::size_t m, std::size_t k) {
    const auto rows = unsigned((m + BM - 1) / BM);
    const auto token_tiles = unsigned((tokens + BN - 1) / BN);
    const auto raster = gemm::TileRaster::For(
        rows, token_tiles, BM * (k / 32) * sizeof(Q8_0Block),
        BN / kQ8ActTileTokens * (k / 32) * kQ8ActTileBytes);
    return {dim3(rows * token_tiles), raster};
  }
};

}  // namespace gufo::hip
