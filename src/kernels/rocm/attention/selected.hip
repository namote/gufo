// Attention over the cache: the selected-block attention of decode and
// short batches with the merge of its split partials, and the masked causal
// prefill attention on the WMMA matrix cores.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include <array>

#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/attention/merge.hpp"
#include "src/kernels/rocm/attention/paged.hpp"
#include "src/kernels/rocm/attention/selected_wmma.hpp"
#include "src/kernels/rocm/kv/kv_read.hpp"

namespace gufo::hip::attention {

namespace {

/// grid n_tokens rows, block 256. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
/// Row t of a launch whose `mask`, `lists` and `counts` address its row 0
/// and `*start_pos` its position (GatheredAttention passes each session so).
__device__ __forceinline__ void CompactSelectionRow(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t t, std::uint32_t ratio,
    std::uint32_t* lists, std::uint32_t* counts, std::uint32_t capacity) {
  // Each thread owns kWords consecutive mask words, so one pass covers
  // 256 * kWords * 32 blocks (131,072 tokens at ratio 4, 32,768 at ratio 1)
  // and the loads are
  // issued together instead of one dependent window at a time.
  constexpr std::uint32_t kWords = 4;
  constexpr std::uint32_t kChunk = 256 * kWords;  // words per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_kv = *start_pos + t + 1;
  const std::uint32_t n_complete = n_kv / ratio;  // tail_start / ratio
  // The position comes from the device, the row size from the host: blocks
  // past mask_words have no mask bits and are not selected.
  const std::uint32_t n_words = min((n_complete + 31) / 32, mask_words);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

__global__ void CompactSelectionKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity) {
  CompactSelectionRow(mask, mask_words, start_pos, blockIdx.x, ratio, lists,
                      counts, capacity);
}

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and MergeSplits
/// combines them, otherwise the normalized row goes straight to `out`.
/// With `lists`/`counts` (CompactSelectionKernel's output) the selected
/// blocks are read from the ready-made list instead of being compacted from
/// the mask: 256 / ratio blocks per tile (64 at ratio 4, 256 single tokens at
/// ratio 1). At ratio 4 these are the mask walk's tiles dealt to the splits
/// in the same order, so the output is bitwise identical.
/// Each tile's key rows are resolved once when its keys are dealt (the block
/// table, or KVarN's plane and record), so a row load is one LDS read and one
/// vector load, as with contiguous storage.
/// The body serves query row t of a launch whose q, out, partials, mask,
/// lists and counts address its row 0 and `*start_pos` its position: a
/// gathered launch (GatheredAttention) passes each session's rows so, and
/// every row keeps the one-session arithmetic.
template<std::uint32_t kGroup, int kKvarn>
__device__ __forceinline__ void AttendQueryRow(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t t,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, const std::uint32_t* lists,
    const std::uint32_t* counts, std::uint32_t capacity,
    const std::uint32_t* kv_blocks, const KvarnReadView& kvarn,
    std::uint32_t dense_prefix) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  // keys[i]'s row (KvRow) or KVarN source (KvarnSource), for every lane: an
  // empty lane resolves the last key, whose row it reads and never uses.
  __shared__ std::uint32_t key_rows[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  // A block serves kGroup query heads of one KV head: every K and V row it
  // loads feeds each head's unchanged arithmetic.
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr ? nullptr
                      : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  // Thread i deals key `key` to tile lane i (n_kv marks an empty lane).
  const auto set_key = [&](std::uint32_t key) {
    keys[i] = key;
    const std::uint32_t j = min(key, n_kv - 1);
    if constexpr (kKvarn)
      key_rows[i] = KvarnSource(kvarn, pos, j);
    else
      key_rows[i] = static_cast<std::uint32_t>(KvRow(kv_blocks, j));
  };
  // `kKey` (std::true_type or std::false_type) picks K or V.
  const auto load_batch = [&](auto kKey, std::uint32_t base, uint4* rows) {
    constexpr bool key = decltype(kKey)::value;
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t row = key_rows[base + b];
      if constexpr (kKvarn)
        rows[b] = KvarnLoad8<kKvarn, key>(kvarn, row, kvh, lane * 8);
      else
        rows[b] = *reinterpret_cast<const uint4*>(
            (key ? k_head : v_head) + (std::size_t{row} * kv_stride) +
            (lane * 8));
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
      }
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    // The batch loops stay rolled, as the compiler kept them before the
    // rows were resolved per tile: five inlined tile steps, unrolled, grow
    // the kernel past the instruction cache (KVarN most).
#pragma unroll 1
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(std::true_type{}, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        unpack8(rows[b], kv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = j < n_kv ? dot * scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = SoftmaxScale(m[g], m_new);
      const float pj = SoftmaxScale(s_mine[g], m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
#pragma unroll 1
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(std::false_type{}, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr || pos < dense_prefix) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      set_key(tile + i < n_kv ? tile + i : n_kv);
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    // Tiles are cut from the running compacted list, not per window: the
    // budget's ~512 selected blocks make the same eight full tiles at any
    // depth, dealt round-robin over the splits. Cut per window, a deep
    // context scattered them into dozens of mostly empty tiles, and every
    // window holding fewer than one tile's blocks landed on split 0 alone,
    // so decode attention grew with the context instead of the budget.
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;    // compacted blocks not yet cut into a tile
    std::uint32_t tile_no = 0;  // tiles cut so far (the same in every split)
    if (lists != nullptr) {
      // The whole row's list is ready. At ratio 4 a tile is 64 blocks,
      // exactly the carry room, so the window loop below never attends a
      // partial tile in its window; it cuts full tiles and leaves one
      // trailing partial tile, which is the last tile here.
      const std::uint32_t n = counts[t];
      const std::uint32_t* row = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t entry = i / ratio;   // this thread's block in a tile
      const std::uint32_t offset = i % ratio;  // and its key within the block
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        set_key(entry < len ? (row[t0 + entry] * ratio) + offset : n_kv);
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; lists == nullptr && w0 < n_complete;
         w0 += kWindow) {
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan,
      // appending after the carried-over blocks.
      // The four blocks share one mask word: read it once.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      // Blocks past the mask row are unselected (see CompactSelectionKernel).
      const std::uint32_t word =
          b0 < n_complete && b0 / 32 < mask_words ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        set_key(entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv);
        __syncthreads();
        tile_step();
      }
      // Move the partial tile's blocks to the front for the next window.
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      set_key(entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv);
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      set_key(tail_start + i < n_kv ? tail_start + i : n_kv);
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] =
            l[g] ? total / l[g] : 0.F;
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

template<std::uint32_t kGroup, int kKvarn>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, const std::uint32_t* kv_blocks, KvarnReadView kvarn,
    std::uint32_t dense_prefix) {
  AttendQueryRow<kGroup, kKvarn>(q, k_cache, v_cache, mask, mask_words, out,
                                 partials, start_pos, blockIdx.y, heads,
                                 kv_heads, d, ratio, lists, counts, capacity,
                                 kv_blocks, kvarn, dense_prefix);
}

/// The items of one gathered launch (kernel arguments) and the first launch
/// row of each; launch row r belongs to the last item whose first row is at
/// most r. The launch's gathered scratch (partials, lists, counts) starts at
/// its row 0.
struct GatheredLaunch {
  GatheredQueries item[kGatheredQueryItems];
  std::uint32_t row[kGatheredQueryItems];
  std::uint32_t count;
  __device__ std::uint32_t Find(std::uint32_t r) const {
    std::uint32_t j = 0;
    while (j + 1 < count && r >= row[j + 1])
      ++j;
    return j;
  }
};

/// grid launch rows, block 256: CompactSelectionKernel of each item's rows.
__global__ void GatheredCompactKernel(GatheredLaunch launch,
                                      std::uint32_t mask_words,
                                      std::uint32_t ratio, std::uint32_t* lists,
                                      std::uint32_t* counts,
                                      std::uint32_t capacity) {
  const std::uint32_t j = launch.Find(blockIdx.x), first = launch.row[j];
  const GatheredQueries& item = launch.item[j];
  CompactSelectionRow(item.mask, mask_words, item.start_pos, blockIdx.x - first,
                      ratio, lists + std::size_t{first} * capacity,
                      counts + first, capacity);
}

/// grid (heads / kGroup, launch rows, splits), block 256: AttentionKernel of
/// each item's rows over its own cache and positions.
template<std::uint32_t kGroup, int kKvarn>
__global__ void GatheredAttentionKernel(
    GatheredLaunch launch, std::uint32_t mask_words, float* partials,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, const std::uint32_t* lists,
    const std::uint32_t* counts, std::uint32_t capacity,
    std::uint32_t dense_prefix) {
  const std::uint32_t j = launch.Find(blockIdx.y), first = launch.row[j];
  const GatheredQueries& item = launch.item[j];
  const KvarnReadView view = item.kvarn;
  const std::size_t part =
      std::size_t{first} * heads * gridDim.z * (std::size_t{d} + 2);
  AttendQueryRow<kGroup, kKvarn>(
      item.q, kKvarn ? view.k_fp16 : item.k_cache,
      kKvarn ? view.v_fp16 : item.v_cache, item.mask, mask_words, item.out,
      partials + part, item.start_pos, blockIdx.y - first, heads, kv_heads, d,
      ratio, lists ? lists + std::size_t{first} * capacity : nullptr,
      counts ? counts + first : nullptr, capacity, item.kv_blocks, view,
      dense_prefix);
}

struct SelectedPartials {
  const float* partials;
  float* output;
  unsigned heads, width, splits;
  struct Row {
    const float* part;
    float* out;
    unsigned stride;
    __device__ float Sink() const { return -INFINITY; }
    __device__ float Max(unsigned s) const {
      return part[std::size_t{s} * stride];
    }
    __device__ float Sum(unsigned s) const {
      return part[std::size_t{s} * stride + 1];
    }
    __device__ float Numerator(unsigned s, unsigned d) const {
      return part[std::size_t{s} * stride + 2 + d];
    }
    __device__ void Store(unsigned d, float x) const { out[d] = x; }
  };
  __device__ Row operator()(unsigned token, unsigned head) const {
    const auto row = std::size_t{token} * heads + head;
    return {partials + row * splits * (width + 2), output + row * width,
            width + 2};
  }
};
/// SelectedPartials of a gathered launch: partial rows in launch order, each
/// item's merged rows to its own context.
struct GatheredPartials {
  GatheredLaunch launch;
  const float* partials;
  unsigned heads, width, splits;
  __device__ SelectedPartials::Row operator()(unsigned token,
                                              unsigned head) const {
    const auto j = launch.Find(token);
    const auto row = std::size_t{token} * heads + head;
    const auto local = std::size_t{token - launch.row[j]} * heads + head;
    return {partials + row * splits * (width + 2),
            launch.item[j].out + local * width, width + 2};
  }
};
template<unsigned Class, int Bits>
void LaunchPerQuery(const float* q, const __half* k_cache,
                    const __half* v_cache, const std::uint32_t* mask,
                    std::uint32_t mask_words, float* out, float* partials,
                    std::uint32_t splits, std::uint32_t n_tokens,
                    const std::uint32_t* start_pos, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t d,
                    std::uint32_t ratio, hipStream_t stream,
                    std::uint32_t* lists, std::uint32_t* counts,
                    std::uint32_t list_capacity, const std::uint32_t* kv_blocks,
                    const KvarnReadView* kvarn, std::uint32_t dense_prefix) {
  constexpr bool compact = (Class & 2) != 0;
  constexpr bool merge = (Class & 4) != 0;
  constexpr unsigned Group = (Class & 1) ? 2 : 4;
  const auto z = merge ? splits : 1u;
  if constexpr (compact) {
    hipLaunchKernelGGL(CompactSelectionKernel, dim3(n_tokens), dim3(kThreads),
                       0, stream, mask, mask_words, start_pos, ratio, lists,
                       counts, list_capacity);
  } else {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  // KVarN reads through the view; its FP16 planes stand in for the caches
  // so the kernel tells K from V.
  const KvarnReadView view = kvarn != nullptr ? *kvarn : KvarnReadView{};
  if (kvarn != nullptr) {
    k_cache = kvarn->k_fp16;
    v_cache = kvarn->v_fp16;
  }
  hipLaunchKernelGGL((AttentionKernel<Group, Bits>),
                     dim3(heads / Group, n_tokens, z), dim3(kThreads), 0,
                     stream, q, k_cache, v_cache, mask, mask_words, out,
                     partials, start_pos, heads, kv_heads, d, ratio, lists,
                     counts, list_capacity, kv_blocks, view, dense_prefix);
  if constexpr (merge)
    LaunchMerge<256>(SelectedPartials{partials, out, heads, d, z}, n_tokens,
                     heads, z, stream);
}
// Other head geometries use the common per-query kernel. Only the causal
// bounds, sparse block visibility and cache representation belong to this map.
template<int Bits>
struct SelectedRows {
  const float* queries;
  const __half *keys, *values;
  const unsigned *mask, *pages, *position;
  float *out, *partials;
  unsigned words, heads, kv_heads, width, ratio, prefix, splits;
  KvarnReadView cache;
  struct Row {
    const SelectedRows& map;
    unsigned token, head, split, end;
    std::size_t offset;
    __device__ int Begin() const {
      return std::uint64_t{end} * split / map.splits;
    }
    __device__ int End() const {
      return std::uint64_t{end} * (split + 1) / map.splits;
    }
    __device__ float Query(unsigned d) const { return map.queries[offset + d]; }
    template<bool Key>
    __device__ float Read(unsigned pos, unsigned d) const {
      const unsigned kv = head / (map.heads / map.kv_heads);
      if constexpr (Bits) {
        const auto source = KvarnSource(map.cache, end - 1, pos);
        const auto raw =
            KvarnLoad8<Bits, Key>(map.cache, source, kv, d & ~7u, map.width);
        return __half2float(reinterpret_cast<const __half*>(&raw)[d % 8]);
      } else {
        const auto row = KvRow(map.pages, pos);
        const auto* base = Key ? map.keys : map.values;
        return ReadKv<KvFormat::kFp16>(
            base[(row * map.kv_heads + kv) * map.width + d]);
      }
    }
    __device__ float Key(unsigned pos, unsigned d) const {
      return Read<true>(pos, d);
    }
    __device__ float Value(unsigned pos, unsigned d) const {
      return Read<false>(pos, d);
    }
    __device__ bool Visible(unsigned pos) const {
      const unsigned block = pos / map.ratio;
      return !map.mask || end - 1 < map.prefix || block >= end / map.ratio ||
             (block / 32 < map.words &&
              (map.mask[std::size_t{token} * map.words + block / 32] &
               (1u << (block % 32))));
    }
    __device__ float Score(float dot, unsigned) const {
      return dot * rsqrtf(float(map.width));
    }
    __device__ void Store(unsigned d, float value, float maximum,
                          float sum) const {
      if (map.splits == 1) {
        map.out[offset + d] = sum ? value / sum : 0.F;
        return;
      }
      float* part =
          map.partials +
          ((std::size_t{token} * map.heads + head) * map.splits + split) *
              (map.width + 2);
      part[d + 2] = value;
      if (!d) {
        part[0] = maximum;
        part[1] = sum;
      }
    }
  };
  __device__ Row operator()(unsigned token, unsigned head,
                            unsigned split) const {
    return {*this,
            token,
            head,
            split,
            *position + token + 1,
            (std::size_t{token} * heads + head) * width};
  }
};

template<int Bits>
void RunSelectedRows(const float* q, const __half* k, const __half* v,
                     const unsigned* mask, unsigned words, float* out,
                     float* partials, unsigned splits, unsigned n,
                     const unsigned* start, unsigned heads, unsigned kv_heads,
                     unsigned d, unsigned ratio, hipStream_t stream, unsigned*,
                     unsigned*, unsigned, const unsigned* pages,
                     const KvarnReadView* view, unsigned prefix) {
  const SelectedRows<Bits> map{q,
                               k,
                               v,
                               mask,
                               pages,
                               start,
                               out,
                               partials,
                               words,
                               heads,
                               kv_heads,
                               d,
                               ratio,
                               prefix,
                               partials ? std::max(1u, splits) : 1,
                               view ? *view : KvarnReadView{}};
  if (d == 256)
    attention::LaunchPerQuery<256>(map, n, heads, map.splits, stream);
  else
    attention::LaunchPerQuery<0>(map, n, heads, map.splits, stream, d);
  if (map.splits > 1)
    LaunchMerge<0>(SelectedPartials{partials, out, heads, d, map.splits}, n,
                   heads, map.splits, stream, d);
}

template<int Bits>
PerQueryLaunch QueryForShape(unsigned shape) {
  constexpr auto table = []<std::size_t... I>(std::index_sequence<I...>) {
    return std::array<PerQueryLaunch, sizeof...(I)>{LaunchPerQuery<I, Bits>...};
  }(std::make_index_sequence<kPerQueryClasses>{});
  return table.at(shape);
}
}  // namespace

static int ReadBits(const KvarnReadView* view) {
  if (view && !SupportedKvarnBits(view->bits))
    throw std::invalid_argument("KVarN bits must be 4, 6 or 8");
  return view ? view->bits : 0;
}

PerQueryLaunch ResolvePerQuery(unsigned shape, int bits, std::uint32_t heads,
                               std::uint32_t kv_heads, std::uint32_t d) {
  if (!heads || !kv_heads || heads % kv_heads || !d ||
      (bits && !KvarnSupportsHeadDim(d)))
    throw std::invalid_argument("invalid grouped attention head geometry");
  const bool tiled = TiledPerQueryShape(heads, kv_heads, d);
  auto entry = [&]<int Bits>() -> PerQueryLaunch {
    return tiled ? QueryForShape<Bits>(shape) : RunSelectedRows<Bits>;
  };
  if (!bits)
    return entry.template operator()<0>();
  PerQueryLaunch launch{};
  DispatchKvarnBits(
      bits, [&]<int Bits>() { launch = entry.template operator()<Bits>(); });
  return launch;
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists, std::uint32_t* counts,
               std::uint32_t list_capacity, const std::uint32_t* kv_blocks,
               const KvarnReadView* kvarn, std::uint32_t dense_prefix) {
  if (!n_tokens)
    return;
  if (!ratio)
    throw std::invalid_argument("selection block width must be positive");
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  const auto shape =
      PerQueryClass(n_tokens <= 2, mask && lists && counts && list_capacity,
                    z > 1);
  ResolvePerQuery(shape, ReadBits(kvarn), heads, kv_heads, d)(
      q, k_cache, v_cache, mask, mask_words, out, partials, z, n_tokens,
      start_pos, heads, kv_heads, d, ratio, stream, lists, counts,
      list_capacity, kv_blocks, kvarn, dense_prefix);
}

void GatheredAttention(std::span<const GatheredQueries> items,
                       std::uint32_t mask_words, float* partials,
                       std::uint32_t splits, std::uint32_t* lists,
                       std::uint32_t* counts, std::uint32_t list_capacity,
                       std::uint32_t heads, std::uint32_t kv_heads,
                       std::uint32_t d, std::uint32_t ratio, int kvarn_bits,
                       std::uint32_t dense_prefix, hipStream_t stream) {
  if (!GatheredAttentionShape(heads, kv_heads, d, ratio, splits) ||
      !partials || (kvarn_bits && !SupportedKvarnBits(kvarn_bits)))
    throw std::invalid_argument("unsupported gathered attention");
  std::size_t scratch = 0;  // gathered row of the next launch's row 0
  for (std::size_t begin = 0; begin < items.size();) {
    const unsigned shape = items[begin].shape;
    const bool compact = (shape & 2) != 0;
    if (shape >= kPerQueryClasses || !(shape & 4) ||
        (compact && (!lists || !counts || !list_capacity)))
      throw std::invalid_argument("unsupported gathered attention shape");
    GatheredLaunch launch{};
    std::uint32_t rows = 0;
    for (; begin < items.size() && items[begin].shape == shape &&
           launch.count < kGatheredQueryItems;
         ++begin) {
      if (!items[begin].rows)
        continue;
      launch.item[launch.count] = items[begin];
      launch.row[launch.count++] = rows;
      rows += items[begin].rows;
    }
    if (!rows)
      continue;
    float* part = partials + scratch * heads * splits * (std::size_t{d} + 2);
    std::uint32_t* list = compact ? lists + scratch * list_capacity : nullptr;
    std::uint32_t* count = compact ? counts + scratch : nullptr;
    if (compact)
      hipLaunchKernelGGL(GatheredCompactKernel, dim3(rows), dim3(kThreads), 0,
                         stream, launch, mask_words, ratio, list, count,
                         list_capacity);
    const auto attend = [&]<int Bits>() {
      // The session's own launch groups its heads by its row count
      // (LaunchPerQuery); the shape carries that choice.
      const auto run = [&]<std::uint32_t Group>() {
        hipLaunchKernelGGL((GatheredAttentionKernel<Group, Bits>),
                           dim3(heads / Group, rows, splits), dim3(kThreads), 0,
                           stream, launch, mask_words, part, heads, kv_heads, d,
                           ratio, list, count, compact ? list_capacity : 0,
                           dense_prefix);
      };
      if (shape & 1)
        run.template operator()<2>();
      else
        run.template operator()<4>();
    };
    if (!kvarn_bits)
      attend.template operator()<0>();
    else
      DispatchKvarnBits(
          kvarn_bits, [&]<int Bits>() { attend.template operator()<Bits>(); });
    LaunchMerge<256>(GatheredPartials{launch, part, heads, d, splits}, rows,
                     heads, splits, stream);
    scratch += rows;
  }
}

WmmaLaunch ResolveWmmaAttention(WmmaPrefill profile, bool masked,
                                int kvarn_bits) {
  if (profile != WmmaPrefill::kNone && !masked && !kvarn_bits)
    return
        [](const float* q, const float* gate, const __half* k, const __half* v,
           const unsigned*, unsigned, float* out, unsigned rows, unsigned pos,
           unsigned heads, unsigned kv_heads, unsigned, unsigned,
           hipStream_t stream, bool last_only, const unsigned* pages,
           const KvarnReadView*, unsigned gate_stride) {
          return LaunchDenseRows(
              q, gate, gate_stride, k, v, {pages, 0}, out, pos, rows, heads,
              kv_heads, last_only && rows ? (rows - 1) / 16 * 16 : 0, stream);
        };
  switch (profile) {
    case WmmaPrefill::kGroup12:
      return wmma_attention::Resolve<12>(masked, kvarn_bits);
    case WmmaPrefill::kGroup8:
      return wmma_attention::Resolve<8>(masked, kvarn_bits);
    case WmmaPrefill::kGroup4:
      return wmma_attention::Resolve<4>(masked, kvarn_bits);
    case WmmaPrefill::kNone:
      return nullptr;
  }
  return nullptr;
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only, const std::uint32_t* kv_blocks,
                         const KvarnReadView* kvarn,
                         std::uint32_t gate_stride) {
  const auto run =
      ResolveWmmaAttention(WmmaPrefillKernel(heads, kv_heads, d),
                           mask != nullptr, ReadBits(kvarn));
  return run && run(q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
                    start_pos, heads, kv_heads, d, ratio, stream, last_only,
                    kv_blocks, kvarn, gate_stride);
}

// Loaded at executor creation (code_objects.hpp).
hipError_t PrepareSelected() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
      &attributes, reinterpret_cast<const void*>(CompactSelectionKernel));
}

}  // namespace gufo::hip::attention
