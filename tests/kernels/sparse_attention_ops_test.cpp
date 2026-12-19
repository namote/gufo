// The shared attention kernels (src/kernels/rocm/attention) at NemoChonk's
// sparse MQA geometry (16 query heads x 256, one KV head, scale 1/16, no
// rotary, no gate; per-token indexer of 4 heads x 128 with head weights,
// LayerNorm keys, top 2048) and at Qwen4's block selection (ratio 4,
// unweighted, 512 blocks), against the scalar definition oracle
// (sparse_attention_reference.hpp):
// - LayerNorm key rows stored per token (ratio 1, no ring, paged rows);
// - weighted per-token selection, including exact tie order, packed (4 x 128)
//   and general head geometry;
// - selected per-query attention over explicit selections, through index
//   lists, the mask walk and dense rows, with and without split partials;
// - dense causal WMMA prefill and the masked tile over token selection;
// - the ungated, rotary-free (RMS-normed) attention preparation.
// Contexts 1, 7, 2048, 2049 and 5000 positions with ragged query rows 1, 8,
// 9 and 33.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/kernels/rocm/attention/selected.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "tests/kernels/sparse_attention_reference.hpp"

namespace {
namespace a = gufo::hip::attention;
using namespace gufo::tests::sparse_attention;

void CheckHip(hipError_t error, const std::string& what) {
  if (error != hipSuccess)
    throw std::runtime_error(what + ": " + hipGetErrorString(error));
}

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(std::max<std::size_t>(count, 1)) {
    CheckHip(hipMalloc(&data_, count_ * sizeof(T)), "hipMalloc");
    CheckHip(hipMemset(data_, 0, count_ * sizeof(T)), "hipMemset");
  }
  explicit Buffer(std::span<const T> host) : Buffer(host.size()) { Put(host); }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return static_cast<T*>(data_); }
  void Put(std::span<const T> host) {
    if (host.size() > count_)
      throw std::runtime_error("upload exceeds buffer");
    CheckHip(
        hipMemcpy(data_, host.data(), host.size_bytes(), hipMemcpyHostToDevice),
        "upload");
  }
  std::vector<T> Get(std::size_t count) const {
    std::vector<T> host(count);
    CheckHip(hipDeviceSynchronize(), "synchronize");
    CheckHip(
        hipMemcpy(host.data(), data_, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return host;
  }

private:
  void* data_{nullptr};
  std::size_t count_;
};

std::vector<float> Random(std::size_t n, std::uint32_t seed, float lo = -1.F,
                          float hi = 1.F) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out)
    v = dist(rng);
  return out;
}

std::vector<__half> Half(std::span<const float> x) {
  std::vector<__half> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = __float2half(x[i]);
  return out;
}
std::vector<float> Widen(std::span<const __half> x) {
  std::vector<float> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = __half2float(x[i]);
  return out;
}

/// A shuffled block table covering `tokens` positions and the physical rows
/// of one layer (`rows_per_block` rows a block).
std::vector<std::uint32_t> Pages(std::uint32_t tokens) {
  const std::uint32_t blocks =
      (tokens + gufo::hip::kKvBlockTokens - 1) / gufo::hip::kKvBlockTokens;
  std::vector<std::uint32_t> pages(blocks);
  for (std::uint32_t b = 0; b < blocks; ++b)
    pages[b] = (b * 7 + 3) % blocks;
  // A permutation when gcd(7, blocks) == 1; otherwise fall back to identity.
  std::vector<std::uint32_t> seen(pages);
  std::sort(seen.begin(), seen.end());
  if (std::adjacent_find(seen.begin(), seen.end()) != seen.end())
    for (std::uint32_t b = 0; b < blocks; ++b)
      pages[b] = b;
  return pages;
}
std::size_t Physical(std::span<const std::uint32_t> pages, std::uint32_t pos) {
  if (pages.empty())
    return pos;
  constexpr auto kBlock = gufo::hip::kKvBlockTokens;
  return std::size_t{pages[pos / kBlock]} * kBlock + pos % kBlock;
}

constexpr std::uint32_t kContexts[]{1, 7, 2048, 2049, 5000};
constexpr std::uint32_t kRows[]{1, 8, 9, 33};

// --- indexer keys: LayerNorm per token, stored as produced ---

void CheckTokenKeys() {
  constexpr std::uint32_t dim = 128, start = 250, n = 33;
  const auto raw = Random(std::size_t{n} * dim, 11, -3.F, 3.F),
             gamma = Random(dim, 12, 0.5F, 1.5F), beta = Random(dim, 13);
  const auto pages = Pages(start + n);
  const std::size_t rows = pages.size() * gufo::hip::kKvBlockTokens;
  Buffer<float> d_raw(raw), d_gamma(gamma), d_beta(beta);
  Buffer<__half> d_keys(rows * dim);
  Buffer<std::uint32_t> d_start(std::vector<std::uint32_t>{start}),
      d_pages(pages);
  a::PoolIndexerBlocks(d_raw.get(), d_gamma.get(), d_keys.get(), d_start.get(),
                       d_start.get(), n, n, 1, dim, 0, 0.F, 1e-6F, 0, nullptr,
                       nullptr, {}, d_pages.get(), d_beta.get());
  CheckHip(hipGetLastError(), "PoolIndexerBlocks");
  const auto got = Widen(d_keys.Get(rows * dim));
  double worst = 0;
  for (std::uint32_t t = 0; t < n; ++t) {
    const auto want =
        LayerNorm(std::span(raw).subspan(t * dim, dim), gamma, beta, 1e-6);
    const std::size_t row = Physical(pages, start + t);
    for (std::uint32_t i = 0; i < dim; ++i)
      worst = std::max(worst, std::abs(double(got[row * dim + i]) - want[i]) /
                                  (1.0 + std::abs(want[i])));
  }
  Require(worst <= 2e-3, "LayerNorm key rows within F16 rounding, worst " +
                             std::to_string(worst));
  bool refused = false;
  try {
    a::PoolIndexerBlocks(d_raw.get(), d_gamma.get(), d_keys.get(),
                         d_start.get(), d_start.get(), n, n, 4, dim, 0, 0.F,
                         1e-6F, 0, nullptr);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "pooled keys without a ring need ratio 1");
}

// --- selection ---

struct Selection {
  std::uint32_t heads, dim, ratio, budget;
  bool weighted, paged;
};

/// Selects for the rows [context - rows, context) and compares each row's
/// mask with the oracle; `keys` holds every position's (block's) key row.
void CheckSelection(const Selection& s, std::uint32_t context,
                    std::uint32_t rows, std::span<const float> keys,
                    std::uint32_t seed, bool exact = false) {
  const std::uint32_t start = context - rows;
  const std::uint32_t blocks = context / s.ratio;
  const std::uint32_t max_blocks = std::max(32U, (blocks + 31) / 32 * 32);
  const std::uint32_t words = max_blocks / 32;
  const auto q = Random(std::size_t{rows} * s.heads * s.dim, seed),
             w = Random(std::size_t{rows} * s.heads, seed + 1, -1.F, 1.F);
  const auto pages = s.paged
                         ? Pages(blocks * s.ratio + gufo::hip::kKvBlockTokens)
                         : std::vector<std::uint32_t>{};
  const std::uint32_t rows_per_block = gufo::hip::kKvBlockTokens / s.ratio;
  const std::size_t key_rows =
      s.paged ? pages.size() * rows_per_block : std::max(blocks, 1U);
  std::vector<__half> stored(key_rows * s.dim, __float2half(0.F));
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::size_t row =
        s.paged ? std::size_t{pages[b / rows_per_block]} * rows_per_block +
                      b % rows_per_block
                : b;
    for (std::uint32_t i = 0; i < s.dim; ++i)
      stored[row * s.dim + i] = __float2half(keys[std::size_t{b} * s.dim + i]);
  }
  Buffer<float> d_q(q), d_w(w), d_scores(std::size_t{rows} * max_blocks);
  Buffer<__half> d_keys(stored);
  Buffer<std::uint32_t> d_mask(std::size_t{rows} * words),
      d_start(std::vector<std::uint32_t>{start}), d_pages(pages);
  a::SelectBlocks(d_q.get(), d_keys.get(), d_mask.get(), d_scores.get(), rows,
                  d_start.get(), 0, s.heads, s.dim, s.ratio, s.budget, words,
                  max_blocks, nullptr, 0, s.paged ? d_pages.get() : nullptr,
                  s.weighted ? d_w.get() : nullptr);
  CheckHip(hipGetLastError(), "SelectBlocks");
  const auto mask = d_mask.Get(std::size_t{rows} * words);
  const std::string tag = " (context " + std::to_string(context) + ", rows " +
                          std::to_string(rows) + ", ratio " +
                          std::to_string(s.ratio) + ")";
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::uint32_t complete = (start + t + 1) / s.ratio;
    std::vector<double> scores(complete);
    for (std::uint32_t b = 0; b < complete; ++b) {
      const float* k = keys.data() + std::size_t{b} * s.dim;
      std::vector<float> rounded(s.dim);
      for (std::uint32_t i = 0; i < s.dim; ++i)
        rounded[i] = __half2float(__float2half(k[i]));
      scores[b] = IndexScore(q.data() + std::size_t{t} * s.heads * s.dim,
                             s.weighted ? w.data() + t * s.heads : nullptr,
                             rounded.data(), s.heads, s.dim);
    }
    const auto want = TopK(scores, s.budget);
    std::vector<std::uint32_t> got;
    for (std::uint32_t b = 0; b < complete; ++b)
      if (mask[std::size_t{t} * words + b / 32] >> (b % 32) & 1U)
        got.push_back(b);
    if (exact)
      Require(got == want, "selection ties keep the lower position" + tag);
    else
      Require(SelectionAgrees(scores, want, got, 1e-5),
              "selection row " + std::to_string(t) + tag);
  }
}

void CheckTokenSelection() {
  for (const bool packed : {true, false}) {
    const Selection s{packed ? 4U : 3U, packed ? 128U : 64U, 1, 2048, true,
                      !packed};
    const auto keys = Random(std::size_t{5000} * s.dim, packed ? 21 : 22);
    for (std::uint32_t context : kContexts)
      for (std::uint32_t rows : kRows)
        if (rows <= context)
          CheckSelection(s, context, rows, keys, context * 7 + rows);
  }
  // Every key equal: all scores tie, the lowest 2048 positions win.
  const Selection s{4, 128, 1, 2048, true, false};
  const auto one = Random(128, 23);
  std::vector<float> keys;
  for (std::uint32_t i = 0; i < 5000; ++i)
    keys.insert(keys.end(), one.begin(), one.end());
  CheckSelection(s, 5000, 9, keys, 24, true);
}

// Qwen4's pooled blocks: ratio 4, budget 512, unweighted ReLU sums.
void CheckBlockSelection() {
  const Selection s{4, 128, 4, 512, false, true};
  const auto keys = Random(std::size_t{5000 / 4} * s.dim, 25);
  for (std::uint32_t context : {2049U, 2051U, 5000U})
    for (std::uint32_t rows : {1U, 9U, 33U})
      CheckSelection(s, context, rows, keys, context + rows);
}

// --- selected attention ---

struct Geometry {
  std::uint32_t heads, kv_heads, ratio, budget;
};

/// Attention of rows [context - rows, context) over a random selection of
/// `budget` blocks per row (every block when they fit), against the oracle.
void CheckSelected(const Geometry& g, std::uint32_t context, std::uint32_t rows,
                   bool paged, std::uint32_t seed) {
  constexpr std::uint32_t d = 256;
  const Heads heads{g.heads, g.kv_heads, d, 1.0 / 16.0};
  const std::uint32_t start = context - rows;
  const std::size_t kv_row = std::size_t{g.kv_heads} * d;
  const auto pages = paged ? Pages(context) : std::vector<std::uint32_t>{};
  const std::size_t cache_rows =
      paged ? pages.size() * gufo::hip::kKvBlockTokens : context;
  const auto k = Random(std::size_t{context} * kv_row, seed),
             v = Random(std::size_t{context} * kv_row, seed + 1),
             q = Random(std::size_t{rows} * g.heads * d, seed + 2, -4.F, 4.F);
  // Logical rows rounded to F16, as the cache stores them.
  const auto kh = Widen(Half(k)), vh = Widen(Half(v));
  std::vector<__half> kc(cache_rows * kv_row), vc(cache_rows * kv_row);
  for (std::uint32_t p = 0; p < context; ++p)
    for (std::size_t i = 0; i < kv_row; ++i) {
      kc[Physical(pages, p) * kv_row + i] = __float2half(k[p * kv_row + i]);
      vc[Physical(pages, p) * kv_row + i] = __float2half(v[p * kv_row + i]);
    }
  const std::uint32_t words = std::max(1U, (context / g.ratio + 31) / 32);
  std::vector<std::uint32_t> mask(std::size_t{rows} * words);
  std::vector<std::vector<std::uint32_t>> visible(rows);
  std::mt19937 rng(seed + 3);
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::uint32_t complete = (start + t + 1) / g.ratio;
    std::vector<std::uint32_t> chosen(complete);
    for (std::uint32_t b = 0; b < complete; ++b)
      chosen[b] = b;
    if (complete > g.budget) {
      std::shuffle(chosen.begin(), chosen.end(), rng);
      chosen.resize(g.budget);
      std::sort(chosen.begin(), chosen.end());
    }
    for (std::uint32_t b : chosen)
      mask[std::size_t{t} * words + b / 32] |= 1U << (b % 32);
    visible[t] = Positions(chosen, start + t, g.ratio);
  }
  Buffer<float> d_q(q), d_out(std::size_t{rows} * g.heads * d),
      d_partials(std::size_t{rows} * g.heads * 4 * (d + 2));
  Buffer<__half> d_k(kc), d_v(vc);
  Buffer<std::uint32_t> d_mask(mask),
      d_start(std::vector<std::uint32_t>{start}), d_pages(pages),
      d_lists(std::size_t{rows} * g.budget), d_counts(rows);
  const std::string tag =
      " (heads " + std::to_string(g.heads) + "/" + std::to_string(g.kv_heads) +
      ", ratio " + std::to_string(g.ratio) + ", context " +
      std::to_string(context) + ", rows " + std::to_string(rows) + ")";
  const auto compare = [&](bool dense, const std::string& what) {
    const auto got = d_out.Get(std::size_t{rows} * g.heads * d);
    std::vector<float> want(std::size_t{g.heads} * d);
    double worst = 0;
    for (std::uint32_t t = 0; t < rows; ++t) {
      std::vector<std::uint32_t> all(start + t + 1);
      for (std::uint32_t p = 0; p <= start + t; ++p)
        all[p] = p;
      Attend(heads, q.data() + std::size_t{t} * g.heads * d, kh.data(),
             vh.data(), dense ? all : visible[t], want.data());
      for (std::size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst,
                         std::abs(double(got[t * want.size() + i]) - want[i]));
    }
    Require(worst <= 1e-4, what + tag + ", worst " + std::to_string(worst));
  };
  const auto* table = paged ? d_pages.get() : nullptr;
  for (const std::uint32_t splits : {1U, 4U}) {
    float* partials = splits > 1 ? d_partials.get() : nullptr;
    a::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), words,
                 d_out.get(), partials, splits, rows, d_start.get(), g.heads,
                 g.kv_heads, d, g.ratio, nullptr, d_lists.get(), d_counts.get(),
                 g.budget, table);
    CheckHip(hipGetLastError(), "Attention lists");
    compare(false, "selected attention through index lists");
    a::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), words,
                 d_out.get(), partials, splits, rows, d_start.get(), g.heads,
                 g.kv_heads, d, g.ratio, nullptr, nullptr, nullptr, 0, table);
    CheckHip(hipGetLastError(), "Attention mask walk");
    compare(false, "selected attention through the mask walk");
    a::Attention(d_q.get(), d_k.get(), d_v.get(), nullptr, 0, d_out.get(),
                 partials, splits, rows, d_start.get(), g.heads, g.kv_heads, d,
                 g.ratio, nullptr, nullptr, nullptr, 0, table);
    CheckHip(hipGetLastError(), "Attention dense");
    compare(true, "dense causal attention");
  }
}

void CheckSelectedAttention() {
  std::uint32_t seed = 100;
  for (std::uint32_t context : kContexts)
    for (std::uint32_t rows : kRows)
      if (rows <= context)
        CheckSelected({16, 1, 1, 2048}, context, rows, rows % 2 == 0,
                      seed += 7);
  for (std::uint32_t context : {2049U, 5000U})
    for (std::uint32_t rows : {1U, 9U}) {
      CheckSelected({16, 2, 4, 512}, context, rows, true, seed += 7);
      CheckSelected({32, 2, 4, 512}, context, rows, false, seed += 7);
    }
}

// A direct-ring pass straddling a group after wrap. Give the records
// known nonzero codes and factors and the FP16 rows unrelated values.
// Each query must pick the right representation, even inside one pass.
void CheckPackedTokens(int bits) {
  namespace h = gufo::hip;
  constexpr unsigned heads = 16, dim = 256, stride = heads * dim;
  constexpr unsigned start = 2557, rows = 10, words = 83;
  const Heads shape{heads, 1, dim, 1.0 / 16.0};
  const auto layout =
      h::KvarnRecord(bits, h::KvarnValueOrder::kTokenMajor, bits, dim);
  std::vector<__half> packed(20 * layout.bytes / 2);
  for (unsigned g = 1; g < 20; ++g) {
    auto* base = packed.data() + g * layout.bytes / 2;
    std::memset(base, 0xff, layout.k_scale);
    for (unsigned i = 0; i < dim; ++i) {
      base[layout.k_scale / 2 + i] = __float2half(1.F / 512);
      base[layout.k_zero / 2 + i] = __float2half((int(i % 15) - 7) / 16.F);
      base[layout.v_column / 2 + i] = __float2half((i % 8 + 1) / 8.F);
    }
    for (unsigned t = 0; t < 128; ++t) {
      base[layout.k_column / 2 + t] = __float2half((t % 7 + 1) / 8.F);
      base[layout.v_scale / 2 + t] = __float2half(1.F / 512);
      base[layout.v_zero / 2 + t] = __float2half((int((t + g) % 13) - 6) / 8.F);
    }
  }
  const auto k = Half(Random(2432 * dim, 47)), v = Half(Random(2432 * dim, 48));
  const auto q = Random(rows * stride, 49);
  Buffer<__half> dk(k), dv(v), records(packed);
  Buffer<float> dq(q), out(q.size());
  const a::KvarnReadView view{
      .k_fp16 = dk.get(),
      .v_fp16 = dv.get(),
      .records = reinterpret_cast<const std::uint8_t*>(records.get()),
      .kv_heads = 1,
      .bits = bits};
  std::vector<float> keys((start + rows) * dim), values(keys.size()),
      want(q.size());
  std::vector<std::uint32_t> masks(rows * words);
  for (unsigned t = 0; t < rows; ++t) {
    const auto query = start + t;
    std::vector<std::uint32_t> visible;
    // A union beyond the compact list followed by sparse, ragged lists.
    for (unsigned j = 0; j <= query; ++j) {
      if (t >= 3 && (j + 3 * t) % 41 && j != query)
        continue;
      visible.push_back(j);
      masks[t * words + j / 32] |= 1U << (j % 32);
      const auto row = j < 128 ? j : 128 + (j - 128) % 2304;
      for (unsigned i = 0; i < dim; ++i) {
        const auto n = j * dim + i;
        if (j < 128 || j / 128 == query / 128) {
          keys[n] = __half2float(k[row * dim + i]);
          values[n] = __half2float(v[row * dim + i]);
        } else {
          const float code = ((1 << bits) - 1) / 512.F;
          keys[n] = __half2float(__float2half(
              (code + (int(i % 15) - 7) / 16.F) * ((j % 128) % 7 + 1) / 8.F));
          values[n] = __half2float(
              __float2half((code + (int((j % 128 + j / 128) % 13) - 6) / 8.F) *
                           (i % 8 + 1) / 8.F));
        }
      }
    }
    Attend(shape, q.data() + t * stride, keys.data(), values.data(), visible,
           want.data() + t * stride);
  }
  Buffer<std::uint32_t> mask(masks), pos(std::span(&start, 1));
  const auto compare = [&](const char* label) {
    const auto got = out.Get(want.size());
    double worst = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      Require(std::isfinite(got[i]), "nonfinite packed context");
      worst = std::max(worst, std::abs(double(got[i]) - want[i]));
    }
    Require(worst < 0.01, std::string(label) + " bits=" + std::to_string(bits) +
                              " max error=" + std::to_string(worst));
  };
  for (const auto first : {0U, 3U}) {
    Require(a::WmmaCausalAttention(
                dq.get() + first * stride, nullptr, dk.get(), dv.get(),
                mask.get() + first * words, words, out.get() + first * stride,
                first ? rows - first : 3, start + first, heads, 1, dim, 1,
                nullptr, false, nullptr, &view),
            "packed token selection rejected");
  }
  compare("token-selected WMMA");
  CheckHip(hipMemset(out.get(), 0, q.size() * sizeof(float)), "clear context");
  a::Attention(dq.get(), dk.get(), dv.get(), mask.get(), words, out.get(),
               nullptr, 1, rows, pos.get(), heads, 1, dim, 1, nullptr, nullptr,
               nullptr, 0, nullptr, &view);
  compare("token-selected per query");
}

// --- WMMA prefill ---

void CheckWmmaPrefill() {
  constexpr std::uint32_t heads = 16, d = 256;
  const Heads g{heads, 1, d, 1.0 / 16.0};
  for (const auto [context, rows] :
       {std::pair{7U, 7U}, std::pair{2048U, 2048U}, std::pair{2049U, 33U},
        std::pair{5000U, 9U}}) {
    const std::uint32_t start = context - rows;
    const auto k = Random(std::size_t{context} * d, context),
               v = Random(std::size_t{context} * d, context + 1),
               q = Random(std::size_t{rows} * heads * d, context + 2);
    const auto kh = Widen(Half(k)), vh = Widen(Half(v));
    Buffer<float> d_q(q), d_out(std::size_t{rows} * heads * d);
    Buffer<__half> d_k(Half(k)), d_v(Half(v));
    Require(a::WmmaCausalAttention(d_q.get(), nullptr, d_k.get(), d_v.get(),
                                   nullptr, 0, d_out.get(), rows, start, heads,
                                   1, d, 1, nullptr),
            "dense WMMA accepts MQA 16 x 256 at ratio 1");
    CheckHip(hipGetLastError(), "WmmaCausalAttention");
    const auto got = d_out.Get(std::size_t{rows} * heads * d);
    std::vector<float> want(std::size_t{heads} * d);
    double worst = 0;
    // Sampled rows keep the oracle's cost bounded at 2048 rows.
    for (std::uint32_t t = 0; t < rows; t += t + 37 < rows ? 37 : 1) {
      std::vector<std::uint32_t> all(start + t + 1);
      for (std::uint32_t p = 0; p <= start + t; ++p)
        all[p] = p;
      Attend(g, q.data() + std::size_t{t} * heads * d, kh.data(), vh.data(),
             all, want.data());
      for (std::size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst,
                         std::abs(double(got[t * want.size() + i]) - want[i]));
    }
    Require(worst <= 1e-2, "dense WMMA prefill, context " +
                               std::to_string(context) + ", worst " +
                               std::to_string(worst));
    // Token selection (ratio 1): a random `budget` of each row's causal
    // keys (all of them when they fit), with the query's own key left out
    // of some rows, against the oracle over the row's selected keys.
    for (const std::uint32_t budget : {64U, 2048U}) {
      const std::uint32_t words = (context + 31) / 32 + 1;  // strided wider
      std::vector<std::uint32_t> mask(std::size_t{rows} * words);
      std::vector<std::vector<std::uint32_t>> visible(rows);
      std::mt19937 rng(context + budget);
      for (std::uint32_t t = 0; t < rows; ++t) {
        const std::uint32_t keys = start + t + 1;
        std::vector<std::uint32_t> chosen(keys);
        for (std::uint32_t p = 0; p < keys; ++p)
          chosen[p] = p;
        if (keys > budget) {
          std::shuffle(chosen.begin(), chosen.end(), rng);
          chosen.resize(budget);
          std::sort(chosen.begin(), chosen.end());
        }
        for (std::uint32_t p : chosen)
          mask[std::size_t{t} * words + p / 32] |= 1U << (p % 32);
        visible[t] = chosen;
      }
      Buffer<std::uint32_t> d_mask(mask);
      Require(a::WmmaCausalAttention(d_q.get(), nullptr, d_k.get(), d_v.get(),
                                     d_mask.get(), words, d_out.get(), rows,
                                     start, heads, 1, d, 1, nullptr),
              "the masked WMMA tile accepts token selection");
      CheckHip(hipGetLastError(), "masked WmmaCausalAttention");
      const auto sparse = d_out.Get(std::size_t{rows} * heads * d);
      double sparse_worst = 0;
      for (std::uint32_t t = 0; t < rows; t += t + 37 < rows ? 37 : 1) {
        Attend(g, q.data() + std::size_t{t} * heads * d, kh.data(), vh.data(),
               visible[t], want.data());
        for (std::size_t i = 0; i < want.size(); ++i)
          sparse_worst =
              std::max(sparse_worst,
                       std::abs(double(sparse[t * want.size() + i]) - want[i]));
      }
      Require(sparse_worst <= 1e-2, "token-selected WMMA prefill, context " +
                                        std::to_string(context) + ", budget " +
                                        std::to_string(budget) + ", worst " +
                                        std::to_string(sparse_worst));
    }
  }
}

// --- preparation without gate or rotary ---

void CheckUngatedPrep() {
  constexpr std::uint32_t heads = 16, kv_heads = 1, d = 256, n = 9, start = 5;
  constexpr std::uint32_t stride = (heads + 2 * kv_heads) * d;
  const auto rows = Random(std::size_t{n} * stride, 31, -2.F, 2.F),
             qg = Random(d, 32, 0.5F, 1.5F), kg = Random(d, 33, 0.5F, 1.5F);
  Require(
      a::SupportsAttentionPrep(stride, heads, kv_heads, d, 0, false, false) &&
          !a::SupportsAttentionPrep(stride, heads, kv_heads, d, 0, false, true),
      "ungated rows are heads x d wide");
  Buffer<float> d_rows(rows), d_qg(qg), d_kg(kg),
      d_q(std::size_t{n} * heads * d);
  Buffer<__half> d_k(std::size_t{start + n} * d),
      d_v(std::size_t{start + n} * d);
  Buffer<std::uint32_t> d_start(std::vector<std::uint32_t>{start});
  Require(a::PrepareAttention(d_rows.get(), stride, d_qg.get(), d_kg.get(),
                              d_q.get(), nullptr, d_k.get(), d_v.get(), n,
                              heads, kv_heads, d, 0, d_start.get(), 0.F, 1e-6F,
                              nullptr, nullptr, true),
          "ungated, unrotated RMS-normed preparation");
  const auto q = d_q.Get(std::size_t{n} * heads * d);
  const auto k = Widen(d_k.Get(std::size_t{start + n} * d)),
             v = Widen(d_v.Get(std::size_t{start + n} * d));
  // Q in F32; K and V rounded once to F16.
  double worst_q = 0, worst_kv = 0;
  const auto rms = [](const float* x, const std::vector<float>& gamma,
                      std::uint32_t i) {
    double energy = 0;
    for (std::uint32_t j = 0; j < 256; ++j)
      energy += double(x[j]) * x[j];
    return x[i] / std::sqrt(energy / 256 + 1e-6) * gamma[i];
  };
  const auto relative = [](double got, double want) {
    return std::abs(got - want) / (1.0 + std::abs(want));
  };
  for (std::uint32_t t = 0; t < n; ++t) {
    const float* row = rows.data() + std::size_t{t} * stride;
    for (std::uint32_t h = 0; h < heads; ++h)
      for (std::uint32_t i = 0; i < d; ++i)
        worst_q = std::max(worst_q, relative(q[(t * heads + h) * d + i],
                                             rms(row + h * d, qg, i)));
    for (std::uint32_t i = 0; i < d; ++i) {
      worst_kv = std::max(worst_kv, relative(k[(start + t) * d + i],
                                             rms(row + heads * d, kg, i)));
      worst_kv = std::max(
          worst_kv, relative(v[(start + t) * d + i], row[(heads + 1) * d + i]));
    }
  }
  Require(worst_q <= 1e-5 && worst_kv <= 1e-3,
          "unrotated, ungated Q and K/V rows, worst " +
              std::to_string(worst_q) + " / " + std::to_string(worst_kv));
  Buffer<float> d_uq(std::size_t{n} * heads * d), d_uk(std::size_t{n} * d),
      d_uv(std::size_t{n} * d);
  a::UnpackQGate(d_rows.get(), stride, d_uq.get(), nullptr, d_uk.get(),
                 d_uv.get(), n, heads, d, d, nullptr);
  const auto uq = d_uq.Get(std::size_t{n} * heads * d),
             uk = d_uk.Get(std::size_t{n} * d);
  for (std::uint32_t t = 0; t < n; ++t) {
    const float* row = rows.data() + std::size_t{t} * stride;
    Require(std::equal(row, row + heads * d, uq.begin() + t * heads * d) &&
                std::equal(row + heads * d, row + (heads + 1) * d,
                           uk.begin() + t * d),
            "ungated unpack copies q and k");
  }
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    CheckTokenKeys();
    CheckTokenSelection();
    CheckBlockSelection();
    CheckSelectedAttention();
    CheckWmmaPrefill();
    for (int bits : {4, 6, 8})
      CheckPackedTokens(bits);
    CheckUngatedPrep();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "sparse attention ops: ok\n";
  return 0;
}
