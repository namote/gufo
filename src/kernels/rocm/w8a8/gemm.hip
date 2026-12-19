#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/packed_gemm.hpp"
#include "src/kernels/rocm/w8a8/q8_gemm.hpp"

namespace gufo::hip::w8a8 {
namespace {
template<int Rows, int Tokens, int KBlocks, int WaveRows, class Output>
void Blocked(const void* w, const void* x, Output* out, std::size_t tokens,
             std::size_t m, std::size_t k, hipStream_t stream,
             float scale = 1.0F) {
  const auto launch = BlockedLaunch<Rows, Tokens>::For(tokens, m, k);
  W8A8BlockedWmmaGEMMKernel<Rows, Tokens, KBlocks, WaveRows, 8 / WaveRows,
                            false, false, std::is_same_v<Output, __half>>
      <<<launch.grid, 256, 0, stream>>>(launch.raster, w, x, out, tokens, m, k,
                                        nullptr, nullptr, scale);
}

// A wave64 launch leaves a tail of at most 16 tokens past its last whole
// 128-token tile to the blocked kernel. Blocked instances cover ragged
// token counts themselves. Neither takes the K-split kernel (SplitQ8Gemm),
// which sums a token's K32 blocks in another order: its bits would then
// depend on where its pass ends (prefill chunks, cache-hit suffixes).
std::size_t FullTiles(std::size_t tokens) {
  const auto tail = tokens % 128;
  return tokens > 128 && tail <= 16 ? tokens - tail : tokens;
}
template<class Output>
void BlockedTail(const void* w, const void* x, Output* out, std::size_t first,
                 std::size_t tokens, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  if (tokens == first)
    return;
  Blocked<128, 128, 2, 4>(w, Q8ActTile(x, k / 32, first / 16, 0),
                          out + first * m, tokens - first, m, k, stream);
}
}  // namespace

bool Gemm(const void* w, const void* x, float* out, std::size_t tokens,
          std::size_t m, std::size_t k, hipStream_t stream) {
  if (!w || !x || !out || !tokens || !m || !k || k % 32 != 0)
    return false;
  const auto tile = SelectTile(tokens, m, k);
  switch (tile) {
    case Tile::kWave64Rows:
    case Tile::kWave64Square: {
      const auto full = FullTiles(tokens);
      GemmWave64(tile, w, x, out, full, m, k, stream);
      BlockedTail(w, x, out, full, tokens, m, k, stream);
      return true;
    }
    case Tile::kMedium:
      Blocked<128, 64, 4, 4>(w, x, out, tokens, m, k, stream);
      return true;
    case Tile::kNarrow:
      Blocked<64, 128, 4, 2>(w, x, out, tokens, m, k, stream);
      return true;
    case Tile::kWide:
      Blocked<128, 128, 2, 4>(w, x, out, tokens, m, k, stream);
      return true;
  }
  return true;
}

bool SiluHalfGemm(const void* w, const void* x, __half* out, std::size_t tokens,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  float scale) {
  if (tokens < 96 || !w || !x || !out || !SiluHalfShape(m, k))
    return false;
  if (tokens <= 1024)
    Blocked<32, 128, 8, 1>(w, x, out, tokens, m, k, stream, scale);
  else
    Blocked<64, 128, 4, 2>(w, x, out, tokens, m, k, stream, scale);
  return true;
}
void SwiGluTiledGemm(const void* up, const void* x, const float* gate,
                     void* output, std::size_t tokens, std::size_t m,
                     std::size_t k, hipStream_t stream) {
  const auto launch = BlockedLaunch<128, 128>::For(tokens, m, k);
  W8A8BlockedWmmaGEMMKernel<128, 128, 2, 4, 2, true, true>
      <<<launch.grid, 256, 0, stream>>>(launch.raster, up, x, nullptr, tokens,
                                        m, k, gate, output);
  LaunchZeroQ8ActTail<true>(output, tokens, m, stream);
}
bool PackedGemm(const void* weights, const void* gate, const void* x,
                float* out, unsigned tokens, unsigned rows, unsigned k,
                std::size_t stride, hipStream_t stream, PackedOrder order,
                void* packed_output, unsigned padded, float scale) {
  if (!weights || !x || !out || !rows || !tokens || !k || k % 32 ||
      stride < k / 32 ||
      (packed_output &&
       (!SiluQ8Shape(rows, k) || padded < rows || padded % 32)))
    return false;
  const PackedInput input{static_cast<const Q8_1Block*>(x), stride};
  if (order == PackedOrder::kAutomatic && !gate && !packed_output &&
      tokens >= 9 && rows >= 16) {
    const Projection<float> matrix{weights, out, rows, rows, k / 32};
    // Small row counts need 8 waves/block to saturate CUs, and short K (<=
    // 3072) benefits from 8-way K-splitting. Medium/large M with long K (>
    // 3072) saturates with 4 waves/block and halves LDS reduction overhead.
    const bool eight_waves = (rows + 15) / 16 < 64 || k <= 3072;
    if (tokens > 16) {
      if (eight_waves)
        SplitQ8Gemm<8, Projection<float>, PackedInput, 2>
            <<<dim3((rows + 15) / 16, (tokens + 31) / 32), 256, 0, stream>>>(
                matrix, input, tokens, k);
      else
        SplitQ8Gemm<4, Projection<float>, PackedInput, 2>
            <<<dim3((rows + 15) / 16, (tokens + 31) / 32), 128, 0, stream>>>(
                matrix, input, tokens, k);
    } else if (eight_waves) {
      SplitQ8Gemm<8>
          <<<dim3((rows + 15) / 16, (tokens + 15) / 16), 256, 0, stream>>>(
              matrix, input, tokens, k);
    } else {
      SplitQ8Gemm<4>
          <<<dim3((rows + 15) / 16, (tokens + 15) / 16), 128, 0, stream>>>(
              matrix, input, tokens, k);
    }
  } else {
    const auto launch = [&]<PackedOutput Op>() {
      const PackedProjection<Op> projection{
          static_cast<const Q8_0Block*>(weights),
          static_cast<const Q8_0Block*>(gate),
          input,
          out,
          packed_output,
          rows,
          padded,
          scale};
      if constexpr (Op != PackedOutput::kSiluQ8)
        if (tokens > 4) {
          gemm::LaunchRowMap<8>(projection, tokens, rows, k / 32, stream);
          return;
        }
      gemm::LaunchRowMap(projection, tokens, rows, k / 32, stream);
    };
    if (packed_output)
      launch.template operator()<PackedOutput::kSiluQ8>();
    else if (gate)
      launch.template operator()<PackedOutput::kSwiGlu>();
    else
      launch.template operator()<PackedOutput::kPlain>();
  }
  return hipGetLastError() == hipSuccess;
}

hipError_t PreparePacked() {
  using Plain = PackedProjection<PackedOutput::kPlain>;
  using Silu = PackedProjection<PackedOutput::kSiluQ8>;
  hipFuncAttributes attr{};
  for (const void* kernel :
       {reinterpret_cast<const void*>(gemm::RowGemm<1, Plain>),
        reinterpret_cast<const void*>(gemm::RowGemm<1, Silu>),
        reinterpret_cast<const void*>(gemm::RowGemm<4, Silu>)}) {
    const auto status = hipFuncGetAttributes(&attr, kernel);
    if (status != hipSuccess)
      return status;
  }
  return hipSuccess;
}
}  // namespace gufo::hip::w8a8
