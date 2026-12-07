#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/packed_gemm.hpp"
#include "src/kernels/rocm/w8a8/q8_gemm.hpp"

namespace gufo::hip::w8a8 {
namespace {
template<class Output>
struct SingleMatrix {
  Projection<Output> matrix;
  std::size_t blocks;
  __device__ auto operator()(unsigned tile) const {
    return matrix.Slice(tile, blocks);
  }
};

template<class Output>
void Split(const void* weights, const void* x, Output* out, std::size_t first,
           std::size_t tokens, std::size_t m, std::size_t k, hipStream_t stream,
           float scale = 1.0F) {
  const SingleMatrix<Output> matrix{
      {weights, out + first * m, unsigned(m), unsigned(m), scale}, k / 32};
  const TileInput<false> a{Q8ActTile(x, k / 32, first / 16, 0), nullptr,
                           k / 32};
  const dim3 grid((m + 15) / 16, (tokens + 15) / 16);
  SplitQ8Gemm<4><<<grid, 128, 0, stream>>>(matrix, a, tokens, k);
}

template<int Rows, int Tokens, int KBlocks, int WaveRows, class Output>
void Blocked(const void* w, const void* x, Output* out, std::size_t tokens,
             std::size_t m, std::size_t k, hipStream_t stream,
             float scale = 1.0F) {
  const dim3 grid((tokens + Tokens - 1) / Tokens, (m + Rows - 1) / Rows);
  W8A8BlockedWmmaGEMMKernel<Rows, Tokens, KBlocks, WaveRows, 8 / WaveRows,
                            false, false, std::is_same_v<Output, __half>>
      <<<grid, 256, 0, stream>>>(w, x, out, tokens, m, k, nullptr, nullptr,
                                 scale);
}

std::size_t FullTiles(std::size_t tokens) {
  const auto tail = tokens % 128;
  return tokens > 128 && tail <= 16 ? tokens - tail : tokens;
}
}  // namespace

bool Gemm(const void* w, const void* x, float* out, std::size_t tokens,
          std::size_t m, std::size_t k, hipStream_t stream) {
  if (!w || !x || !out || !tokens || !m || !k || k % 32 != 0)
    return false;
  const auto tile = SelectTile(tokens, m, k);
  const auto full = FullTiles(tokens);
  switch (tile) {
    case Tile::kWave64Rows:
    case Tile::kWave64Square:
      GemmWave64(tile, w, x, out, full, m, k, stream);
      break;
    case Tile::kShort:
      Split(w, x, out, 0, tokens, m, k, stream);
      return true;
    case Tile::kMedium:
      Blocked<128, 64, 4, 4>(w, x, out, tokens, m, k, stream);
      return true;
    case Tile::kNarrow:
      Blocked<64, 128, 4, 2>(w, x, out, full, m, k, stream);
      break;
    case Tile::kWide:
      Blocked<128, 128, 2, 4>(w, x, out, full, m, k, stream);
      break;
  }
  if (full < tokens)
    Split(w, x, out, full, tokens - full, m, k, stream);
  return true;
}

bool SiluHalfGemm(const void* w, const void* x, __half* out, std::size_t tokens,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  float scale) {
  if (tokens < 96 || !w || !x || !out || !SiluHalfShape(m, k))
    return false;
  const auto full = FullTiles(tokens);
  if (full <= 1024)
    Blocked<32, 128, 8, 1>(w, x, out, full, m, k, stream, scale);
  else
    Blocked<64, 128, 4, 2>(w, x, out, full, m, k, stream, scale);
  if (full < tokens)
    Split(w, x, out, full, tokens - full, m, k, stream, scale);
  return true;
}
void SwiGluTiledGemm(const void* up, const void* x, const float* gate,
                     void* output, std::size_t tokens, std::size_t m,
                     std::size_t k, hipStream_t stream) {
  const dim3 grid((tokens + 127) / 128, m / 128);
  W8A8BlockedWmmaGEMMKernel<128, 128, 2, 4, 2, true, true>
      <<<grid, 256, 0, stream>>>(up, x, nullptr, tokens, m, k, gate, output);
  LaunchZeroQ8ActTail<true>(output, tokens, m, stream);
}
bool PackedGemm(const void* weights, const void* gate, const void* x,
                float* out, unsigned tokens, unsigned rows, unsigned k,
                std::size_t stride, hipStream_t stream, void* packed_output,
                unsigned padded, float scale) {
  if (!weights || !x || !out || !rows || !tokens || !k || k % 32 ||
      stride < k / 32 ||
      (packed_output &&
       (!SiluQ8Shape(rows, k) || padded < rows || padded % 32)))
    return false;
  const PackedInput input{static_cast<const Q8_1Block*>(x), stride};
  if (!gate && !packed_output && tokens >= 9 && rows >= 16) {
    const SingleMatrix<float> matrix{{weights, out, rows, rows}, k / 32};
    SplitQ8Gemm<4>
        <<<dim3((rows + 15) / 16, (tokens + 15) / 16), 128, 0, stream>>>(
            matrix, input, tokens, k);
  } else {
    const auto launch = [&]<PackedOutput Op, unsigned Width>() {
      constexpr unsigned channels = kPackedChannels<Op>;
      PackedRows<Op, Width>
          <<<dim3(1 + (rows - 1) / channels, (tokens + Width - 1) / Width), 256,
             0, stream>>>(static_cast<const Q8_0Block*>(weights),
                          static_cast<const Q8_0Block*>(gate), input, out,
                          packed_output, tokens, rows, k / 32, padded, scale);
    };
    const auto dispatch = [&]<PackedOutput Op>() {
      if (tokens == 1)
        launch.template operator()<Op, 1>();
      else
        launch.template operator()<Op, 4>();
    };
    if (packed_output)
      dispatch.template operator()<PackedOutput::kSiluQ8>();
    else if (gate)
      dispatch.template operator()<PackedOutput::kSwiGlu>();
    else
      dispatch.template operator()<PackedOutput::kPlain>();
  }
  return hipGetLastError() == hipSuccess;
}

hipError_t PreparePacked() {
  hipFuncAttributes attr{};
  for (const void* kernel :
       {reinterpret_cast<const void*>(PackedRows<PackedOutput::kPlain, 1>),
        reinterpret_cast<const void*>(PackedRows<PackedOutput::kSiluQ8, 1>),
        reinterpret_cast<const void*>(PackedRows<PackedOutput::kSiluQ8, 4>)}) {
    const auto status = hipFuncGetAttributes(&attr, kernel);
    if (status != hipSuccess)
      return status;
  }
  return hipSuccess;
}
}  // namespace gufo::hip::w8a8
