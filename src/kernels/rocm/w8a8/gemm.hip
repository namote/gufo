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
      PackedRows<Op, Width>
          <<<dim3((rows + 31) / 32, (tokens + Width - 1) / Width), 256, 0,
             stream>>>(static_cast<const Q8_0Block*>(weights),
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

namespace {
// A sorted expert can start between 16-token boundaries. One spare tile
// per expert covers these gaps without a host readback of bucket counts.
struct ExpertSlice {
  const void* weights;
  float* out;
  const int32_t *source, *dest;
  unsigned token_count, rows, stride;
  static constexpr unsigned input = 0;
  __device__ unsigned SourceToken(unsigned t) const { return source[t]; }
  __device__ void Store(unsigned t, unsigned r, float v) const {
    out[std::size_t(dest[t]) * stride + r] = v;
  }
};
struct SortedExperts {
  const Q8_0Block* w;
  float* out;
  const int32_t *source, *dest, *bounds;
  unsigned experts, rows, blocks;
  __device__ ExpertSlice operator()(unsigned job) const {
    unsigned lo = 0, hi = experts;
    while (lo < hi) {
      const unsigned mid = lo + (hi - lo) / 2;
      if (unsigned(bounds[mid]) / 16 + mid <= job)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (!lo)
      return {};
    const unsigned e = lo - 1, begin = bounds[e], end = bounds[e + 1];
    const unsigned first = begin + (job - (begin / 16 + e)) * 16;
    if (first >= end)
      return {};
    const unsigned r = blockIdx.y * 16;
    return {w + (std::size_t{e} * rows + r) * blocks,
            out + r,
            source + first,
            dest + first,
            min(16U, end - first),
            min(16U, rows - r),
            rows};
  }
};

__global__ void IndexedPackedRows(const Q8_0Block* w, const Q8_0Block* other,
                                  PackedInput input, const int32_t* ids,
                                  float* out, float* second, unsigned used,
                                  unsigned experts, unsigned rows,
                                  unsigned blocks) {
  const unsigned slot = blockIdx.x, r = blockIdx.y * 8 + threadIdx.x / 32;
  if (r >= rows)
    return;
  const auto e = unsigned(ids[slot]);
  const auto pos = std::size_t{slot} * rows + r;
  const auto base = (std::size_t{e} * rows + r) * blocks;
  const unsigned token = slot / used;
  float a[1]{}, b[1]{};
  if (e < experts) {
    PackedRowDot(w + base, input, token, 1, blocks, a);
    if (other)
      PackedRowDot(other + base, input, token, 1, blocks, b);
  }
  if (threadIdx.x % 32 == 0) {
    const auto finite = [] __device__(float x) {
      return (__float_as_uint(x) & 0x7f800000U) == 0x7f800000U ? 0.F : x;
    };
    const float first = finite(a[0]), next = finite(b[0]);
    out[pos] = other && !second ? (first / (1 + __expf(-first))) * next : first;
    if (second)
      second[pos] = next;
  }
}
}  // namespace
void RoutedTiledGemm(const void* w, const void* tiled, float* out,
                     const int32_t* source, const int32_t* dest,
                     const int32_t* bounds, int tokens, int experts, int used,
                     int rows, int k, hipStream_t stream) {
  const auto blocks = unsigned(k) / 32;
  SortedExperts matrices{static_cast<const Q8_0Block*>(w),
                         out,
                         source,
                         dest,
                         bounds,
                         unsigned(experts),
                         unsigned(rows),
                         blocks};
  TileInput<false> a{tiled, nullptr, blocks};
  const unsigned jobs = (std::size_t(tokens) * used + 15) / 16 + experts;
  SplitQ8Gemm<4><<<dim3(jobs, (unsigned(rows) + 15) / 16), 128, 0, stream>>>(
      matrices, a, 0, k);
}
bool RoutedPackedGemm(const void* w, const void* other, const void* x,
                      const int32_t* ids, float* out, float* second, int tokens,
                      int experts, int used, int rows, int k, size_t stride,
                      hipStream_t stream) {
  IndexedPackedRows<<<dim3(std::size_t(tokens) * used,
                           (unsigned(rows) + 7) / 8),
                      256, 0, stream>>>(
      static_cast<const Q8_0Block*>(w), static_cast<const Q8_0Block*>(other),
      PackedInput{static_cast<const Q8_1Block*>(x), stride}, ids, out, second,
      used, experts, rows, k / 32);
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
