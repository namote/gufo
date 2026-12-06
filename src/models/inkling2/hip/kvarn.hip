// KVarN kernels of Inkling 2 Mini's global visits (hip/kvarn.hpp). Correct
// first: SIMT attention, the shared quantizer tile.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/core/hip/detail/kvarn_device.hpp"
#include "src/core/hip/kvarn_layout.hpp"
#include "src/kernels/rocm/attention/paired_kvarn.hpp"
#include "src/kernels/rocm/attention/record_codes.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"
#include "src/models/inkling2/kvarn_record.hpp"

namespace gufo::models::inkling2::fast {
namespace {

namespace kd = ::gufo::hip::kvarn_detail;
using ::gufo::hip::KvarnFp16Row;
using ::gufo::hip::KvarnRecordLayout;
using ::gufo::hip::KvarnValueOrder;

constexpr unsigned kGroup = 128;      // positions per group
constexpr unsigned kPairDim = 256;    // channels of a record (a KV-head pair)
constexpr unsigned kRow = 1024;       // f16 of one K or V row (8 heads)
constexpr unsigned kHd = 128;         // head width
constexpr unsigned kNkv = 8;          // KV heads
constexpr unsigned kNr = 3;           // query heads per KV head
constexpr int kWin = 1024;            // relative-bias extent
constexpr unsigned kRd = 16;          // relative-bias features
constexpr float kRotation = 0.0625F;  // 1 / sqrt(256)

void Check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 kvarn ") + what + ": " +
                             hipGetErrorString(e));
}

/// KvarnRecordOffset (kvarn_layout.hpp) in 32-bit arithmetic.
__device__ __forceinline__ std::size_t RecordOffset(const KvarnFormat& f,
                                                    unsigned row) {
  const unsigned gpp = static_cast<unsigned>(f.groups_per_page);
  const unsigned sub = (row / gpp) * static_cast<unsigned>(kKvarnPageSubRows) +
                       (row % gpp) * static_cast<unsigned>(f.group_sub_rows);
  return static_cast<std::size_t>(sub) * kKvarnSubRowBytes;
}

__device__ __forceinline__ void Unpack8(const uint4& raw, float (&y)[8]) {
  const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const __half2 h = __builtin_bit_cast(__half2, words[i]);
    y[2 * i] = __low2float(h);
    y[2 * i + 1] = __high2float(h);
  }
}

__device__ __forceinline__ uint4 Pack8(const float (&y)[8], float scale) {
  _Float16 h[8];
#pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    h[j] = static_cast<_Float16>(y[j] * scale);
  return __builtin_bit_cast(uint4, h);
}

// ---------------------------------------------------------------------------
// Group quantizer: one 512-thread block per (pair, K or V, job). The job's
// 128 FP16 rows (unrotated) are rotated into staging, with the numerics of
// Qwen's LaunchKvarnWriteRows (FP16 rows, Fwht256, x 1/16, one FP16
// rounding), then quantized by the shared tile into the job's record.
// ---------------------------------------------------------------------------
struct FlushArgs {
  // Rows mode (pos != null): job r is row r of a decode/verification step.
  const SlotEntry* slot;
  const int* pos;
  // Groups mode: job j is group first_group + j of linear rows k / v.
  const __half* k;
  const __half* v;
  std::uint8_t* rec;
  unsigned first_group;
  KvarnFormat f;
  __half* staging;
};

template<int VBits, KvarnValueOrder Order, int KBits>
__global__ __launch_bounds__(512) void kvarn_flush(FlushArgs a) {
  const unsigned pair = blockIdx.x, job = blockIdx.z;
  const bool key = blockIdx.y == 0;
  const __half* src;
  std::uint8_t* rec;
  unsigned group;
  bool ring;
  if (a.pos != nullptr) {
    const unsigned end = static_cast<unsigned>(a.pos[job]) + 1;
    if (end % kGroup != 0 || end < 2 * kGroup)
      return;  // the whole block: no group ends at this row
    group = end / kGroup - 1;
    const SlotEntry* sl = a.slot + static_cast<std::size_t>(job) * 48;
    src = static_cast<const __half*>(key ? sl->k : sl->v);
    rec = static_cast<std::uint8_t*>(sl->rec);
    ring = true;
  } else {
    group = a.first_group + job;
    src = key ? a.k : a.v;
    rec = a.rec;
    ring = false;
  }
  __half* tile =
      a.staging +
      ((static_cast<std::size_t>(job) * 2 + (key ? 0 : 1)) * kKvarnPairs +
       pair) *
          kGroup * kPairDim;
  const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll 1
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned u = 8 * wave + i, p = group * kGroup + u;
    const unsigned row = ring ? KvarnFp16Row(p) : p;
    const uint4 raw = *reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kRow + pair * kPairDim +
        8 * lane);
    float y[8];
    Unpack8(raw, y);
    kd::Fwht256(y, lane);
    *reinterpret_cast<uint4*>(tile + u * kPairDim + 8 * lane) =
        Pack8(y, kRotation);
  }
  __syncthreads();
  kd::KvarnQuantizeTile<VBits, Order, KBits>(
      tile, kPairDim,
      rec + RecordOffset(a.f, group - 1) + pair * a.f.record_bytes, key);
}

// ---------------------------------------------------------------------------
// Prefill pack: one wave per (position, K or V), the four pairs in turn:
// the plane's FP16 rows copied, records dequantized in float, rotated back
// and rounded once to FP16 (Qwen's KvarnPackHeadsKernel numerics).
// ---------------------------------------------------------------------------
struct PackArgs {
  const __half* pk;
  const __half* pv;
  const std::uint8_t* rec;
  __half* wk;
  __half* wv;
  unsigned start;
  KvarnFormat f;
};

template<int VBits, KvarnValueOrder Order, int KBits>
__global__ __launch_bounds__(256) void kvarn_pack(PackArgs a) {
  constexpr KvarnRecordLayout R = ::gufo::hip::KvarnRecord(VBits, Order, KBits);
  const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned item = blockIdx.x * 8 + wave;
  const unsigned t = item / 2;
  const bool key = item % 2 == 0;
  if (t >= a.start)
    return;  // the whole wave
  const unsigned quantized_end =
      a.start >= 2 * kGroup ? a.start / kGroup * kGroup : kGroup;
  const __half* plane = key ? a.pk : a.pv;
  __half* ws = key ? a.wk : a.wv;
  for (unsigned pair = 0; pair < kKvarnPairs; ++pair) {
    __half* dst =
        ws + static_cast<std::size_t>(t) * kRow + pair * kPairDim + 8 * lane;
    if (t < kGroup || t >= quantized_end) {
      const unsigned row = KvarnFp16Row(t);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
          plane + static_cast<std::size_t>(row) * kRow + pair * kPairDim +
          8 * lane);
      continue;
    }
    const unsigned group = t / kGroup, u = t % kGroup;
    const std::uint8_t* record =
        a.rec + RecordOffset(a.f, group - 1) + pair * R.bytes;
    float y[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned c = 8 * lane + j;
      y[j] = key ? kvarn::KeyValue(record, R, u, c, KBits)
                 : kvarn::ValueValue(record, R, u, c, VBits, Order);
    }
    kd::Fwht256(y, lane);
    *reinterpret_cast<uint4*>(dst) = Pack8(y, kRotation);
  }
}

// ---------------------------------------------------------------------------
// Prefill store: the chunk's rows the plane keeps. Positions below 128 (the
// sink) and the last kKvarnTailRingTokens positions map to distinct rows.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void kvarn_store(const __half* wk,
                                                   const __half* wv, __half* pk,
                                                   __half* pv, unsigned first,
                                                   unsigned end) {
  const unsigned t = first + blockIdx.x;
  const bool key = blockIdx.y == 0;
  if (t >= ::gufo::hip::kKvarnSinkTokens &&
      t + ::gufo::hip::kKvarnTailRingTokens < end)
    return;
  const unsigned row = KvarnFp16Row(t);
  const uint4* src =
      reinterpret_cast<const uint4*>((key ? wk : wv) + std::size_t{t} * kRow);
  uint4* dst =
      reinterpret_cast<uint4*>((key ? pk : pv) + std::size_t{row} * kRow);
  dst[threadIdx.x] = src[threadIdx.x];
}

}  // namespace

void KvarnFlushRows(hipStream_t s, const SlotEntry* slot, const int* pos,
                    int nb, const KvarnFormat& f, __half* staging) {
  if (nb <= 0 || nb > static_cast<int>(kKvarnMaxJobs))
    throw std::invalid_argument("inkling2 kvarn: flush rows out of range");
  FlushArgs a{};
  a.slot = slot;
  a.pos = pos;
  a.f = f;
  a.staging = staging;
  const dim3 grid(kKvarnPairs, 2, static_cast<unsigned>(nb));
  switch (f.value_bits) {
    case 2:
      kvarn_flush<2, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    case 4:
      kvarn_flush<4, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    default:
      kvarn_flush<6, KvarnValueOrder::kTokenMajor, 6><<<grid, 512, 0, s>>>(a);
      break;
  }
  Check("flush rows");
}

void KvarnQuantizeGroups(hipStream_t s, const void* k, const void* v, void* rec,
                         unsigned first_group, unsigned groups,
                         const KvarnFormat& f, __half* staging) {
  if (groups == 0)
    return;
  if (first_group == 0 || groups > kKvarnMaxJobs)
    throw std::invalid_argument("inkling2 kvarn: groups out of range");
  FlushArgs a{};
  a.k = static_cast<const __half*>(k);
  a.v = static_cast<const __half*>(v);
  a.rec = static_cast<std::uint8_t*>(rec);
  a.first_group = first_group;
  a.f = f;
  a.staging = staging;
  const dim3 grid(kKvarnPairs, 2, groups);
  switch (f.value_bits) {
    case 2:
      kvarn_flush<2, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    case 4:
      kvarn_flush<4, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    default:
      kvarn_flush<6, KvarnValueOrder::kTokenMajor, 6><<<grid, 512, 0, s>>>(a);
      break;
  }
  Check("quantize groups");
}

void KvarnPack(hipStream_t s, const void* plane_k, const void* plane_v,
               const void* rec, void* ws_k, void* ws_v, unsigned start,
               const KvarnFormat& f) {
  if (start == 0)
    return;
  PackArgs a{};
  a.pk = static_cast<const __half*>(plane_k);
  a.pv = static_cast<const __half*>(plane_v);
  a.rec = static_cast<const std::uint8_t*>(rec);
  a.wk = static_cast<__half*>(ws_k);
  a.wv = static_cast<__half*>(ws_v);
  a.start = start;
  a.f = f;
  const unsigned blocks = (2 * start + 7) / 8;
  switch (f.value_bits) {
    case 2:
      kvarn_pack<2, KvarnValueOrder::kChannelMajor, 4>
          <<<blocks, 256, 0, s>>>(a);
      break;
    case 4:
      kvarn_pack<4, KvarnValueOrder::kChannelMajor, 4>
          <<<blocks, 256, 0, s>>>(a);
      break;
    default:
      kvarn_pack<6, KvarnValueOrder::kTokenMajor, 6><<<blocks, 256, 0, s>>>(a);
      break;
  }
  Check("pack");
}

void KvarnStoreChunk(hipStream_t s, const void* ws_k, const void* ws_v,
                     void* plane_k, void* plane_v, unsigned first,
                     unsigned end) {
  if (end <= first)
    return;
  kvarn_store<<<dim3(end - first, 2), 128, 0, s>>>(
      static_cast<const __half*>(ws_k), static_cast<const __half*>(ws_v),
      static_cast<__half*>(plane_k), static_cast<__half*>(plane_v), first, end);
  Check("store chunk");
}

void KvarnAttnDecode(hipStream_t s, const AttnArgs& a, const KvarnFormat& f,
                     int nb) {
  namespace att = ::gufo::hip::attention;
  const att::RelativeMap<kHd, kRd, AttnArgs, false> rows{
      a, {kNkv * kNr, kNkv, kWin, 48, 12}};
  const auto launch = [&]<int K, int V, KvarnValueOrder O>() {
    const att::PagedPairRecords<K, V, O> records{
        f.groups_per_page, f.group_sub_rows * kKvarnSubRowBytes,
        kKvarnPageBytes};
    att::LaunchPerQuery<kPairDim>(att::PairedKvarn{rows, records}, nb,
                                  kNkv * kNr, a.nsplit, s);
  };
  if (f.value_bits == 2)
    launch.template operator()<4, 2, KvarnValueOrder::kChannelMajor>();
  else if (f.value_bits == 4)
    launch.template operator()<4, 4, KvarnValueOrder::kChannelMajor>();
  else
    launch.template operator()<6, 6, KvarnValueOrder::kTokenMajor>();
  Check("attn decode");
  AttnReduce(s, a, nb);
}

}  // namespace gufo::models::inkling2::fast
