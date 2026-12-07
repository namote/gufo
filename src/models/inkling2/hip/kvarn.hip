#include <stdexcept>
#include <string>

#include "src/kernels/rocm/attention/paired_kvarn.hpp"
#include "src/kernels/rocm/kv/paired_plane.hpp"
#include "src/kernels/rocm/kv/ring_copy.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"

namespace gufo::models::inkling2::fast {
namespace {

namespace kv = ::gufo::hip::kv;
using ::gufo::hip::KvarnValueOrder;
constexpr unsigned kHd = Inkling2Config{}.head_dim,
                   kNkv = Inkling2Config{}.n_head_kv,
                   kNr = Inkling2Config{}.n_head / kNkv,
                   kRd = Inkling2Config{}.rel_dim,
                   kWin = Inkling2Config{}.rel_extent;
constexpr unsigned kRow = kHd * kNkv;
static_assert(gufo::hip::KvarnSupportsHeadDim(kKvarnPairWidth));

void Check(const char* what, hipError_t e = hipGetLastError()) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 kvarn ") + what + ": " +
                             hipGetErrorString(e));
}

template<class F>
void VisitRecord(const KvarnFormat& f, F visit) {
  if (f.value_bits == 2)
    visit.template operator()<4, 2, KvarnValueOrder::kChannelMajor>();
  else if (f.value_bits == 4)
    visit.template operator()<4, 4, KvarnValueOrder::kChannelMajor>();
  else if (f.value_bits == 6)
    visit.template operator()<6, 6, KvarnValueOrder::kTokenMajor>();
  else
    throw std::invalid_argument("unsupported paired KV record format");
}

template<int K, int V, KvarnValueOrder O>
auto PageMap(const KvarnFormat& f) {
  return gufo::hip::attention::PagedPairRecords<K, V, O, kKvarnPairWidth>{
      f.groups_per_page, f.group_sub_rows * kKvarnSubRowBytes, kKvarnPageBytes};
}

void Flush(const kv::PairedGroupSource<SlotEntry>& source, const KvarnFormat& f,
           unsigned jobs, hipStream_t s, unsigned slot_stride = 0) {
  const dim3 grid(kKvarnPairs, jobs, 2);
  VisitRecord(f, [&]<int K, int V, KvarnValueOrder O>() {
    auto layout = PageMap<K, V, O>(f);
    const kv::PairedGroups<kKvarnPairWidth, SlotEntry, decltype(layout)> map{
        source, layout, kKvarnPairs, slot_stride};
    kv::QuantizeGroupsKernel<V, O, K, kKvarnPairWidth>
        <<<grid, 512, 0, s>>>(map);
  });
  Check("flush");
}
}  // namespace

void KvarnFlushRows(hipStream_t s, const SlotEntry* slot, const int* pos,
                    int nb, unsigned slot_stride, const KvarnFormat& f,
                    __half* staging) {
  if (nb <= 0 || nb > static_cast<int>(kKvarnMaxJobs))
    throw std::invalid_argument("inkling2 kvarn: flush rows out of range");
  Flush({slot, pos, nullptr, nullptr, nullptr, 0, staging}, f, unsigned(nb), s,
        slot_stride);
}
void KvarnQuantizeGroups(hipStream_t s, const void* k, const void* v, void* rec,
                         unsigned first, unsigned groups, const KvarnFormat& f,
                         __half* staging) {
  if (!groups)
    return;
  if (!first || groups > kKvarnMaxJobs)
    throw std::invalid_argument("inkling2 kvarn: groups out of range");
  Flush({nullptr, nullptr, static_cast<const __half*>(k),
         static_cast<const __half*>(v), static_cast<std::uint8_t*>(rec), first,
         staging},
        f, groups, s);
}
void KvarnPack(hipStream_t s, const void* k, const void* v, const void* rec,
               void* out_k, void* out_v, unsigned start, const KvarnFormat& f) {
  if (!start)
    return;
  VisitRecord(f, [&]<int K, int V, KvarnValueOrder O>() {
    kv::UnpackPrefix<kKvarnPairWidth><<<(2 * start + 7) / 8, 256, 0, s>>>(
        static_cast<const __half*>(k), static_cast<const __half*>(v),
        static_cast<const std::uint8_t*>(rec), static_cast<__half*>(out_k),
        static_cast<__half*>(out_v), start, kKvarnPairs, PageMap<K, V, O>(f));
  });
  Check("pack");
}
void KvarnStoreChunk(hipStream_t s, const void* k, const void* v, void* plane_k,
                     void* plane_v, unsigned first, unsigned end) {
  if (end <= first)
    return;
  constexpr auto ring = gufo::hip::kKvarnTailRingTokens,
                 sink = gufo::hip::kKvarnSinkTokens;
  const auto tail = std::max({first, sink, end > ring ? end - ring : 0u});
  Check("store chunk",
        kv::CopyRingRows(
            static_cast<const __half*>(k), static_cast<const __half*>(v),
            static_cast<__half*>(plane_k), static_cast<__half*>(plane_v), kRow,
            0, ring, {first, std::min(sink, end)}, {tail, end}, true, s));
}

void KvarnAttnDecode(hipStream_t s, const AttnArgs& a, const KvarnFormat& f,
                     int nb) {
  namespace att = ::gufo::hip::attention;
  const att::RelativeMap<kHd, kRd, AttnArgs, false> rows{
      a, {kNkv * kNr, kNkv, kWin, a.slot_stride, 12}};
  VisitRecord(f, [&]<int K, int V, KvarnValueOrder O>() {
    att::LaunchPerQuery<kKvarnPairWidth>(
        att::PairedKvarn{rows, PageMap<K, V, O>(f)}, nb, kNkv * kNr, a.nsplit,
        s);
  });
  Check("attn decode");
  AttnReduce(s, a, nb);
}

}  // namespace gufo::models::inkling2::fast
