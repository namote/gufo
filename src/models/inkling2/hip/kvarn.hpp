// Global-visit adapters bind paired K/V planes to the shared record writer,
// reader and attention kernels in src/kernels/rocm/kv and attention.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"

namespace gufo::models::inkling2::fast {

/// Halves of the quantizer staging one launch can use: 64 jobs (decode rows
/// or prefill groups) x K/V x 4 pairs x [128][256].
inline constexpr unsigned kKvarnMaxJobs = 64;
inline constexpr std::size_t kKvarnStagingHalves =
    std::size_t{kKvarnMaxJobs} * 2 * kKvarnPairs *
    ::gufo::hip::kKvarnGroupTokens * kKvarnPairWidth;

/// Decode and verification rows (`nb` of them, row r's slot table at
/// slot + slot_stride * r, its position pos[r]), after KvPrep wrote them: a row
/// whose position q ends a group (q + 1 a multiple of 128, at least 256)
/// quantizes that group from the plane's ring into the visit's records.
void KvarnFlushRows(hipStream_t s, const SlotEntry* slot, const int* pos,
                    int nb, unsigned slot_stride, const KvarnFormat& f,
                    __half* staging);

/// A prompt chunk: quantizes groups [first_group, first_group + groups)
/// (first_group >= 1, at most kKvarnMaxJobs) from FP16 rows k / v laid out
/// [position][1024] into the record region `rec`.
void KvarnQuantizeGroups(hipStream_t s, const void* k, const void* v, void* rec,
                         unsigned first_group, unsigned groups,
                         const KvarnFormat& f, __half* staging);

/// A prompt chunk at `start`: fills rows [0, start) of the workspaces
/// ([position][1024] f16) in the original frame: the sink and the tail from
/// the planes, the quantized groups dequantized and rotated back.
void KvarnPack(hipStream_t s, const void* plane_k, const void* plane_v,
               const void* rec, void* ws_k, void* ws_v, unsigned start,
               const KvarnFormat& f);

/// After a prompt chunk over [first, end): the workspace rows the plane keeps
/// (positions below 128, and the last 256 positions up to `end`) into it.
void KvarnStoreChunk(hipStream_t s, const void* ws_k, const void* ws_v,
                     void* plane_k, void* plane_v, unsigned first,
                     unsigned end);

/// Decode/verification attention of `nb` rows on a KVarN global visit:
/// AttnDecode's split partition and partials (ws_o/ws_m/ws_l), then
/// AttnReduce. a.slot is the visit's table entry of row 0 (row r at
/// a.slot + slot_stride * r), as for AttnDecode.
void KvarnAttnDecode(hipStream_t s, const AttnArgs& a, const KvarnFormat& f,
                     int nb);

}  // namespace gufo::models::inkling2::fast
