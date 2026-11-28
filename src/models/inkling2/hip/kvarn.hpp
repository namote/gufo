// KVarN kernels of Inkling 2 Mini's global visits
// (plan/inkling2/I5-DESIGN.md §3-4): the group quantizer (the shared
// kvarn_detail::KvarnQuantizeTile on a rotated KV-head pair), the prefill
// workspace pack and chunk store, and the decode/verification attention over
// the FP16 plane and the records. The record layout is
// src/models/inkling2/kvarn_layout.hpp; the element readers
// src/models/inkling2/kvarn_record.hpp.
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
inline constexpr std::size_t kKvarnStagingHalves =
    std::size_t{64} * 2 * kKvarnPairs * 128 * 256;
inline constexpr unsigned kKvarnMaxJobs = 64;

/// Decode and verification rows (`nb` of them, row r's slot table at
/// slot + 48 r, its position pos[r]), after KvPrep wrote them: a row whose
/// position q ends a group (q + 1 a multiple of 128, at least 256) quantizes
/// that group from the plane's ring into the visit's records.
void KvarnFlushRows(hipStream_t s, const SlotEntry* slot, const int* pos,
                    int nb, const KvarnFormat& f, __half* staging);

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
/// a.slot + 48 r), as for AttnDecode.
void KvarnAttnDecode(hipStream_t s, const AttnArgs& a, const KvarnFormat& f,
                     int nb);

}  // namespace gufo::models::inkling2::fast
