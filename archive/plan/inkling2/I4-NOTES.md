# I4 running notes (Inkling on the cache tree)

Brief: [I4-BRIEF.md](I4-BRIEF.md). Audit and numbers: [I4-AUDIT.md](I4-AUDIT.md).
Update this file as work lands so another agent can resume.

## Approach

- The real `Inkling2CacheAdapter` (cache_adapter.cpp) and `StateLayout` run in
  a CPU test against a host-memory fake of `Engine`/`Session` and of the HIP
  copies of `SessionStateAccess` (link seam: the test links
  cache_adapter.cpp + tests/cache/fake_engine.cpp instead of engine.cpp and
  state_access.cpp). Real component layout and window sizes (80 x 2 MiB).
- state_layout.cpp is host-only now (gufo_inkling2) and keeps the host part
  of SessionStateAccess. The HIP copies moved verbatim to state_access.cpp
  (gufo_inkling2_hip). The ring split is the shared `ForEachRowPiece`.

## Done (2026-11-29)

- Audit table, sizes, D2 argument, spacing recommendation: I4-AUDIT.md.
- P3b fix: `Inkling2Slot::ClearStaging()` (failed load, refused/successful
  Validate, Invalidate) frees window states, logits, coverage, expected;
  `staged_bytes()` accessor; loads re-check failure under restore_mutex.
- `inkling2_cache_tree_test` (CTest `inkling2.cache_tree`): sizes, (b)
  window padding/alignment/pieces, (g) refused/failed restores, (a) in-pass
  and pass-end checkpoint restore, live frontier, full-queue supersede, (c)
  learned branch point, (d) rewind, (e) idle write-back and rewind release,
  (f) disk round trip + identity separation, (g) corrupted checkpoint.
  Needs TMPDIR on disk (about 1-2 GB of checkpoints; the b1 container's /tmp
  is a 2 GB tmpfs): `TMPDIR=/build/tmp/i4`.
- Mutation check: window capture off by one row -> 35 failures; one restored
  window row dropped -> 5 failures (direct adapter checks).
- docs/KV-CACHE.md: "Inkling 2 Mini" section (no new log events).

## Commands

```sh
build/b1/build.sh inkling2_cache_tree_test inkling2_descriptor_test gufo
build/b1/build.sh --run sh -c 'mkdir -p /build/tmp/i4 && cd /build/obj && \
  TMPDIR=/build/tmp/i4 src/models/inkling2/inkling2_cache_tree_test'
build/b1/fmt.sh -i <files>; build/b1/checkfmt.sh
```

## Open (see I4-AUDIT.md §4, §5)

- Rewind cap about 27.5k tokens (no RetainRows; I6 page lending).
- `engine_->Synchronize()` per capture piece waits on the shared engine
  stream (measure in I8).
- Disk step 4,096 recommended for Inkling, not implemented (I8 decides).
