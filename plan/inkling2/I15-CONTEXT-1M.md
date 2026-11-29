# I15 addendum: Inkling production at 4 × 1M context with a bounded shared page pool

The user approved this, 2026-11-29: "오케이 그렇게 해줘". The approved plan:
- 4 sessions × 1,048,576 tokens. That is the native context (`max_position_embeddings` 1,048,576), with no YaRN.
- A shared memory bound for the growing K/V: **50 GB** (user, 2026-11-29: first "리미트 100 GB 하자", then "그럼 50GB로" after hearing that 100 GB never binds). 50 GB holds about 2.9M tokens in total, so one or two sessions can reach 1M, and four full sessions (72 GB) cannot all fit at once. Test the wait at the bound.
- When the pool is full, requests wait. They must not crash or run out of memory.

It runs in the next combined GPU window, together with I13 and I14, and the switch happens only after that window passes.

## What is known

- At ready, run 753e6d280d05 (4 × 524,288, k6v6, DSpark) left MemAvailable at 92 GB.
- Growth is about 17.2 KB per token: 13,108 B of k6v6 records plus 4,096 B of DSpark global K/V. A full 1M session is about 18 GB.
- Inkling refuses `--kv-pool-bytes`, so `KV_POOL_BYTES = 0` in `tools/serving/inkling2/gufo-server.py`.
- It does have a demand-mapped page pool. `RowBlocks()` in `src/models/inkling2/runner.cpp` reports total and free blocks from `state_pages()->counts().capacity_pages`, with `progressive_row_admission = true`, so the scheduler already admits rows against that pool.
- The production log showed `capacity_pages=19680`.

## To do

1. Find how `capacity_pages` is set (the host memory ledger, free memory at load, or a flag) and what 19,680 pages mean in bytes.
2. Choose how to bound the pool at 50 GB:
   - an existing option, if there is one;
   - otherwise let Inkling honour `--kv-pool-bytes` as a cap on `capacity_pages`, for one canonical option across models.

   This is a code change, so it needs a review.
3. Supervisor:
   - `CONTEXT = 1048576`;
   - the pool bound;
   - update the memory comment.
4. GPU window checks:
   - startup at 4 × 1M, and MemAvailable at ready;
   - one request around 900k tokens (or the largest the window allows; record its TTFT);
   - two concurrent long requests whose sum exceeds the pool: the second waits or reports a clear error, nothing crashes, and memory stays above the guard;
   - the cache suites unchanged.
5. Production: install, restart Inkling, check the startup log, and run the smoke test. Back up to `~/projects/_backup` with a README entry.
