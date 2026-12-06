# Brief: shared serving path review (read-only stage)

User request 2026-12-05: after the `qwen4exp` review ("qwen4만 지저분해? 나머지는
좋아?"), review the shared path every text model runs through first: the server
(`src/cli/serve/`), the cache library (`src/cache/`) and `src/core/`. Production
is Flash-Next c03 through `gufo serve` (8 sessions x 262,144, shared 25 GiB
kvarn-k8v8 pool, MTP, continuation disk cache 100 GB, thinking on). This stage
only finds and proposes; nothing is edited. The lead triages every finding.

## What to look for (in your area only)

1. **Bugs.** Wrong responses, request mix-ups between sessions or clients,
   cancellation/disconnect leaks, races between scheduler threads and request
   handlers, cache entries reused for a different model/identity/prompt, disk
   cache corruption or unbounded growth, error paths that leave a session or
   slot half-updated, one request's failure taking down others, memory budget
   accounting that can be bypassed, 32-bit overflow at 1M tokens, JSON/HTTP
   parsing edge cases (huge or malformed bodies, streaming disconnects). Each
   bug needs a concrete scenario and exact lines. CONFIRMED only if traced in
   the code, otherwise PLAUSIBLE with what would settle it. Style is not a bug.
   Example of the class we just found in the engine: when one session in a
   batched decode runs out of shared KV blocks, its peers' requests fail too.
2. **Structure.** Model-specific branches in shared code (tests of which model
   or family is loaded where a capability/trait should be asked), duplicated
   logic, dead code and options, functions doing several stages, oversized
   files mixing unrelated concerns, stale comments, missing abstraction.
3. For each proposal: the change in one or two sentences, files, rough size,
   and its risk to production: **none** (no behaviour change), **behaviour**
   (changes responses, scheduling or cache identity; must be held for the
   user), with a note if it touches persisted cache keys/identities (those must
   stay unchanged).

## Rules

Read-only: no edits outside your findings file, no commits, no builds, no GPU,
no requests to the production server. Read the README in your directories
first. Use `git log -p` on a file before calling something wrong. Write
findings to the file named in your prompt (in the repo under
`plan/serving/review/`, not under /tmp: /tmp was wiped once today) as
Markdown: "Bugs" (most severe first), "Structure" (largest payoff first),
"Looked at, fine". Keep each finding to a few lines with `path:line`. Reply
with a five-line summary only.
