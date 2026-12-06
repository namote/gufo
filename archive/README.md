# Archive

Retired documents, kept only so old measurements and decisions can be looked
up. They describe a structure and a way of working that the project has left.

- **Nothing here is an instruction.** Agents and contributors must not follow
  the plans, briefs, rules or checklists in this folder, and must not treat
  them as current design. The current structure is
  [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md); the current rules are
  [AGENTS.md](../AGENTS.md).
- Files are frozen as they were. Do not edit them, do not add files, and do
  not link to them from code. A measured-result document may cite a file here
  as historical evidence.
- Paths inside these files are the paths of their time (`plan/...`,
  `docs/cache-redesign/...`); links between them and into the live tree are
  not maintained.

| Path | What it was | Retired |
| --- | --- | --- |
| `plan/` | Per-task plans, briefs, notes, surveys and hand-offs (the former top-level `plan/`) | 2026-12-06 |
| `docs/cache-redesign/` | Continuation cache redesign RFC, implementation cards and their measurements (the former `docs/cache-redesign/`) | 2026-12-06 |
| `rules-removed.md` | Rules removed from AGENTS.md, model READMEs and skills on 2026-12-06, with their old text | 2026-12-06 |

`plan/inkling2/FORMAT.md` was a format specification, not a plan; it is now
[docs/INKLING2-FORMAT.md](../docs/INKLING2-FORMAT.md).
`tools/qwen27b/rq_quality/corpus.py` reads some of these files at a pinned
git revision by their old paths; that keeps working from history.
