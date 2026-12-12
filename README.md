# memory-eval

Evaluation harness comparing agent memory engines on identical corpora.
Evidence base for the OptMem v2 architecture decision
([optmem-v2 ARCHITECTURE.md](https://github.com/tommyalba/optmem-v2/blob/main/ARCHITECTURE.md)).

## What is evaluated

Engines: OptMem (`memo recall`), AgenticMemory (.amem + MCP),
LongMemory (sqlite store), memory-os local_memory.py (FTS5 lexical +
optional embedded-Qdrant semantic), okf-agent-memory (BM25 bundles).

Tiers:
- **T0** — retrieval replay, no LLM (`bench.py`, `real-replay.py`)
- **T1** — LLM-structured extraction ingest + MCP/evidence smoke
  (`tier1-eval.py` via `tier1-run.sh`, needs llama-server :8080)
- **mos-semantic** — real-corpus semantic-vs-lexical A/B
  (`mos-semantic-test.py`)

## Layout

| File | Purpose |
|---|---|
| `bench.py` | T0 synthetic benchmark (63 items, 20 queries) |
| `real-ingest.py` | Export OptMem LOG.txt → corpus/amem/longmemory stores |
| `real-replay.py` | T0 real-corpus retrieval replay → `results-real.json` |
| `tier1-eval.py` / `tier1-run.sh` | T1 LLM extraction + MCP + evidence eval |
| `mos-semantic-test.py` | mos-fts vs mos-semantic on real corpus |
| `corpus.json`, `queries.json` | synthetic T0 fixture (publishable) |
| `real-bench-plan.md` | methodology + results log |

## Private vs publishable

Committed: harness scripts, synthetic fixtures, results for the
synthetic tier, methodology doc.

Gitignored (regenerable or private): real OptMem corpus export
(`real-corpus.jsonl` — contains actual memory contents), engine stores
(`*.amem`, `*.db`, `mos-local/`), vendored binaries, `node_modules`.

## Reproduce

```bash
# T0 synthetic
python3 bench.py

# T0 real corpus (needs amem binary + node + longmemory install —
# see real-ingest.py header; OptMem store read-only)
python3 real-ingest.py && python3 real-replay.py

# T1 (needs llama-server :8080 healthy)
./tier1-run.sh

# mos-semantic (needs EMBEDDING_* env — see real-bench-plan.md)
python3 mos-semantic-test.py
```

External deps referenced by absolute path: `~/projects/memory-os`
(vendored `local_memory.py` copy also lives at
`~/.local/share/optmem-fts/`), `~/.optmem/memo`,
`~/.config/local-agent/cloud.env` (embedding/chat credentials — never
committed).
