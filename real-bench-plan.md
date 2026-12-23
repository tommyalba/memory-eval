# Real-corpus bench plan — Tier 1 (blocked on llama-server :8080)

Everything below is staged and CPU-verified EXCEPT the LLM steps. Do not
start until the no-reset-ab seq arm + queued rerun finish (user instruction
2026-12-10) — :8080 is saturated by live eval on a 2-core box.

## What is already done (no LLM needed)

| Artifact | Contents |
|---|---|
| `real-corpus.jsonl` | 243 memories exported from `~/.optmem/memory/LOG.txt` — `{id, text, ts, amem_type}`. OptMem store untouched (read-only export). |
| `real-corpus.amem` | Same 243 ingested via `amem add` (types heuristically mapped: fact/decision/inference/correction/skill). amem node id == OptMem id (verified: node 0 = Olist/cluster note, node 242 = no-reset-ab audit note). 0 edges — `add` does not link; Tier-1 can exercise `link`/`traverse`. |
| `longmemory-real.db` | Same 243 ingested via `createMemory({store:'sqlite'})`, `user_id='optmem-real'`, `optmem_id`+`ts` in metadata. Deterministic local embeddings — no API keys, no :8080. |
| `real-corpus-queries.json` | 15 queries `{id, regex, q, expect[]}`. `regex` = the pattern an agent would actually pass to `memo recall`; `q` = NL phrasing for amem/longmemory; `expect` = OptMem ids hit by the regex (exhaustive matcher = ground truth for regex queries). |
| `real-replay.py` → `results-real.json` | Retrieval replay ALREADY RUN (no LLM). See scores below. |
| `real-ingest.py` | Re-runnable exporter+ingester (`--skip-amem`/`--skip-lm`). |

## Retrieval replay results (re-run 2026-12-23, corrected metrics)

**Metric fix:** pre-2026-12-23 `recall@k` columns below were actually
hit-rates (any expected item in top-k). `recall@k` is now true per-item
recall; old values are preserved as `hit@k` (see CAVEATS.md). The 2026-12-12
table's "1.00/0.93/..." numbers correspond to today's hit@/mrr columns.

| Engine / query form | recall@1 | recall@5 | hit@5 | MRR | avg lat |
|---|---|---|---|---|---|
| memo-regex (native, ORACLE) | 0.19 | 0.64 | 1.00 | 1.00 | 29ms |
| memo-words (NL→alternation) | 0.00 | 0.15 | 0.40 | 0.26 | 32ms |
| amem text-search (BM25) | 0.16 | 0.44 | 0.93 | 0.91 | 7ms |
| amem hybrid-search | 0.16 | 0.44 | 0.93 | 0.91 | 4ms |
| longmemory associative | 0.08 | 0.25 | 0.80 | 0.65 | 44ms |
| longmemory strict | 0.04 | 0.12 | 0.53 | 0.36 | 26ms |

expect sets are generous (up to ~38 ids for broad regexes), so true
recall@5 is structurally low for every engine — hit@5/MRR carry the
comparative signal. lm latencies are per-query recall time inside one
node process (exexclude startup; lower bound vs subprocess arms).

**Caveat — memo-regex 1.00 is circular**: `expect[]` was derived from
`memo recall <regex>` hits, so it scores perfect by construction. It is
kept as the reference/oracle row, not evidence of quality. The honest
comparisons are memo-words (what happens when the agent doesn't craft a
regex) vs amem/LM on NL queries. Also note `expect` is generous for broad
regexes (e.g. `llama.serve|llama-server|watchdog|stall` → 38 hits), which
flatters recall@5 for ranked engines.

## Tier-1 queries to run when :8080 frees

Two families, both already encoded in `real-corpus-queries.json`:

1. **Regex-style (OptMem native)** — the patterns agents actually write:
   `credit_risk|credit-risk`, `reject.inference`, `llama.serve|llama-server|
   watchdog|stall`, `no.reset.ab|seq-local|seq.watchdog`, `fleet|gates\.py|
   optmem-gates|jev`, `memory.eval|AgenticMemory|LongMemory|amem`, etc.
   Run against: `memo recall` (real store), `gates.py recall`/`find`
   (budgeted + adaptive variants — the actual production path), amem
   `search`/`traverse` where a regex maps to a pattern query.
2. **NL queries** — `q` field, run against: amem `text-search` +
   `hybrid-search`, longmemory `recall` modes strict/historical/
   associative/grounded/multilingual, and `gates.py recall/find` (which
   converts NL → term alternation internally).

Derived from real usage: `~/.config/devin/AGENTS.md` documents
`memo recall <regex>` "searches every memory, word for word" and
`memo zoom <a-b>` tree descent; skills use `memo recall <topic-regex>`
at session start; `gates.py` `as_regex()`/`recall_budgeted()`/`find()`
are the deployed recall path. No literal regex corpus exists in shell
history — the query set above was built from actual memory topics
(credit_risk ×17, fleet ×9, no-reset-ab, LEANN ×7, Olist, MiniCPM,
llama-serve, memory-eval) so every query has real hits to find.

## Blocked steps (need :8080)

1. **LLM extraction eval** — feed raw session-note batches to the :8080
   model, have it emit structured memories, ingest each engine's output,
   compare graph quality (`amem stats/quality/traverse`, LM world list,
   memo note count). Scripted in `tier1-eval.py`.
2. **amem MCP end-to-end** — `agentic-memory-mcp serve -m real-corpus.amem`
   over stdio; exercise remember/recall/search tools from an MCP client.
3. **longmemory `answer_from_evidence`** — cited-answer generation with a
   `generate()` adapter pointed at `http://127.0.0.1:8080/v1/chat/completions`.
4. **Scoring vs `results.json` baseline** — Tier-0 synthetic numbers for
   comparison; write `results-tier1.json`.

Run everything with: `cd ~/projects/memory-eval && ./tier1-run.sh`
(fails fast if :8080/health doesn't answer).

## 2026-12-11 — Tier-0 additions: okf-agent-memory + memory-os (lexical paths)

Same 243-memory real corpus, same 15 queries/expect lists, engines added to
results-real.json:

- **okf-bm25**: OKF v0.3 bundle (`okf-bundle/`, one concept per memory,
  optmem_id in frontmatter), `okf search --json` BM25, binary v0.9.2.
  r@1 .800 / r@5 .933 / mrr .852. Latency ~186ms is per-process spawn;
  BM25 itself is sub-ms (MCP server mode would amortize).
- **mos-fts**: memory-os `scripts/local_memory.py` lexical-only path —
  FTS5 over one .md per memory (`mos-local/wiki/`), no Docker/Qdrant/
  embeddings needed. r@1 .867 / r@5 .933 / mrr .890 at <1ms/query.

NOT tested (need infra we don't want to disturb during the seq run):
memory-os semantic path (Qdrant+embedding endpoint — would compete with
:8080) and the full memory-os stack (Docker Redis+Qdrant+worker, Hermes
Agent, LLM extraction). okf has no vector path by design (BM25+graph).

Reading: at lexical level mos-fts ~= amem-text; okf-bm25 a notch below.
The differentiator for both is what their *full* stacks add on top
(curated wiki, fabric recall, graph links) — that needs the heavy path.

## 2026-12-11 — mos-semantic real-corpus test + architecture decision

**Question:** does mos-semantic (embedded Qdrant) beat mos-fts enough
to justify infra? Prior 8-memory T1 sample could not differentiate.

**Method** (`mos-semantic-test.py`, results → `results-mos-semantic.json`):
1. Corpus: `mos-local/wiki/` = 243 OptMem memories as .md; filename
   prefix = optmem id (verified vs real-corpus.jsonl id 0).
2. Env: `MEMORY_OS_LOCAL_ROOT=mos-local`, `EMBEDDING_API_BASE=$CLOUD_BASE_URL`
   (Google OpenAI-compat), `EMBEDDING_MODEL=gemini-embedding-001`,
   `EMBEDDING_DIMS=3072`. Never :8080 — embeddings are remote.
3. Patch: `_request_embeddings` monkeypatched — Google's compat API
   omits `index` on data item 0 → upstream `sorted(key='index')`
   KeyErrors. Order-preserving fallback + 429 backoff (retry-after,
   ≤90s, 6 attempts). First run failed at batch 10/31 with HTTP 429;
   embed() cache persisted the 10 good batches → rerun resumed.
4. `sync(lexical_only=False)` → 243 files, **243 vectors, 0 failed**
   (31 embedding batches, ~5min with backoff).
5. Replay: all 15 real-corpus-queries via `lm.search(limit=10)` twice —
   `MEMORY_OS_LOCAL_SEMANTIC_SEARCH=1` (semantic) vs `0` (lexical).
   Hits mapped to optmem ids via `wiki/(\d+)-` source prefix; scored
   r@1/r@5/MRR identically to real-replay.py.

**Results:**

| engine | recall@1 | recall@5 | hit@5 | MRR | avg lat |
|---|---|---|---|---|---|
| mos-semantic | .156 | **.459** | 1.000 | .913 | 155ms |
| mos-fts | .156 | .368 | .933 | .890 | 2ms |

(re-run 2026-12-23 with corrected metrics; pre-fix r@1/r@5 were hit-rates
— semantic .867/1.000, fts .867/.933 map to today's hit@1/hit@5.)

Hit lists differed on 14/15 queries (vector reranking is real, not
noise) but top-1 identical; semantic's edge is recall *depth*.

**Decision:** lexical FTS5 is the default recall layer; semantic is
opt-in only. Rationale: +.067 r@5 / +.023 MRR does not pay 500×
latency + external-API dependency + 429 fragility for an agent-memory
 workload where top-1..3 hits dominate. If a future workload shows
lexical misses on paraphrase queries, `--semantic` is already wired.

**Implemented:** `~/.local/bin/memo-fts` — production derived index
over live OptMem (256 memories): `sync` (LOG.txt→wiki md→FTS5),
`search` (NL recall, `#id` hits), `status`. Vendored
`local_memory.py` at `~/.local/share/optmem-fts/`. Documented in
`docs/systems/optmem/OVERVIEW.md`. OptMem remains canonical store;
no second writable memory adopted (amem/longmemory/mos-full-stack all
rejected: equal lexical retrieval, extra infra, sync drift risk).
