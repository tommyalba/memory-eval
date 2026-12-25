# Agentic-memory benchmark candidates — shortlist for memory-eval T1+

Sourced from arXiv:2604.01707 ("Memory in the LLM Era", PVLDB 2026 —
LoCoMo + LongMemEval + MemoryArena, code at
github.com/Yanchen398/Memory-in-the-LLM-Era) and arXiv:2603.07670
(agent-memory survey — LoCoMo, MemBench, MemoryAgentBench,
MemoryArena). Compiled 2026-12-25.

Selection criteria for OUR stack: OptMem-style text/file memory,
local 4B (llama.cpp, ~3.5 tok/s prompt) + Groq judge quota under
lease, CPU-only inference, append-only eval records.

## Candidates

| Benchmark | What it tests | Format | Fit for us | Priority |
|---|---|---|---|---|
| **MemoryArena** (He et al. 2026, arXiv:2602.16313) | Agent memory in **interdependent multi-session agentic tasks**, 4 domains; actions in session N constrain session N+1 | Agentic task episodes + memory | **Highest** — closest to no-reset-ab's session-carryover regime; documented to collapse LoCoMo-saturated models to 40–60%, i.e. it discriminates exactly where we measure | T1 candidate #1 |
| **LongMemEval** (Wu et al.) | 500 QA over ~115k-token chat histories; 6 abilities: info extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention, summarization | Chat history → QA with reference answers | High — public, widely used, ability taxonomy maps cleanly onto OptMem failure modes (supersession → knowledge-update questions; staleness → temporal). Already referenced in hindsight-companion eval row | T1 candidate #2 |
| **LoCoMo** (Maharana et al. 2024) | Very long conversations (≤35 sessions, 300+ turns, 9–16k tok); QA categories incl. multi-hop, temporal, open-domain | Dialogue corpus + QA | Medium — human-human chat, not agentic action; near-saturated by frontier models per 2604.01707, so less discriminative for our 4B/local stack — but cheap to run as a baseline arm | Baseline arm |
| **MemBench** (Tan et al. 2025, ACL Findings) | Separates **factual vs reflective** memory; participation vs observation modes | Constructed memory episodes + queries | Medium-high — the factual/reflective split is exactly our `memo note` (factual) vs nap/recall-synthesis (reflective) boundary; good for testing whether consolidation corrupts facts | T2 candidate |
| **MemoryAgentBench** (Hu et al. 2025) | Four cognitive competencies (accurate retrieval, test-time learning, long-range understanding, conflict resolution — verify exact list in paper) | Agentic memory tasks | Medium — "no current system masters all four" implies headroom; conflict-resolution competency overlaps our supersession-mrp gap | T2 candidate |

## Notes

- **Dedup**: LoCoMo and LongMemEval appear in BOTH source papers —
  the union is 5 distinct benchmarks, not 7.
- **2604.01707's own method** (hybrid module recombination beating
  SOTA) is vendor-run, self-reported — treat its rankings as
  directional only (see somem.md companion + memory-eval CAVEATS).
- **Adaptation path**: none of these plug into our harness directly —
  they assume a chat-memory agent loop. Cheapest integration is a
  thin adapter: ingest benchmark session history → `memo note`-style
  writes (or nap), then run their QA/action eval. LongMemEval's
  per-ability breakdown gives free diagnostic granularity.
- **Blocked on**: same constraint as real-bench-plan.md — LLM steps
  need :8080 or Groq quota; the lease currently prioritizes
  no-reset-ab/optmem arms. Retrieval-only replay (no LLM) can be
  built CPU-only ahead of that.

## Recommended next step

Pull **MemoryArena** task definitions first (agentic, most
discriminative, validates our core premise), then **LongMemEval**
for its ability taxonomy. Both need an ingest→memory→answer adapter;
scoping that adapter is the real work item, not the benchmarks
themselves.
