# Agentic-memory benchmark candidates — shortlist for memory-eval T1+

Sourced from arXiv:2604.01707 ("Memory in the LLM Era", PVLDB 2026 —
LoCoMo + LongMemEval + MemoryArena, code at
github.com/Yanchen398/Memory-in-the-LLM-Era) and arXiv:2603.07670
(agent-memory survey). Benchmark details VERIFIED against the
original papers 2026-12-25 — PDFs in `~/papers/`, IDs below.

Selection criteria for OUR stack: OptMem-style text/file memory,
local 4B (llama.cpp, ~3.5 tok/s prompt) + Groq judge quota under
lease, CPU-only inference, append-only eval records.

## Candidates (verified)

| Benchmark | arXiv | What it tests (verified) | Availability | Fit for us | Priority |
|---|---|---|---|---|---|
| **MemoryArena** | 2602.16313 (ICML 2026) | Human-crafted agentic tasks with **interdependent subtasks** across 4 domains: web navigation, preference-constrained planning, progressive information searching, sequential formal reasoning. Memory-Agent-Environment loops: agents distill experience into memory, then use it for later subtasks | memoryarena.github.io | **Highest** — only benchmark coupling memorization with action; paper shows near-saturated LoCoMo agents collapse here (40–60%), i.e. it discriminates exactly our regime | T1 #1 |
| **LongMemEval** | 2410.10813 (ICLR 2025) | 500 questions over scalable chat histories; **five** abilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention. Paper's own finding: commercial assistants drop ~30% on sustained interaction | github.com/xiaowu0162/LongMemEval | High — ability taxonomy maps onto OptMem failure modes (knowledge-update → supersession; temporal → staleness; abstention → false-memory guard). Includes indexing/retrieval/reading framework + optimizations (session decomposition, fact-augmented keys, time-aware query expansion) worth stealing | T1 #2 |
| **LoCoMo** | 2402.17753 | Very long-term conversation: ≤35 sessions, ~300 turns, ~9K tokens avg, human-verified, multimodal (image sharing). Tasks: QA, event summarization, multi-modal dialogue generation | snap-research.github.io/locomo | Medium — human-human chat, no agentic action; near-saturated by frontier systems (per MemoryArena paper) → weak discrimination for our stack, but cheap baseline arm | Baseline |
| **MemBench** | 2506.21605 | 2 memory levels (**factual vs reflective**) × 2 scenarios (**participation vs observation**); metrics: effectiveness, efficiency, capacity | github.com/import-myself/Membench | Medium-high — factual/reflective split mirrors our `memo note` vs nap-synthesis boundary; tests whether consolidation corrupts facts | T2 |
| **MemoryAgentBench** | 2507.05257 (ICLR 2026) | Four competencies from memory science: **accurate retrieval, test-time learning, long-range understanding, selective forgetting**. Built by transforming long-context datasets into incremental multi-turn format | Datasets + source linked in paper (UCSD/McAuley group) | Medium — **selective forgetting** is the differentiator: directly relevant to our revocation/supersession gap; no existing system masters all four | T2 |

## Corrections vs first draft (pre-download, from training data)

- LongMemEval has **five** core abilities, not six (summarization is a
  task category, not one of the five abilities).
- MemoryAgentBench's fourth competency is **selective forgetting**,
  not "conflict resolution" (my earlier guess).
- All arXiv IDs now verified against abs pages; PDFs downloaded to
  `~/papers/`.

## Notes

- **Dedup**: LoCoMo and LongMemEval appear in BOTH source papers —
  the union is 5 distinct benchmarks, not 7.
- **2604.01707's own method** (hybrid module recombination beating
  SOTA) is vendor-run, self-reported — treat its rankings as
  directional only (see somem.md companion + memory-eval CAVEATS).
- **Adaptation path**: none plug in directly — they assume a
  chat-memory agent loop. Cheapest integration is a thin adapter:
  ingest benchmark session history → `memo note`-style writes (or
  nap), then run their QA/action eval. LongMemEval's per-ability
  breakdown gives free diagnostic granularity; its indexing/
  retrieval/reading decomposition is a ready-made ablation scaffold.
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
