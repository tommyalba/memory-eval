# CAVEATS — known measurement caveats (peer review 2026-12-23)

Source: codex peer review `.planning/peer-review-codex-2026-12-23.md`
(4 HIGH, 9 MED, 3 LOW). This file records which published/recorded
numbers survive scrutiny and which must not be cited without qualifiers.
Status column: FIXED (code changed 2026-12-23) / DOCUMENTED (disclosed,
not yet remediated) / OPEN.

## Metric definitions

- **`recall@k` was mislabeled before 2026-12-23.** All four scorers
  (`bench.py`, `real-replay.py`, `mos-semantic-test.py`,
  `flat-recall.py`) computed *any-expected-item-in-top-k* — i.e. hit-rate
  / success@k — while naming it recall@k. Queries with many expected
  items got full credit for retrieving one.
  - **FIXED**: `recall@1`/`recall@5` are now true per-item recall
    (mean over queries of |exp ∩ top-k| / |exp|); the old semantics are
    preserved under `hit@1`/`hit@5`.
  - **Consequence**: every `recall@k` number recorded before this date
    (results.json, results-real.json, results-mos-semantic.json,
    results-flat-recall.json, results-tier0 baselines quoted in
    optmem-v2 ARCHITECTURE.md / real-bench-plan.md) is actually a
    **hit-rate**, not recall. Do not compare old recall@k values against
    new ones. On the synthetic bench the gap is small (memo hit@5 0.75
    vs recall@5 0.725; longmemory 1.0 both) because expect sets are
    mostly singletons — but on real-corpus queries with multi-item
    expect sets the gap can be large. **Re-run before citing.**
- **`memo-regex` / `memo-words` arms are oracle arms** — expect ids are
  OptMem's own id space and queries were authored against memo recall
  output. They measure self-consistency, not engine quality.
  **DOCUMENTED** in real-replay.py output (`label_provenance` field).
  Exclude memo-* arms from cross-engine comparisons; only
  amem-*/lm-*/mos-* arms are (semi-)independent — and even those share
  the OptMem-derived label set, so all T0 real-corpus numbers are
  **upper-bound-ish**: labels favor whichever engine's id space defined
  them. Independent label adjudication is OPEN.
- **MRR** is well-defined only per first-relevant-rank; duplicate hits
  and multi-item expect sets are not specially handled. Minor.

## Infrastructure validity

- **FIXED (bench.py, real-replay.py)**: subprocess return codes are now
  checked. Ingest failures invalidate the whole arm; per-query failures
  are marked `infra_error`, excluded from metrics, and disclosed as
  `infra_errors`/`n_valid` in scores. First live run caught amem 3/63
  add failures → arm correctly invalidated (previously would have been
  silently scored on a partial corpus).
- **OPEN**: `flat-recall.py` does not yet check sqlite errors beyond
  OperationalError→empty; `tier1-eval.py` ingest paths (amem create/add,
  longmemory sync) still don't validate per-item counts — a partial
  tier1 corpus can still produce apparently comparable numbers.
- **OPEN**: LongMemory latency in real-replay is process-batched
  (`lat_ms: 0` per query) — `avg_lat_ms` for lm-* arms is meaningless;
  ignore it in comparisons.

## Privacy

- **FIXED (tier1-eval.py)**: per-engine `top` result text replaced with
  `top_ids`/`n_hits`; MCP `result_preview` content replaced with
  `result_len`/`result_ok`; evidence `answer` body dropped from
  results-tier1-evidence.json (wiring verdict kept).
- All `results-*.json`, `real-corpus*`, `lm-*.json`, engine stores are
  gitignored. Residual risk: content can still reach terminal/job logs
  — treat any captured stdout of these scripts as private.
- **OPEN**: judge `reason` strings in optmem-eval results-b2/b3.jsonl
  may quote memory text (gitignored; adjudication payload — do not
  paste into commits/docs).

## Known non-independent comparisons

- `flat-recall.py` vs `real-replay.py` arms differ in query conversion
  (OR-token FTS5 query vs raw NL) and top-k — they are end-to-end system
  comparisons, NOT a TREE-isolation ablation. **DOCUMENTED**; do not
  cite the delta as a TREE effect.
- Tier-1 extraction has no gold labels or blinded scoring — it
  demonstrates wiring, not extraction quality. **DOCUMENTED** (was
  already noted in code; now explicit here).
- Engine tie-breaking is unspecified except flat-recall (rowid);
  rank-boundary ties can move items across k. **OPEN** — report
  tie-sensitive uncertainty if conclusions hinge on rank boundaries.

## What survives

- Directional T0 ordering on the synthetic bench (longmemory > memo >
  amem) is probably robust — the metric bug compresses differences
  toward hit-rate, and arms were fully ingested in the last clean run.
- mos-semantic vs mos-fts A/B shares corpus+queries+settings — its
  *relative* comparison is the most methodologically sound number in
  the repo, modulo the new empty-semantic-arm guard.
- Everything above the T0 tier (tier1 extraction quality, evidence
  grounding) is smoke-level only — no quality claims are supported.
