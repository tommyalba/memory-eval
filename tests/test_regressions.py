#!/usr/bin/env python3
"""Regression + property tests for memory-eval bugs (see CAVEATS.md).

Each test names the bug it locks down. Stdlib only — seeded generative
properties, no hypothesis dependency (same pattern as
no-reset-ab/tests/property_invariants.py).

Bug -> test map:
  recall@k mislabeled as hit-rate (CAVEATS, FIXED 2026-12-23)
      -> TestMetricInvariants: recall@10 <= cov, hit@k monotone,
         bounds [0,1], exact brute-force agreement, over 200 seeds.
  hit@k computed on unordered memo recall output (commit 4865d90)
      -> TestMetricInvariants covers cov semantics; unordered arms
         must be read via cov, never hit@k (documented in
         query_metrics docstring).
  longmemory turn_id extracted from wrong JSON path (commit 78d3b5c)
      -> TestTurnIdSchemaContract: every lm hit id must match the
         corpus turn_id format AND exist in that qid's corpus; a
         schema/path regression yields empty or foreign hits.
  privacy: raw memory text in results JSONs (CAVEATS, FIXED
      2026-12-23 in tier1-eval.py)
      -> TestPrivacyNoRawContent: banned keys must not hold content
         strings. KNOWN_STALE holds pre-fix artifacts pending the
         :8080-blocked tier1 rerun — shrink it, never grow it.
  metric aggregation on empty/degenerate arms (mos-semantic guard)
      -> TestScoreAggregation: score() over zero-hit rows yields 0,
         never NaN; n_expect=0 rows are excluded.
  corpus ordering/turn-boundary corruption (bench-lme-ingest fixes)
      -> TestCorpusIntegrity: unique well-formed turn_ids, contiguous
         per-session indices in file order.

Run: python3 tests/test_regressions.py        (unittest, verbose)
"""
import glob
import importlib.util
import json
import os
import random
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench-lme")


def _load(mod_name, fname):
    spec = importlib.util.spec_from_file_location(
        mod_name, os.path.join(ROOT, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPLAY = _load("bench_lme_replay_engines", "bench-lme-replay-engines.py")

TURN_ID_RE = re.compile(r"^\w+:\d+:[^:\s]+:\d+$")  # qid:session_pos:sid:turn_idx


class TestMetricInvariants(unittest.TestCase):
    """Locks down the recall@k-vs-hit@k mislabel and cov semantics."""

    def _brute(self, expect, hits):
        """Independent reference: last-occurrence rank like rank_pos."""
        pos = {t: i for i, t in enumerate(hits)}
        exp = set(expect)
        out = {"n_expect": len(exp), "n_hits": len(hits)}
        if not exp:
            return out
        for k in (1, 3, 5, 10):
            out[f"hit@{k}"] = int(any(pos.get(t, 10**9) < k for t in exp))
        best = min(pos.get(t, 10**9) for t in exp)
        out["mrr"] = (1.0 / (best + 1)) if best < 10**9 else 0.0
        out["recall@10"] = sum(
            pos.get(t, 10**9) < 10 for t in exp) / len(exp)
        out["cov"] = sum(t in pos for t in exp) / len(exp)
        return out

    def test_seeded_properties(self):
        rng = random.Random(20261225)
        for trial in range(200):
            n_exp = rng.choice([0, 1, 2, 5, 17, 40])
            universe = [f"t{i}" for i in range(rng.randint(5, 80))]
            expect = set(rng.sample(universe, min(n_exp, len(universe))))
            # hits: random subset of universe, possibly with duplicates,
            # possibly empty; sometimes all of universe (full-ranking arm).
            pool = universe if rng.random() < 0.3 else \
                rng.sample(universe, rng.randint(0, len(universe)))
            hits = [rng.choice(pool) for _ in range(rng.randint(0, 60))] \
                if pool else []
            got = REPLAY.query_metrics(expect, hits)
            ref = self._brute(expect, hits)
            for k in ("n_expect", "n_hits", "hit@1", "hit@3", "hit@5",
                      "hit@10", "mrr", "recall@10", "cov"):
                if k in ref:
                    self.assertAlmostEqual(
                        got[k], ref[k], places=9,
                        msg=f"trial {trial} key {k}: {got} vs {ref}")
                else:
                    self.assertNotIn(k, got)
            if expect:
                self.assertLessEqual(got["recall@10"], got["cov"] + 1e-9)
                self.assertLessEqual(got["cov"], 1.0)
                self.assertLessEqual(got["hit@1"], got["hit@3"])
                self.assertLessEqual(got["hit@3"], got["hit@5"])
                self.assertLessEqual(got["hit@5"], got["hit@10"])
                for k in ("hit@1", "hit@3", "hit@5", "hit@10",
                          "recall@10", "cov", "mrr"):
                    self.assertGreaterEqual(got[k], 0.0)
                    self.assertLessEqual(got[k], 1.0)

    def test_unordered_coverage_is_primary(self):
        # Regression for the 4865d90 bug: memo recall returns file-order,
        # not ranked hits — expect turns at positions 26/38 were real
        # retrievals counted as misses. cov must see them; hit@k may not.
        expect = {"e1", "e2", "e3"}
        hits = [f"noise{i}" for i in range(30)] + ["e1", "e2", "e3"]
        m = REPLAY.query_metrics(expect, hits)
        self.assertEqual(m["cov"], 1.0)
        self.assertEqual(m["hit@10"], 0)
        self.assertEqual(m["recall@10"], 0.0)


class TestScoreAggregation(unittest.TestCase):
    def test_empty_and_zero_hit_arms(self):
        # score() must not NaN or inflate on degenerate arms.
        rows = [{"qid": "q1", "arm": "x", "question_type": "t",
                 "n_expect": 3, "n_hits": 0,
                 "hit@1": 0, "hit@3": 0, "hit@5": 0, "hit@10": 0,
                 "mrr": 0.0, "recall@10": 0.0, "cov": 0.0}]
        out = REPLAY.score({"x": rows})["x"]
        for k, v in out.items():
            if isinstance(v, float):
                self.assertFalse(v != v, f"NaN in {k}")  # NaN check
        self.assertEqual(out["hit@10"], 0.0)
        # n_expect=0 rows are excluded from measurable set
        rows.append({"qid": "q2", "arm": "x", "question_type": "t",
                     "n_expect": 0, "n_hits": 5})
        out = REPLAY.score({"x": rows})["x"]
        self.assertEqual(out["n"], 1)


@unittest.skipUnless(os.path.isdir(os.path.join(BENCH, "lm")), "no lm dbs")
class TestTurnIdSchemaContract(unittest.TestCase):
    """Locks down the 78d3b5c bug: turn_id lives at node.metadata.* —
    a wrong extraction path yields zero hits everywhere."""

    def _corpus_ids(self, qid):
        path = os.path.join(BENCH, "corpus", f"{qid}.jsonl")
        if not os.path.exists(path):
            self.skipTest(f"no corpus for {qid}")
        return {json.loads(l)["turn_id"]
                for l in open(path) if l.strip()}

    def test_lm_hits_are_valid_corpus_turn_ids(self):
        files = sorted(glob.glob(os.path.join(BENCH, "lm-*-hits.json")))
        if not files:
            self.skipTest("no lm hits files yet (pre-replay)")
        for f in files:
            data = json.load(open(f))
            total = 0
            for qid, v in data.items():
                hits = v.get("hits", []) if isinstance(v, dict) else []
                total += len(hits)
                valid = self._corpus_ids(qid)
                for h in hits:
                    self.assertRegex(h, TURN_ID_RE,
                                     f"{os.path.basename(f)}:{qid}")
                    self.assertTrue(h.startswith(qid + ":"),
                                    f"cross-qid hit {h} in {qid}")
                    self.assertIn(h, valid,
                                  f"{h} not in corpus {qid}")
            # The path bug produced ALL-empty hits; require signal.
            self.assertGreater(total, 0,
                               f"{os.path.basename(f)}: zero hits total")


@unittest.skipUnless(os.path.isdir(os.path.join(BENCH, "corpus")),
                     "no corpus")
class TestCorpusIntegrity(unittest.TestCase):
    """Locks down the bench-lme-ingest ordering/boundary fixes."""

    def test_turn_ids_unique_and_wellformed(self):
        for path in sorted(glob.glob(os.path.join(BENCH, "corpus",
                                                  "*.jsonl"))):
            qid = os.path.basename(path)[:-len(".jsonl")]
            seen = set()
            sess_idx = {}
            with open(path) as f:
                for ln, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    t = json.loads(line)
                    tid = t["turn_id"]
                    self.assertRegex(tid, TURN_ID_RE,
                                     f"{qid}:{ln} bad turn_id {tid}")
                    self.assertTrue(tid.startswith(qid + ":"))
                    self.assertNotIn(tid, seen,
                                     f"{qid}:{ln} duplicate {tid}")
                    seen.add(tid)
                    # turn_id = qid:session_pos:sid:turn_idx —
                    # session_pos is unique per haystack position even
                    # when sid repeats (the 58bf7951 dup-session bug).
                    parts = tid.split(":")
                    spos, sidx = parts[1], int(parts[3])
                    self.assertEqual(
                        sess_idx.get(spos, 0), sidx,
                        f"{qid}:{ln} session pos {spos} idx {sidx} "
                        f"out of order")
                    sess_idx[spos] = sidx + 1


# Pre-fix artifacts still containing raw memory text. They are
# gitignored and pending the :8080-blocked tier1 rerun; the code fix
# is in tier1-eval.py. DO NOT add files here — regenerate instead.
KNOWN_STALE_PRIVACY = {
    "results-tier1-extract.json",   # pre-fix: per_engine.*.top text
    "results-tier1-mcp.json",        # pre-fix: result_preview content
}
BANNED_KEYS = {"top", "result_preview", "preview", "answer", "raw",
               "content", "snippet", "excerpt", "text"}


def _privacy_violations(obj, path=""):
    """Yield (path, key, preview) for banned keys holding content."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if k in BANNED_KEYS:
                vals = v if isinstance(v, list) else [v]
                for item in vals:
                    if isinstance(item, str) and len(item) > 100:
                        yield p, k, item[:80]
            yield from _privacy_violations(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _privacy_violations(v, f"{path}[{i}]")


class TestArtifactMetricBounds(unittest.TestCase):
    """Universal invariant across EVERY results-*.json: metric fields,
    when present, stay in [0,1] and hit@k is monotone. Catches metric
    regressions in any scorer, not just bench-lme."""

    def test_all_results_files(self):
        files = glob.glob(os.path.join(ROOT, "results-*.json")) + \
            glob.glob(os.path.join(BENCH, "results-*.json"))
        self.assertTrue(files)
        checked = 0
        for path in files:
            data = json.load(open(path))

            def walk(o):
                nonlocal checked
                if isinstance(o, dict):
                    if "hit@1" in o and "hit@10" in o:
                        checked += 1
                        hits = [o.get(f"hit@{k}") for k in
                                (1, 3, 5, 10)]
                        for h in hits:
                            if h is not None:
                                self.assertTrue(
                                    0.0 <= h <= 1.0,
                                    f"{path}: hit out of bounds {o}")
                        present = [h for h in hits if h is not None]
                        self.assertEqual(
                            present, sorted(present),
                            f"{path}: hit@k not monotone {o}")
                    for k in ("recall@10", "cov", "mrr"):
                        if k in o and isinstance(o[k], (int, float)):
                            self.assertTrue(
                                0.0 <= o[k] <= 1.0,
                                f"{path}: {k}={o[k]} out of bounds")
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            walk(data)
        self.assertGreater(checked, 0, "no rows with hit@k found")


class TestPrivacyNoRawContent(unittest.TestCase):
    def test_results_files_hold_no_raw_memory_text(self):
        files = glob.glob(os.path.join(ROOT, "results-*.json")) + \
            glob.glob(os.path.join(BENCH, "results-*.json"))
        stale_found = set()
        for path in files:
            base = os.path.basename(path)
            data = json.load(open(path))
            viol = list(_privacy_violations(data))
            if base in KNOWN_STALE_PRIVACY:
                stale_found.add(base)
                continue  # documented pre-fix artifact
            self.assertEqual(
                viol, [],
                f"{base}: raw content keys present: "
                f"{[v[:2] for v in viol[:5]]}")
        # Guard against the exception list rotting: stale files must
        # still exist (else the exception is dead weight) — but do not
        # fail if a rerun already cleaned them.
        for stale in KNOWN_STALE_PRIVACY - stale_found:
            self.assertFalse(
                os.path.exists(os.path.join(ROOT, stale)),
                f"{stale} regenerated clean — remove it from "
                f"KNOWN_STALE_PRIVACY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
