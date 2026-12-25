#!/usr/bin/env python3
"""Implicit-invariant catalog for memory-eval (invariant-mining skill).

These are assumptions the pipeline makes but never stated. Each test
names the invariant; a failure is a NEW bug -> route through
bug-to-property-test (fix + encode + document in CAVEATS/findings).

Catalog (boundary -> invariant):

  exporter -> corpus/queries      I-E1 export is deterministic per seed
                                  I-E2 corpus <-> queries.json bijection
                                  (no orphan corpus files — the
                                  seed-0/seed-42 stale-ingest bug)
  corpus turn records             I-C1 turn schema complete:
                                  turn_id format, qid==filename,
                                  role in {user,assistant}, parseable
                                  date, non-empty text
  queries -> corpus               I-R1 referential integrity:
                                  every expect_turn_id exists in its
                                  qid's corpus (both directions of
                                  the join checked)
  ingest -> engine stores         I-I1 memo map.json values resolve to
                                  corpus turn_ids; keys unique
  replay -> results artifacts     I-M1 results-engines rows agree with
                                  queries.json (n_expect, qid set)
  real-corpus pipeline            I-RC1 real-corpus.jsonl: unique ids,
                                  unique texts (text2id collision
                                  guard), expect ids resolve
  producer -> consumer contract   I-D1 re-export reproduces identical
                                  queries.json + corpus (determinism)

Run: python3 tests/test_invariants.py
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench-lme")
CORPUS = os.path.join(BENCH, "corpus")
QUERIES = os.path.join(BENCH, "queries.json")

TURN_ID_RE = re.compile(r"^\w+:\d+:[^:\s]+:\d+$")  # qid:pos:sid:idx
DATE_RE = re.compile(r"^\d{4}/\d{2}/\d{2} ")
ROLES = {"user", "assistant"}


def load_queries():
    return json.load(open(QUERIES))


def corpus_turn_ids(qid):
    path = os.path.join(CORPUS, f"{qid}.jsonl")
    if not os.path.exists(path):
        return None
    return [json.loads(l) for l in open(path) if l.strip()]


class TestExportBijection(unittest.TestCase):
    """I-E2: corpus files and queries.json must be the same set —
    orphan corpora get ingested and scored as phantom questions."""

    @unittest.skipUnless(os.path.isdir(CORPUS), "no corpus")
    def test_corpus_query_bijection(self):
        qids = {q["qid"] for q in load_queries()}
        files = {os.path.basename(f)[:-6]
                 for f in glob.glob(os.path.join(CORPUS, "*.jsonl"))}
        self.assertEqual(files, qids,
                         f"orphans: {sorted(files - qids)[:5]} "
                         f"missing: {sorted(qids - files)[:5]}")


class TestTurnSchema(unittest.TestCase):
    """I-C1: every corpus turn satisfies the producer contract."""

    @unittest.skipUnless(os.path.isdir(CORPUS), "no corpus")
    def test_turn_fields(self):
        n = 0
        for path in glob.glob(os.path.join(CORPUS, "*.jsonl")):
            qid = os.path.basename(path)[:-6]
            for ln, line in enumerate(open(path), 1):
                if not line.strip():
                    continue
                n += 1
                t = json.loads(line)
                self.assertRegex(t["turn_id"], TURN_ID_RE,
                                 f"{qid}:{ln}")
                self.assertTrue(t["turn_id"].startswith(qid + ":"))
                self.assertEqual(t["qid"], qid, f"{qid}:{ln} qid field")
                self.assertEqual(t["session_id"],
                                 t["turn_id"].split(":")[2],
                                 f"{qid}:{ln} session_id/turn_id drift")
                self.assertIn(t["role"], ROLES, f"{qid}:{ln}")
                self.assertRegex(t["date"], DATE_RE, f"{qid}:{ln}")
                self.assertTrue(t["text"].strip(), f"{qid}:{ln} empty")
                self.assertIsInstance(t["has_answer"], bool,
                                      f"{qid}:{ln}")
        self.assertGreater(n, 10000, "suspiciously small corpus")

    @unittest.skipUnless(os.path.isdir(CORPUS), "no corpus")
    def test_query_schema(self):
        for q in load_queries():
            self.assertTrue(q["question"].strip(), q["qid"])
            self.assertTrue(q["question_type"], q["qid"])
            self.assertTrue(os.path.exists(
                os.path.join(CORPUS, q["qid"] + ".jsonl")), q["qid"])


class TestReferentialIntegrity(unittest.TestCase):
    """I-R1: expect ids must resolve inside their own corpus — the
    join that scoring silently depends on."""

    @unittest.skipUnless(os.path.isdir(CORPUS), "no corpus")
    def test_expect_ids_resolve(self):
        checked = 0
        for q in load_queries():
            turns = corpus_turn_ids(q["qid"])
            if turns is None:
                self.fail(f"query {q['qid']} has no corpus file")
            valid = {t["turn_id"] for t in turns}
            for e in q["expect_turn_ids"]:
                checked += 1
                self.assertIn(e, valid,
                              f"{q['qid']}: expect {e} not in corpus")
        self.assertGreater(checked, 50, "too few expect ids checked")

    @unittest.skipUnless(os.path.exists(os.path.join(
            ROOT, "real-corpus.jsonl")), "no real corpus")
    def test_real_corpus_integrity(self):
        rows = [json.loads(l) for l in
                open(os.path.join(ROOT, "real-corpus.jsonl"))
                if l.strip()]
        ids = [r["id"] for r in rows]
        texts = [r["text"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)), "duplicate corpus ids")
        # text2id dict in real-replay.py collapses duplicate texts to
        # one id — a dup silently mis-attributes lm hits.
        self.assertEqual(len(texts), len(set(texts)),
                         "duplicate corpus texts break text2id")
        valid = set(ids)
        qs = json.load(open(os.path.join(
            ROOT, "real-corpus-queries.json")))
        for q in qs:
            self.assertTrue(q["q"].strip() or q.get("regex"),
                            f"query {q['id']} has no text")
            for e in q.get("expect", []):
                self.assertIn(e, valid,
                              f"query {q['id']} expect {e} missing")


class TestMemoMapIntegrity(unittest.TestCase):
    """I-I1: memo/<qid>/map.json (#id -> turn_id) must resolve into
    the corpus — memo hits are only as good as this join."""

    @unittest.skipUnless(os.path.isdir(os.path.join(BENCH, "memo")),
                         "no memo stores")
    def test_map_values_resolve(self):
        checked = 0
        for mdir in glob.glob(os.path.join(BENCH, "memo", "*")):
            qid = os.path.basename(mdir)
            mp = os.path.join(mdir, "map.json")
            if not os.path.exists(mp):
                continue
            mapping = json.load(open(mp))
            self.assertEqual(len(mapping), len(set(mapping.values())),
                             f"{qid}: duplicate turn_id values")
            valid = {t["turn_id"] for t in corpus_turn_ids(qid) or []}
            for k, v in mapping.items():
                checked += 1
                self.assertIn(v, valid,
                              f"{qid}: map {k}->{v} not in corpus")
        self.assertGreater(checked, 100, "too few mappings checked")


class TestResultsArtifactConsistency(unittest.TestCase):
    """I-M1: results-engines.json rows must agree with queries.json —
    a row for a nonexistent qid or wrong n_expect means the scorer
    read a different corpus than the exporter wrote."""

    @unittest.skipUnless(os.path.exists(os.path.join(
            BENCH, "results-engines.json")), "no engine results")
    def test_rows_match_queries(self):
        queries = {q["qid"]: q for q in load_queries()}
        data = json.load(open(os.path.join(BENCH, "results-engines.json")))
        rows = data.get("rows", [])
        self.assertTrue(rows, "empty rows")
        for r in rows:
            q = queries.get(r["qid"])
            self.assertIsNotNone(q, f"row qid {r['qid']} not in queries")
            self.assertEqual(r["n_expect"], len(q["expect_turn_ids"]),
                             f"{r['qid']} n_expect mismatch")
            self.assertEqual(r["question_type"], q["question_type"])


class TestExportDeterminism(unittest.TestCase):
    """I-D1/I-E1: re-export with the same seed reproduces identical
    queries + corpus — catches nondeterminism (dict ordering, RNG
    drift, source mutation) that would silently fork the benchmark."""

    def test_reexport_identical(self):
        if not os.path.exists(os.path.expanduser(
                "~/library-text/code/LongMemEval/data/"
                "longmemeval_s_cleaned.json")):
            self.skipTest("LongMemEval source not present")
        with tempfile.TemporaryDirectory() as d1, \
                tempfile.TemporaryDirectory() as d2:
            env = dict(os.environ, LME_OUT=d1)
            p1 = subprocess.run(
                [sys.executable,
                 os.path.join(ROOT, "bench-lme-export.py"),
                 "--sample", "60", "--seed", "42"],
                env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(p1.returncode, 0, p1.stderr[-300:])
            env["LME_OUT"] = d2
            p2 = subprocess.run(
                [sys.executable,
                 os.path.join(ROOT, "bench-lme-export.py"),
                 "--sample", "60", "--seed", "42"],
                env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(p2.returncode, 0, p2.stderr[-300:])

            def digest(base):
                h = hashlib.sha256()
                q = json.load(open(os.path.join(base, "queries.json")))
                h.update(json.dumps(q, sort_keys=True).encode())
                for f in sorted(glob.glob(os.path.join(
                        base, "corpus", "*.jsonl"))):
                    h.update(os.path.basename(f).encode())
                    h.update(open(f, "rb").read())
                return h.hexdigest()

            self.assertEqual(digest(d1), digest(d2),
                             "re-export not deterministic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
