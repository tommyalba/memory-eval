#!/usr/bin/env python3
"""B4 no-TREE counterfactual: flat lexical recall with NO OptMem TREE /
consolidation — raw memory lines only, indexed by SQLite FTS5 BM25.

Answers: "what does the TREE actually buy downstream?" Compares against the
engine results in results-real.json (amem, longmemory, memo-words ...).

Arms:
  flat-fts5        real-corpus.jsonl (gitignored, 243 real memories)
                   x real-corpus-queries.json (15 queries, {id,regex,q,expect})
  flat-fts5-synth  corpus.json (63 items) x queries.json (20 queries,
                   {q,expect}); corpus index == expect id, same mapping as
                   bench.py (text2id over enumerate position).

Query conversion mirrors real-replay.py words_alt(): NL -> word tokens
([A-Za-z0-9]+, len>2), then each token is quoted and OR'ed for FTS5.
No memory text is ever printed — only ids/metrics.

Writes results-flat-recall.json (gitignored: real-corpus derived).
"""
import json, os, re, sqlite3, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results-flat-recall.json")
REAL_CORPUS = os.path.join(ROOT, "real-corpus.jsonl")
REAL_QUERIES = os.path.join(ROOT, "real-corpus-queries.json")
SYNTH_CORPUS = os.path.join(ROOT, "corpus.json")
SYNTH_QUERIES = os.path.join(ROOT, "queries.json")


def fts5_query(nl):
    """NL -> safe FTS5 MATCH expression: quoted words OR'ed.

    Same tokenization as words_alt() in real-replay.py, but instead of a
    regex alternation we build an FTS5 OR query. Each token is double-quoted
    so FTS5 operators/quotes in the source text can't break the syntax
    (tokens are [A-Za-z0-9]+ anyway — quoting is belt-and-suspenders).
    Returns None if no usable terms.
    """
    ws = [w for w in re.findall(r"[A-Za-z0-9]+", nl) if len(w) > 2]
    ws = list(dict.fromkeys(ws))  # dedupe, preserve order
    if not ws:
        return None
    return " OR ".join('"%s"' % w.replace('"', '""') for w in ws)


def build_index(items):
    """items: list of (rowid, text). Returns sqlite conn with FTS5 table."""
    fd, path = tempfile.mkstemp(prefix="flat-recall-", suffix=".db")
    os.close(fd)
    con = sqlite3.connect(path)
    con.execute("CREATE VIRTUAL TABLE mem USING fts5(text)")
    con.executemany("INSERT INTO mem(rowid, text) VALUES (?, ?)", items)
    con.commit()
    return con, path


def fts5_hits(con, q, limit=20):
    """Ranked ids for one query. bm25 via ORDER BY rank; rowid tiebreak for
    determinism (bm25 ties are common on short corpora)."""
    fq = fts5_query(q)
    if fq is None:
        return []
    try:
        rows = con.execute(
            "SELECT rowid FROM mem WHERE mem MATCH ? ORDER BY rank, rowid "
            "LIMIT ?", (fq, limit)).fetchall()
    except sqlite3.OperationalError:
        return []  # degenerate query — treat as no hits, don't crash bench
    return [r[0] for r in rows]


def score_rows(rows):
    """Same metrics as score_all() in real-replay.py:
    recall@1 / recall@5 are TRUE per-item recall; hit@1 / hit@5 keep the
    old any-expected-in-top-k semantics (pre-2026-12-23 "recall@k" was
    actually hit@k — see CAVEATS.md). mrr / avg_lat_ms unchanged."""
    hit1 = hit5 = 0
    r1 = r5 = 0.0
    mrr = 0.0
    lats = []
    for r in rows:
        exp = set(r["expect"])
        hits = r["hits"]
        lats.append(r.get("lat_ms", 0))
        top5 = set(hits[:5])
        if hits and hits[0] in exp:
            hit1 += 1
        if exp & top5:
            hit5 += 1
        if exp:
            r1 += (1.0 if hits and hits[0] in exp else 0.0) / len(exp)
            r5 += len(top5 & exp) / len(exp)
        for rank, h in enumerate(hits):
            if h in exp:
                mrr += 1.0 / (rank + 1)
                break
    n = len(rows)
    return {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
            "hit@1": round(hit1 / n, 3), "hit@5": round(hit5 / n, 3),
            "mrr": round(mrr / n, 3),
            "avg_lat_ms": round(sum(lats) / n, 1)}


def run_arm(name, items, queries, out_rows):
    """items: list of (rowid, text). queries: list of dicts with
    q (str), expect (list). Appends per-query rows, returns score dict."""
    con, path = build_index(items)
    try:
        rows = []
        for i, q in enumerate(queries):
            qid = q.get("id", i)
            t0 = time.time()
            hits = fts5_hits(con, q["q"])
            lat = round((time.time() - t0) * 1000, 1)
            rows.append({"engine": name, "qid": qid, "hits": hits,
                         "lat_ms": lat, "expect": sorted(q["expect"])})
        out_rows.extend(rows)
        return score_rows(rows)
    finally:
        con.close()
        os.unlink(path)


def main():
    results = {"scores": {}, "rows": []}

    # --- real arm (needs gitignored corpus; skip cleanly if absent) ---
    if os.path.exists(REAL_CORPUS) and os.path.exists(REAL_QUERIES):
        corpus = [json.loads(l) for l in open(REAL_CORPUS)
                  if l.strip()]
        queries = json.load(open(REAL_QUERIES))
        items = [(c["id"], c["text"]) for c in corpus]
        results["scores"]["flat-fts5"] = run_arm(
            "flat-fts5", items, queries, results["rows"])
        print("real arm:", len(items), "memories x", len(queries), "queries")
    else:
        print("real arm skipped: corpus/queries not present", file=sys.stderr)

    # --- synthetic arm (public fixtures, same id mapping as bench.py:
    # corpus index == expect id) ---
    corpus = json.load(open(SYNTH_CORPUS))
    queries = json.load(open(SYNTH_QUERIES))
    items = [(i, c["text"]) for i, c in enumerate(corpus)]
    # give synthetic queries stable qids (bench.py keys on q text; we use idx)
    for i, q in enumerate(queries):
        q.setdefault("id", i)
    results["scores"]["flat-fts5-synth"] = run_arm(
        "flat-fts5-synth", items, queries, results["rows"])
    print("synth arm:", len(items), "items x", len(queries), "queries")

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"{'engine':16} {'r@1':>5} {'r@5':>5} {'mrr':>6} {'lat_ms':>8}")
    for eng, s in results["scores"].items():
        print(f"{eng:16} {s['recall@1']:>5} {s['recall@5']:>5} "
              f"{s['mrr']:>6} {s['avg_lat_ms']:>8}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
