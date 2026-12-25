#!/usr/bin/env python3
"""LongMemEval retrieval-only replay — lexical baseline (CPU, no LLM).

For each question in bench-lme/queries.json, score every turn in its
per-question corpus with BM25-lite (stdlib only) against the question
text, then measure whether the benchmark's `has_answer` turns surface
in the top-k. This is the floor every real engine must beat — and it
validates that the exported corpus + ground truth are usable before
any memory engine is wired in.

Abstention questions (`*_abs`) have no answer-bearing turns by
design; they are excluded from recall metrics and reported
separately (a retrieval system SHOULD return low-scoring junk for
them — fabricating relevance is the failure mode they test).

Output: bench-lme/results-lexical.json + printed summary.
"""
import json, math, os, re, sys
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "bench-lme")
CORPUS_DIR = os.path.join(BENCH, "corpus")
TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokens(text):
    return TOKEN_RE.findall(text.lower())

def bm25_rank(question, docs, k1=1.2, b=0.75):
    """docs: list of token lists. Returns ranked indices by BM25."""
    q_terms = tokens(question)
    n = len(docs)
    if n == 0:
        return []
    dl = [len(d) for d in docs]
    avgdl = sum(dl) / n or 1.0
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q_terms:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * (tf[t] * (k1 + 1)) / \
                 (tf[t] + k1 * (1 - b + b * dl[i] / avgdl))
        scores.append((s, i))
    scores.sort(key=lambda x: -x[0])
    return [i for _, i in scores]

def main():
    queries = json.load(open(os.path.join(BENCH, "queries.json")))
    ks = [1, 3, 5, 10]
    per_type = {}
    all_rows = []
    for q in queries:
        qid = q["qid"]
        path = os.path.join(CORPUS_DIR, f"{qid}.jsonl")
        turns = [json.loads(l) for l in open(path)]
        docs = [tokens(t["text"]) for t in turns]
        ranking = bm25_rank(q["question"], docs)
        rank_pos = {turns[i]["turn_id"]: r for r, i in
                    enumerate(ranking)}
        expect = set(q["expect_turn_ids"])
        is_abs = qid.endswith("_abs")
        row = {"qid": qid, "question_type": q["question_type"],
               "abstention": is_abs, "n_turns": len(turns),
               "n_expect": len(expect)}
        if expect:
            best = min(rank_pos.get(t, 10**9) for t in expect)
            for k in ks:
                row[f"hit@{k}"] = int(any(
                    rank_pos.get(t, 10**9) < k for t in expect))
            row["best_rank"] = best if best < 10**9 else None
            row["recall@10"] = sum(
                1 for t in expect
                if rank_pos.get(t, 10**9) < 10) / len(expect)
            row["mrr"] = (1.0 / (best + 1)) if best < 10**9 else 0.0
        else:
            # abstention: report top score as a fabrication-risk probe
            row["top_score"] = ranking and bm25_rank(
                q["question"], docs)[0] is not None
        per_type.setdefault(q["question_type"], []).append(row)
        all_rows.append(row)

    def agg(rows):
        measurable = [r for r in rows if r["n_expect"] > 0]
        if not measurable:
            return None
        out = {"n": len(measurable)}
        for k in ks:
            out[f"hit@{k}"] = round(
                sum(r[f"hit@{k}"] for r in measurable)
                / len(measurable), 3)
        out["mrr"] = round(
            sum(r["mrr"] for r in measurable) / len(measurable), 3)
        out["recall@10"] = round(
            sum(r["recall@10"] for r in measurable)
            / len(measurable), 3)
        return out

    summary = {"engine": "lexical-bm25", "sample": len(queries),
               "by_type": {t: agg(r) for t, r in per_type.items()},
               "overall": agg(all_rows)}
    with open(os.path.join(BENCH, "results-lexical.json"), "w") as f:
        json.dump({"summary": summary, "rows": all_rows}, f, indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
