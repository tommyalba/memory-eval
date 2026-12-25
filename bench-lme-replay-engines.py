#!/usr/bin/env python3
"""LongMemEval adapter — engine replay (CPU-only, no LLM, no quota).

Scores each engine arm against bench-lme/queries.json using the same
metrics as bench-lme-replay.py (lexical floor). Per-question isolated
stores built by bench-lme-ingest.py.

Arms:
  amem-text    `amem text-search <qid>.amem <question>`   (BM25)
  amem-hybrid  `amem hybrid-search <qid>.amem <question>` (BM25+vec RRF)
  lm-strict    longmemory recall mode=strict (per-q sqlite db)
  lm-assoc     longmemory recall mode=associative
  memo-words   `memo recall <word|alternation>` on scratch MEMORY_DIR
               (NL->regex, the memo-words convention from real-replay)

Hit mapping: amem node id == corpus line index; lm returns turn_id via
metadata; memo #id -> bench-lme/memo/<qid>/map.json.

Abstention (*_abs) questions: no expect turns — reported separately.

Usage: python3 bench-lme-replay-engines.py [--arms amem-text,...]
       [--sample N]
"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "bench-lme")
CORPUS_DIR = os.path.join(BENCH, "corpus")
AMEM = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64", "amem")
MEMO = os.path.expanduser("~/.optmem/memo")
NODE = os.path.expanduser("~/.nvm/versions/node/v26.13.1/bin/node")
if not os.path.exists(NODE):
    import shutil
    NODE = shutil.which("node")

def words_alt(nl):
    ws = [w for w in re.findall(r"[A-Za-z0-9]+", nl) if len(w) > 2]
    return "|".join(ws) if ws else nl

def load_turns(qid):
    return [json.loads(l) for l in
            open(os.path.join(CORPUS_DIR, f"{qid}.jsonl"))]

def amem_hits(qid, q, subcmd):
    path = os.path.join(BENCH, "amem", f"{qid}.amem")
    p = subprocess.run([AMEM, subcmd, path, q],
                       capture_output=True, text=True, timeout=60)
    node_ids = [int(m.group(1)) for m in
                re.finditer(r"Node (\d+)", p.stdout)]
    turns = load_turns(qid)
    return [turns[i]["turn_id"] for i in node_ids if i < len(turns)]

def memo_hits(qid, q):
    mdir = os.path.join(BENCH, "memo", qid)
    mp = os.path.join(mdir, "map.json")
    if not os.path.exists(mp):
        return []
    mapping = json.load(open(mp))
    env = dict(os.environ, MEMORY_DIR=mdir)
    p = subprocess.run([MEMO, "recall", words_alt(q)],
                       capture_output=True, text=True, env=env,
                       timeout=60)
    out = []
    for m in re.finditer(r"^#(\d+)", p.stdout, re.M):
        tid = mapping.get(m.group(1))
        if tid:
            out.append(tid)
    return out

def lm_hits_all(queries, modes):
    """One node process per mode; returns {qid: [turn_id,...]} preserving
    engine rank order."""
    results = {m: {} for m in modes}
    for mode in modes:
        script = f"""
import {{ createMemory }} from 'longmemory';
import {{ readFileSync, writeFileSync, existsSync }} from 'fs';
const queries = JSON.parse(readFileSync('{BENCH}/queries.json','utf8'));
const out = {{}};
for (const q of queries) {{
  const db = '{BENCH}/lm/' + q.qid + '.db';
  if (!existsSync(db)) {{ out[q.qid] = {{error:'no db'}}; continue; }}
  const m = await createMemory({{ store:'sqlite', db_path: db }});
  const r = await m.recall({{ text: q.question, mode: '{mode}', k: 50 }});
  out[q.qid] = {{ hits: (r.items||[]).map(it =>
      it.node?.metadata?.turn_id ?? it.node?.content?.metadata?.turn_id
      ?? it.node?.content?.metadata?.optmem_id ?? null)
      .filter(x => x !== null && x !== undefined) }};
  await m.close();
}}
writeFileSync('{BENCH}/lm-{mode}-hits.json', JSON.stringify(out));
"""
        sp = os.path.join(BENCH, f"lm-replay-{mode}.mjs")
        open(sp, "w").write(script)
        p = subprocess.run([NODE, sp], capture_output=True, text=True,
                           cwd=ROOT, timeout=3600)
        os.remove(sp)
        if p.returncode != 0:
            print(f"lm {mode} FAILED: {p.stderr[:400]}")
            continue
        data = json.load(open(os.path.join(BENCH, f"lm-{mode}-hits.json")))
        for qid, v in data.items():
            results[mode][qid] = v.get("hits", []) if isinstance(v, dict) else []
    return results

def query_metrics(expect, hits):
    """Per-query retrieval metrics.

    expect: iterable of expected turn_ids. hits: turn_ids in engine
    return order (rank order for ranked arms; arbitrary/file order for
    unordered arms like memo recall — `cov` is the honest metric there).

    Invariants (regression-tested in tests/test_regressions.py):
      recall@10 <= cov <= 1 ; hit@1 <= hit@3 <= hit@5 <= hit@10 ;
      all metrics in [0,1]. recall@k is TRUE per-item recall
      (|exp ∩ top-k| / |exp|) — the pre-2026-12-23 bug labeled
      any-hit success@k as recall@k (see CAVEATS.md).
    """
    rank_pos = {t: i for i, t in enumerate(hits)}
    row = {"n_expect": len(expect), "n_hits": len(hits)}
    if not expect:
        return row
    best = min((rank_pos.get(t, 10**9) for t in expect), default=10**9)
    for k in (1, 3, 5, 10):
        row[f"hit@{k}"] = int(any(
            rank_pos.get(t, 10**9) < k for t in expect))
    row["mrr"] = (1.0 / (best + 1)) if best < 10**9 else 0.0
    row["recall@10"] = sum(
        1 for t in expect if rank_pos.get(t, 10**9) < 10) / len(expect)
    # coverage: expect turns present ANYWHERE in output — primary
    # metric for unordered engines.
    row["cov"] = sum(1 for t in expect if t in rank_pos) / len(expect)
    return row

def score(rows_by_arm):
    ks = [1, 3, 5, 10]
    arms = {}
    for arm, rows in rows_by_arm.items():
        measurable = [r for r in rows if r["n_expect"] > 0]
        if not measurable:
            arms[arm] = {"n": 0}
            continue
        a = {"n": len(measurable)}
        for k in ks:
            a[f"hit@{k}"] = round(sum(r[f"hit@{k}"] for r in measurable)
                                 / len(measurable), 3)
        a["mrr"] = round(sum(r["mrr"] for r in measurable)
                         / len(measurable), 3)
        a["recall@10"] = round(sum(r["recall@10"] for r in measurable)
                               / len(measurable), 3)
        a["cov"] = round(sum(r["cov"] for r in measurable)
                         / len(measurable), 3)
        arms[arm] = a
    return arms

def main():
    arms = ["amem-text", "amem-hybrid", "lm-strict", "lm-assoc", "memo-words"]
    sample = 0
    args = sys.argv[1:]
    if "--arms" in args:
        arms = args[args.index("--arms") + 1].split(",")
    if "--sample" in args:
        sample = int(args[args.index("--sample") + 1])
    queries = json.load(open(os.path.join(BENCH, "queries.json")))
    if sample:
        queries = queries[:sample]

    lm_modes = [a[3:] for a in arms if a.startswith("lm-")]
    lm_data = lm_hits_all(queries, lm_modes) if lm_modes else {}

    per_arm_rows = {a: [] for a in arms}
    details = []
    for q in queries:
        qid, question = q["qid"], q["question"]
        expect = set(q["expect_turn_ids"])
        is_abs = qid.endswith("_abs")
        hits_by_arm = {}
        if "amem-text" in arms:
            hits_by_arm["amem-text"] = amem_hits(qid, question, "text-search")
        if "amem-hybrid" in arms:
            hits_by_arm["amem-hybrid"] = amem_hits(qid, question, "hybrid-search")
        if "memo-words" in arms:
            hits_by_arm["memo-words"] = memo_hits(qid, question)
        for mode in lm_modes:
            hits_by_arm[f"lm-{mode}"] = lm_data.get(mode, {}).get(qid, [])

        for arm in arms:
            hits = hits_by_arm.get(arm, [])
            row = {"qid": qid, "arm": arm,
                   "question_type": q["question_type"],
                   "abstention": is_abs}
            row.update(query_metrics(expect, hits))
            per_arm_rows[arm].append(row)
        details.append({"qid": qid, "type": q["question_type"],
                        "abs": is_abs, "expect": len(expect),
                        "hits": {a: len(hits_by_arm.get(a, []))
                                 for a in arms}})

    # aggregate per arm, and per arm x question_type
    out = {"arms": score(per_arm_rows), "rows": []}
    for arm, rows in per_arm_rows.items():
        by_type = {}
        for r in rows:
            by_type.setdefault(r["question_type"], []).append(r)
        out["arms"][arm]["by_type"] = {
            t: score({arm: rs})[arm] for t, rs in by_type.items()}
        out["rows"].extend(rows)
    with open(os.path.join(BENCH, "results-engines.json"), "w") as f:
        json.dump({"summary": out["arms"], "details": details,
                   "rows": out["rows"]}, f, indent=1)
    print(json.dumps(out["arms"], indent=1))

if __name__ == "__main__":
    main()
