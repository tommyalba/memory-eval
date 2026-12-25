#!/usr/bin/env python3
"""Tier-0 retrieval benchmark: OptMem(memo recall) vs AgenticMemory vs LongMemory.
Same corpus, same queries, no LLM anywhere. Measures recall@k + latency.
"""
import json, os, re, subprocess, sys, time, tempfile, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
AMEM = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64", "amem")
MEMO = os.path.expanduser("~/.optmem/memo")

corpus = json.load(open(f"{ROOT}/corpus.json"))
queries = json.load(open(f"{ROOT}/queries.json"))
N = len(corpus)

def expected_ids(q):
    return set(q["expect"])

results = {}

# ---------- OptMem / memo recall ----------
def bench_memo():
    d = tempfile.mkdtemp(prefix="membench-memo-")
    env = dict(os.environ, MEMORY_DIR=d)
    if subprocess.run([MEMO, "init"], env=env,
                      capture_output=True).returncode != 0:
        print("memo: init failed — arm invalid", file=sys.stderr)
        shutil.rmtree(d, ignore_errors=True)
        return None, None
    t0 = time.time()
    ingest_fail = 0
    for i, c in enumerate(corpus):
        if subprocess.run([MEMO, "note", c["text"]], env=env,
                          capture_output=True).returncode != 0:
            ingest_fail += 1
    ingest_s = time.time() - t0
    if ingest_fail:
        # partial corpus must not be scored as a valid arm
        print(f"memo: {ingest_fail}/{len(corpus)} notes failed — "
              "arm invalid", file=sys.stderr)
        shutil.rmtree(d, ignore_errors=True)
        return None, None
    rows = []
    for q in queries:
        # memo recall takes a regex; escape the query into an alternation of its words
        words = [w for w in re.findall(r"[A-Za-z0-9]+", q["q"]) if len(w) > 2]
        pat = "|".join(words) if words else q["q"]
        t0 = time.time()
        p = subprocess.run([MEMO, "recall", pat], env=env,
                           capture_output=True, text=True)
        lat = (time.time() - t0) * 1000
        hits = [int(m.group(1)) for m in re.finditer(r"^#(\d+)",
                                                     p.stdout, re.M)]
        rows.append({"q": q["q"], "hits": hits, "lat_ms": round(lat, 1),
                     "infra_error": p.returncode != 0})
    shutil.rmtree(d, ignore_errors=True)
    return rows, ingest_s

# ---------- AgenticMemory ----------
def bench_amem():
    f = os.path.join(ROOT, "bench.amem")
    if os.path.exists(f): os.remove(f)
    if subprocess.run([AMEM, "create", f],
                      capture_output=True).returncode != 0:
        print("amem: create failed — arm invalid", file=sys.stderr)
        return None, None
    t0 = time.time()
    ingest_fail = 0
    for i, c in enumerate(corpus):
        if subprocess.run([AMEM, "add", f, c.get("type", "fact"), c["text"],
                           "--session", "1"],
                          capture_output=True).returncode != 0:
            ingest_fail += 1
    ingest_s = time.time() - t0
    if ingest_fail:
        print(f"amem: {ingest_fail}/{len(corpus)} adds failed — "
              "arm invalid", file=sys.stderr)
        os.remove(f)
        return None, None
    rows = []
    for q in queries:
        t0 = time.time()
        p = subprocess.run([AMEM, "text-search", f, q["q"]],
                           capture_output=True, text=True)
        lat = (time.time() - t0) * 1000
        out = p.stdout
        # output lines: "  #1   Node 0 (fact) [score: 1.05]  "text""
        hits = []
        for m in re.finditer(r"Node (\d+)", out):
            hits.append(int(m.group(1)))
        rows.append({"q": q["q"], "hits": hits, "lat_ms": round(lat, 1),
                     "infra_error": p.returncode != 0})
    os.remove(f)
    return rows, ingest_s

# ---------- LongMemory (via node) ----------
def bench_longmemory():
    script = f"""
import {{ createMemory }} from 'longmemory';
import {{ readFileSync }} from 'fs';
const corpus = JSON.parse(readFileSync('{ROOT}/corpus.json','utf8'));
const queries = JSON.parse(readFileSync('{ROOT}/queries.json','utf8'));
const m = await createMemory();
const t0 = Date.now();
for (const c of corpus) await m.ingest({{user_id:'eval', text: c.text}});
const ingest_s = (Date.now()-t0)/1000;
const rows = [];
for (const q of queries) {{
  const t = Date.now();
  const r = await m.recall({{text: q.q, mode: 'associative'}});
  const lat = Date.now()-t;
  const items = (r.items||[]).map(it => it.node?.content?.raw || '');
  rows.push({{q: q.q, items, lat_ms: lat}});
}}
console.log(JSON.stringify({{ingest_s, rows}}));
await m.close();
"""
    sp = os.path.join(ROOT, "lm-bench.mjs")
    open(sp, "w").write(script)
    t0 = time.time()
    out = subprocess.run(["node", sp], capture_output=True, text=True, cwd=ROOT)
    total = time.time() - t0
    if out.returncode != 0:
        print("longmemory failed:", out.stderr[:500]); return None, None
    data = json.loads(out.stdout.strip().splitlines()[-1])
    # map returned raw texts back to corpus ids
    text2id = {c["text"]: i for i, c in enumerate(corpus)}
    rows = []
    for r in data["rows"]:
        hits = [text2id.get(t, -1) for t in r["items"]]
        hits = [h for h in hits if h >= 0]
        rows.append({"q": r["q"], "hits": hits, "lat_ms": r["lat_ms"]})
    return rows, data["ingest_s"]

def score(rows):
    # recall@k = mean per-query fraction of expected items retrieved in
    # top-k (true recall). hit@k = old any-expected-in-top-k semantics,
    # kept under an honest name — pre-2026-12-23 "recall@k" reported hit@k.
    # infra_error rows are excluded from metrics but disclosed — a
    # failed query is not a legitimate zero-hit measurement
    valid_rows = [r for r in rows if not r.get("infra_error")]
    n_err = len(rows) - len(valid_rows)
    hit1 = hit5 = 0; r1 = r5 = 0.0; mrr = 0.0; cov = 0.0; lats = []
    qmap = {q["q"]: set(q["expect"]) for q in queries}
    for r in valid_rows:
        exp = qmap[r["q"]]
        hits = r["hits"]
        lats.append(r["lat_ms"])
        top5 = set(hits[:5])
        if hits and hits[0] in exp: hit1 += 1
        if exp & top5: hit5 += 1
        if exp:
            r1 += (1.0 if hits and hits[0] in exp else 0.0) / len(exp)
            r5 += len(top5 & exp) / len(exp)
            # cov = fraction of expected ids anywhere in the returned
            # set — the honest metric for UNORDERED arms (memo recall
            # returns file/id order, not relevance rank; hit@k/MRR on
            # it measure corpus-order luck, not retrieval quality).
            cov += len(set(hits) & exp) / len(exp)
        for rank, h in enumerate(hits):
            if h in exp:
                mrr += 1.0 / (rank + 1); break
    n = len(valid_rows)
    if n == 0:
        return {"infra_errors": n_err, "n_valid": 0}
    return {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
            "hit@1": round(hit1 / n, 3), "hit@5": round(hit5 / n, 3),
            "mrr": round(mrr / n, 3), "cov": round(cov / n, 3),
            "avg_lat_ms": round(sum(lats) / n, 1),
            "infra_errors": n_err, "n_valid": n}

print("=== corpus:", N, "items,", len(queries), "queries ===")
for name, fn in [("memo recall", bench_memo), ("agentic-memory bm25", bench_amem),
                 ("longmemory associative", bench_longmemory)]:
    rows, ing = fn()
    if rows is None: continue
    s = score(rows)
    s["ingest_s"] = round(ing, 2)
    results[name] = {"scores": s, "rows": rows}
    print(f"{name:26s} {s}")

json.dump(results, open(f"{ROOT}/results.json", "w"), indent=1)
print("wrote results.json")
