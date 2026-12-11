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
    subprocess.run([MEMO, "init"], env=env, capture_output=True)
    t0 = time.time()
    for i, c in enumerate(corpus):
        subprocess.run([MEMO, "note", c["text"]], env=env, capture_output=True)
    ingest_s = time.time() - t0
    rows = []
    for q in queries:
        # memo recall takes a regex; escape the query into an alternation of its words
        words = [w for w in re.findall(r"[A-Za-z0-9]+", q["q"]) if len(w) > 2]
        pat = "|".join(words) if words else q["q"]
        t0 = time.time()
        out = subprocess.run([MEMO, "recall", pat], env=env, capture_output=True, text=True).stdout
        lat = (time.time() - t0) * 1000
        hits = [int(m.group(1)) for m in re.finditer(r"^#(\d+)", out, re.M)]
        rows.append({"q": q["q"], "hits": hits, "lat_ms": round(lat, 1)})
    shutil.rmtree(d, ignore_errors=True)
    return rows, ingest_s

# ---------- AgenticMemory ----------
def bench_amem():
    f = os.path.join(ROOT, "bench.amem")
    if os.path.exists(f): os.remove(f)
    subprocess.run([AMEM, "create", f], capture_output=True)
    t0 = time.time()
    for i, c in enumerate(corpus):
        subprocess.run([AMEM, "add", f, c.get("type", "fact"), c["text"],
                        "--session", "1"], capture_output=True)
    ingest_s = time.time() - t0
    rows = []
    for q in queries:
        t0 = time.time()
        out = subprocess.run([AMEM, "text-search", f, q["q"]],
                             capture_output=True, text=True).stdout
        lat = (time.time() - t0) * 1000
        # output lines: "  #1   Node 0 (fact) [score: 1.05]  "text""
        hits = []
        for m in re.finditer(r"Node (\d+)", out):
            hits.append(int(m.group(1)))
        rows.append({"q": q["q"], "hits": hits, "lat_ms": round(lat, 1)})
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
    r1 = r5 = 0; mrr = 0.0; lats = []
    qmap = {q["q"]: set(q["expect"]) for q in queries}
    for r in rows:
        exp = qmap[r["q"]]
        hits = r["hits"]
        lats.append(r["lat_ms"])
        if hits and hits[0] in exp: r1 += 1
        if exp & set(hits[:5]): r5 += 1
        for rank, h in enumerate(hits):
            if h in exp:
                mrr += 1.0 / (rank + 1); break
    n = len(rows)
    return {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
            "mrr": round(mrr / n, 3), "avg_lat_ms": round(sum(lats) / n, 1)}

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
