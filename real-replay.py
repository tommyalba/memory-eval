#!/usr/bin/env python3
"""Real-corpus retrieval replay: the actual ~/.optmem/memory export scored
against AgenticMemory and LongMemory ingested stores. NO LLM — safe to run
while llama-server :8080 is saturated.

Engines x query forms (real-corpus-queries.json has {id, regex, q, expect}):
  memo-regex   `memo recall <regex>` on the REAL store (native agent usage)
  memo-words   `memo recall <word|alternation>` built from the NL query
               (what an agent gets if it doesn't craft a regex)
  amem-text    `amem text-search real-corpus.amem <NL>`   (BM25)
  amem-hybrid  `amem hybrid-search real-corpus.amem <NL>` (BM25+vector RRF)
  lm-assoc     longmemory recall mode=associative <NL>    (sqlite store)
  lm-strict    longmemory recall mode=strict <NL>

expect[] = OptMem ids (== amem node ids == real-corpus.jsonl ids). LM items
are mapped back via optmem_id metadata / raw-text match.

Writes results-real.json.
"""
import json, os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
MEMO = os.path.expanduser("~/.optmem/memo")
AMEM = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64", "amem")
AMEM_FILE = os.path.join(ROOT, "real-corpus.amem")
LM_DB = os.path.join(ROOT, "longmemory-real.db")
QUERIES = os.path.join(ROOT, "real-corpus-queries.json")
OUT = os.path.join(ROOT, "results-real.json")
NODE = os.path.expanduser("~/.nvm/versions/node/v26.13.1/bin/node")
if not os.path.exists(NODE):
    import shutil
    NODE = shutil.which("node")

queries = json.load(open(QUERIES))
corpus = [json.loads(l) for l in open(os.path.join(ROOT, "real-corpus.jsonl"))]
text2id = {c["text"]: c["id"] for c in corpus}

def words_alt(nl):
    ws = [w for w in re.findall(r"[A-Za-z0-9]+", nl) if len(w) > 2]
    return "|".join(ws) if ws else nl

def memo_ids(pattern):
    out = subprocess.run([MEMO, "recall", pattern], capture_output=True,
                         text=True, timeout=30).stdout
    return [int(m.group(1)) for m in re.finditer(r"^#(\d+)", out, re.M)]

def amem_ids(subcmd, q):
    out = subprocess.run([AMEM, subcmd, AMEM_FILE, q], capture_output=True,
                         text=True, timeout=30).stdout
    return [int(m.group(1)) for m in re.finditer(r"Node (\d+)", out)]

def lm_ids(mode):
    """Return dict q->ordered ids for all queries in one node process."""
    script = f"""
import {{ createMemory }} from 'longmemory';
import {{ readFileSync, writeFileSync }} from 'fs';
const queries = JSON.parse(readFileSync('{QUERIES}','utf8'));
const corpus = readFileSync('{ROOT}/real-corpus.jsonl','utf8')
  .split('\\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
const text2id = Object.fromEntries(corpus.map(c=>[c.text, c.id]));
const m = await createMemory({{ store:'sqlite', db_path:'{LM_DB}' }});
const out = {{}};
for (const q of queries) {{
  const r = await m.recall({{ text: q.q, mode: '{mode}' }});
  out[q.id] = (r.items||[]).map(it => {{
    const raw = it.node?.content?.raw || '';
    return text2id[raw] ?? it.node?.content?.metadata?.optmem_id ?? -1;
  }}).filter(x => x >= 0);
}}
writeFileSync('{ROOT}/lm-{mode}-hits.json', JSON.stringify(out));
await m.close();
"""
    sp = os.path.join(ROOT, f"lm-recall-{mode}.mjs")
    open(sp, "w").write(script)
    p = subprocess.run([NODE, sp], capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        print(f"longmemory {mode} failed:", p.stderr[:400]); return {}
    return json.load(open(os.path.join(ROOT, f"lm-{mode}-hits.json")))

def score_all(rows):
    """rows: list of {engine, qid, hits}. Returns per-engine metrics."""
    by = {}
    for r in rows:
        by.setdefault(r["engine"], []).append(r)
    res = {}
    for eng, rs in by.items():
        exp_map = {q["id"]: set(q["expect"]) for q in queries}
        r1 = r5 = 0; mrr = 0.0; lats = []
        for r in rs:
            exp = exp_map[r["qid"]]; hits = r["hits"]
            lats.append(r.get("lat_ms", 0))
            if hits and hits[0] in exp: r1 += 1
            if exp & set(hits[:5]): r5 += 1
            for rank, h in enumerate(hits):
                if h in exp:
                    mrr += 1.0/(rank+1); break
        n = len(rs)
        res[eng] = {"recall@1": round(r1/n,3), "recall@5": round(r5/n,3),
                    "mrr": round(mrr/n,3),
                    "avg_lat_ms": round(sum(lats)/n,1)}
    return res

def main():
    rows = []
    # memo: native regex + degraded word-alternation
    for q in queries:
        for eng, pat in [("memo-regex", q["regex"]),
                         ("memo-words", words_alt(q["q"]))]:
            t0=time.time()
            hits = memo_ids(pat)
            rows.append({"engine":eng,"qid":q["id"],"hits":hits,
                         "lat_ms":round((time.time()-t0)*1000,1)})
    # amem: BM25 + hybrid on NL query
    for q in queries:
        for eng, sub in [("amem-text","text-search"),
                         ("amem-hybrid","hybrid-search")]:
            t0=time.time()
            hits = amem_ids(sub, q["q"])
            rows.append({"engine":eng,"qid":q["id"],"hits":hits,
                         "lat_ms":round((time.time()-t0)*1000,1)})
    # longmemory: associative + strict, batched in one node proc each
    for mode in ("associative","strict"):
        hits_map = lm_ids(mode)
        for q in queries:
            rows.append({"engine":f"lm-{mode}","qid":q["id"],
                         "hits":hits_map.get(q["id"],[]),"lat_ms":0})
    scores = score_all(rows)
    json.dump({"scores":scores,"rows":rows}, open(OUT,"w"), indent=1)
    print(f"{'engine':16} {'r@1':>5} {'r@5':>5} {'mrr':>6} {'lat_ms':>8}")
    for eng,s in scores.items():
        print(f"{eng:16} {s['recall@1']:>5} {s['recall@5']:>5} "
              f"{s['mrr']:>6} {s['avg_lat_ms']:>8}")
    print("wrote", OUT)

if __name__ == "__main__":
    main()
