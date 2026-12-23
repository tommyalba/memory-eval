#!/usr/bin/env python3
"""mos-semantic real-corpus test — does embedded Qdrant beat FTS5?

Corpus: mos-local/wiki/ = 243 OptMem memories as .md (filename prefix
= optmem id, verified against real-corpus.jsonl id 0). Queries:
real-corpus-queries.json (15 NL queries, expect[] = optmem ids).

Runs local_memory.sync(lexical_only=False) once (gemini-embedding-001,
3072d, embedded Qdrant — no server), then replays every query twice:
  mos-semantic  MEMORY_OS_LOCAL_SEMANTIC_SEARCH=1 (FTS+vector blend)
  mos-fts       MEMORY_OS_LOCAL_SEMANTIC_SEARCH=0 (FTS only)
Scores r@1/r@5/MRR identically to real-replay.py score_all.

Google OpenAI-compat embeddings omit 'index' on item 0 -> patched
_request_embeddings (order-preserving). Same patch as tier1-eval.py.
"""
import importlib.util, json, os, re, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
MOS_ROOT = os.path.join(ROOT, "mos-local")
LM_PY = os.path.expanduser("~/library-text/code/memory-os/scripts/local_memory.py")
OUT = os.path.join(ROOT, "results-mos-semantic.json")

# --- env: local root + Google OpenAI-compat embeddings (never :8080) ---
cloud = {}
for ln in open(os.path.expanduser("~/.config/local-agent/cloud.env")):
    if "=" in ln and not ln.startswith("#"):
        k, v = ln.split("=", 1)
        cloud[k.strip()] = v.split("#")[0].strip()
os.environ.update({
    "MEMORY_OS_LOCAL_ROOT": MOS_ROOT,
    "EMBEDDING_API_BASE": cloud["CLOUD_BASE_URL"],
    "EMBEDDING_API_KEY": cloud["CLOUD_API_KEY"],
    "EMBEDDING_MODEL": "gemini-embedding-001",
    "EMBEDDING_DIMS": "3072",
})

spec = importlib.util.spec_from_file_location("lm", LM_PY)
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)


def _embed_req(texts):
    import httpx, time as _t
    base = os.environ["EMBEDDING_API_BASE"].rstrip("/")
    key = os.environ.get("EMBEDDING_API_KEY")
    with httpx.Client(timeout=180) as c:
        for attempt in range(6):
            r = c.post(base + "/embeddings",
                       headers={"Authorization": "Bearer " + key} if key else {},
                       json={"model": os.environ.get("EMBEDDING_MODEL", ""),
                             "input": texts,
                             "dimensions": int(os.environ.get("EMBEDDING_DIMS", "3072"))})
            if r.status_code == 200:
                break
            if r.status_code == 429 and attempt < 5:
                wait = float(r.headers.get("retry-after", 20 * (attempt + 1)))
                print(f"[embed] 429, backing off {wait:.0f}s", flush=True)
                _t.sleep(min(wait, 90))
                continue
            raise RuntimeError("Embedding API HTTP " + str(r.status_code))
        else:
            raise RuntimeError("Embedding API HTTP 429 (exhausted)")
        data = r.json()["data"]
        data = sorted(enumerate(data), key=lambda t: t[1].get("index", t[0]))
        vectors = [x["embedding"] for _, x in data]
        dims = int(os.environ.get("EMBEDDING_DIMS", "3072"))
        if len(vectors) != len(texts) or any(len(v) != dims for v in vectors):
            raise RuntimeError("Invalid embedding dimensions/count")
        return vectors


lm._request_embeddings = _embed_req

queries = json.load(open(os.path.join(ROOT, "real-corpus-queries.json")))


def mos_ids(query, semantic):
    os.environ["MEMORY_OS_LOCAL_SEMANTIC_SEARCH"] = "1" if semantic else "0"
    t0 = time.time()
    hits = []
    for r in lm.search(query, limit=10):
        m = re.match(r"wiki/(\d+)-", r.get("source", ""))
        if m:
            hits.append(int(m.group(1)))
    return hits, round((time.time() - t0) * 1000, 1)


def score(rows):
    res = {}
    for eng in ("mos-semantic", "mos-fts"):
        rs = [r for r in rows if r["engine"] == eng]
        # recall@k = true per-item recall; hit@k = old any-hit semantics
        hit1 = hit5 = 0
        r1 = r5 = 0.0
        mrr = 0.0
        lats = []
        for r in rs:
            exp = set(next(q["expect"] for q in queries if q["id"] == r["qid"]))
            hits = r["hits"]
            lats.append(r["lat_ms"])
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
        n = len(rs)
        if not n:
            continue
        res[eng] = {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
                    "hit@1": round(hit1 / n, 3), "hit@5": round(hit5 / n, 3),
                    "mrr": round(mrr / n, 3),
                    "avg_lat_ms": round(sum(lats) / n, 1)}
    return res


def main():
    t0 = time.time()
    stats = lm.sync(lexical_only=False)
    print(f"[sync] {json.dumps(stats)} in {time.time()-t0:.0f}s", flush=True)
    rows = []
    for q in queries:
        for eng, sem in (("mos-semantic", True), ("mos-fts", False)):
            hits, lat = mos_ids(q["q"], sem)
            rows.append({"engine": eng, "qid": q["id"], "hits": hits,
                         "lat_ms": lat})
            print(f"  {eng:13} {q['id']:28} hits={hits[:5]}", flush=True)
    # validity guard: a semantic arm that returns zero hits everywhere
    # while FTS hits means the vector index is probably empty — flag the
    # comparison as suspect rather than reporting it as a result
    tot = {e: sum(len(r["hits"]) for r in rows if r["engine"] == e)
           for e in ("mos-semantic", "mos-fts")}
    if tot["mos-semantic"] == 0 and tot["mos-fts"] > 0:
        print("WARNING: mos-semantic returned 0 hits on every query "
              "while mos-fts hit — vector index likely empty; treat "
              "this comparison as INVALID", file=sys.stderr)
    scores = score(rows)
    json.dump({"scores": scores, "rows": rows,
               "sync_stats": stats, "total_hits": tot},
              open(OUT, "w"), indent=1)
    print(json.dumps(scores, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
