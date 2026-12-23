#!/usr/bin/env python3
"""Tier-1 memory-eval driver — BLOCKED until llama-server :8080 is free.

Run via:  ./tier1-run.sh     (or: python3 tier1-eval.py)

Steps (each skipped with a warning if its dependency is missing, EXCEPT the
health check which fails fast):

  1. health check    GET :8080/health — FAIL FAST if not 200
  2. extraction eval LLM structures raw notes -> ingest all 3 engines ->
                     replay real-corpus-queries -> per-engine recall
  3. amem MCP        stdio JSON-RPC smoke against agentic-memory-mcp
                     serving real-corpus.amem (initialize, tools/list,
                     one recall call)
  4. LM evidence     longmemory answer_from_evidence with a generate()
                     adapter pointed at :8080/v1/chat/completions
  5. score           compare vs results.json (Tier-0) -> results-tier1.json

CPU note: llama-server on this box does ~3.5 tok/s prompt processing —
keep SAMPLE small. Everything is sequential and logged.
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
LLAMA = "http://127.0.0.1:8080"
MEMO = os.path.expanduser("~/.optmem/memo")
AMEM = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64", "amem")
AMCP = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64",
                    "agentic-memory-mcp")
AMEM_FILE = os.path.join(ROOT, "real-corpus.amem")
LM_DB = os.path.join(ROOT, "longmemory-real.db")
QUERIES = json.load(open(os.path.join(ROOT, "real-corpus-queries.json")))
CORPUS = [json.loads(l) for l in
          open(os.path.join(ROOT, "real-corpus.jsonl"))]
NODE = os.path.expanduser("~/.nvm/versions/node/v26.13.1/bin/node")
if not os.path.exists(NODE):
    import shutil
    NODE = shutil.which("node")

SAMPLE = int(os.environ.get("TIER1_SAMPLE", "8"))   # notes for extraction eval
TIMEOUT = int(os.environ.get("TIER1_HTTP_TIMEOUT", "600"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- 1. health check (fail fast) ----------
def health_check():
    try:
        with urllib.request.urlopen(LLAMA + "/health", timeout=5) as r:
            if r.status == 200:
                log("llama-server :8080 healthy")
                return True
    except Exception as e:
        log(f"FATAL: llama-server :8080 not healthy ({e}). "
            f"Tier 1 needs it for extraction/answer evals. "
            f"Wait for no-reset-ab to finish, then rerun.")
    return False


# ---------- LLM helper ----------
def llm_chat(system, user, max_tokens=800, temperature=0.0):
    payload = {"model": "local", "temperature": temperature,
               "max_tokens": max_tokens,
               # Qwen3.5 is a thinking model: without this the whole token
               # budget goes to reasoning_content and content comes back "".
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    req = urllib.request.Request(
        LLAMA + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.load(r)["choices"][0]["message"]["content"]


# ---------- 2. LLM extraction eval ----------
def extraction_eval():
    """Give the :8080 model raw-ish notes, ask for structured memory lines,
    ingest each engine's output, replay queries, score."""
    log(f"extraction eval: {SAMPLE} notes -> LLM structuring -> 3 engines")
    sample = CORPUS[:: max(1, len(CORPUS)//SAMPLE)][:SAMPLE]
    prompt = (
        "You are a memory extractor for an AI agent. Below are raw one-line "
        "session notes. Rewrite EACH as one durable memory line, prefixed "
        "with a type tag in [brackets]: [fact] [decision] [inference] "
        "[correction] [skill] [episode]. Output ONLY the lines, no prose.\n\n"
        + "\n".join(f"- {c['text']}" for c in sample))
    t0 = time.time()
    try:
        out = llm_chat("You extract durable agent memories. Output only "
                       "the tagged lines.", prompt, max_tokens=1200)
    except Exception as e:
        log(f"extraction eval SKIP: LLM call failed: {e}")
        return None
    log(f"LLM extraction took {time.time()-t0:.0f}s, {len(out)} chars")
    mems = []
    for line in out.splitlines():
        m = re.match(r"\s*\[?(fact|decision|inference|correction|skill|"
                     r"episode)\]?\s*[:\-–]?\s*(.+)", line, re.I)
        if m:
            mems.append({"type": m.group(1).lower(), "text": m.group(2).strip()})
    log(f"parsed {len(mems)} structured memories")
    if not mems:
        return None

    results = {}
    # amem: fresh store, typed adds
    f = os.path.join(ROOT, "tier1-extract.amem")
    if os.path.exists(f): os.remove(f)
    subprocess.run([AMEM, "create", f], capture_output=True)
    for i, mm in enumerate(mems):
        subprocess.run([AMEM, "add", f, mm["type"], mm["text"],
                        "--session", "900"], capture_output=True)
    # longmemory: fresh db
    lm_db = os.path.join(ROOT, "tier1-extract-lm.db")
    if os.path.exists(lm_db): os.remove(lm_db)
    script = f"""
import {{ createMemory }} from 'longmemory';
const mems = {json.dumps(mems)};
const m = await createMemory({{ store:'sqlite', db_path:'{lm_db}' }});
for (const mm of mems) await m.ingest({{user_id:'tier1', text: mm.text}});
await m.close();
"""
    sp = os.path.join(ROOT, "tier1-extract-lm.mjs")
    open(sp, "w").write(script)
    subprocess.run([NODE, sp], capture_output=True, text=True, cwd=ROOT)
    # mos-fts: memory-os local_memory.py lexical path — one .md per memory,
    # FTS5 over MEMORY_OS_LOCAL_ROOT/wiki|documents. Optional mos-semantic
    # pass adds embedded Qdrant vectors when an embedding endpoint is set
    # (Google OpenAI-compat /embeddings via cloud.env CLOUD_*).
    mos_dir = os.path.join(ROOT, "mos-local-tier1")
    shutil.rmtree(mos_dir, ignore_errors=True)
    os.makedirs(os.path.join(mos_dir, "wiki"))
    os.makedirs(os.path.join(mos_dir, "documents"))
    for i, mm in enumerate(mems):
        slug = re.sub(r"[^a-z0-9]+", "-", mm["text"].lower())[:40].strip("-")
        with open(os.path.join(mos_dir, "wiki", f"{i:04d}-{slug}.md"),
                  "w") as fh:
            fh.write(f"---\ntype: {mm['type']}\n---\n\n{mm['text']}\n")
    # embedding endpoint for the optional semantic pass (never :8080 —
    # that would contend with the eval itself)
    mos_env = dict(os.environ, MEMORY_OS_LOCAL_ROOT=mos_dir,
                   MEMORY_OS_LOCAL_SEMANTIC_SEARCH="0")
    cloud = {}
    try:
        for ln in open(os.path.expanduser("~/.config/local-agent/cloud.env")):
            if "=" in ln and not ln.startswith("#"):
                k, v = ln.split("=", 1)
                cloud[k.strip()] = v.split("#")[0].strip()
    except OSError:
        pass
    if cloud.get("CLOUD_API_KEY") and cloud.get("CLOUD_BASE_URL"):
        mos_env.update({
            "EMBEDDING_API_BASE": cloud["CLOUD_BASE_URL"],
            "EMBEDDING_API_KEY": cloud["CLOUD_API_KEY"],
            "EMBEDDING_MODEL": "gemini-embedding-001",
            "EMBEDDING_DIMS": "3072",
        })
    mos_lm = os.path.expanduser("~/library-text/code/memory-os/scripts/local_memory.py")
    mos_sp = os.path.join(ROOT, "tier1-mos.py")
    open(mos_sp, "w").write(
        "import importlib.util, json, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('lm', {mos_lm!r})\n"
        "lm = importlib.util.module_from_spec(spec); spec.loader.exec_module(lm)\n"
        "# Google's OpenAI-compat embeddings omits 'index' on item 0, which\n"
        "# breaks local_memory._request_embeddings' sorted(key='index').\n"
        "# Patch with an order-preserving variant (same payload/validation).\n"
        "def _embed_req(texts):\n"
        "    import httpx\n"
        "    base = os.environ['EMBEDDING_API_BASE'].rstrip('/')\n"
        "    key = os.environ.get('EMBEDDING_API_KEY')\n"
        "    with httpx.Client(timeout=180) as c:\n"
        "        r = c.post(base + '/embeddings',\n"
        "                   headers={'Authorization': 'Bearer ' + key} if key else {},\n"
        "                   json={'model': os.environ.get('EMBEDDING_MODEL',''),\n"
        "                         'input': texts,\n"
        "                         'dimensions': int(os.environ.get('EMBEDDING_DIMS','3072'))})\n"
        "        if r.status_code != 200:\n"
        "            raise RuntimeError('Embedding API HTTP ' + str(r.status_code))\n"
        "        data = r.json()['data']\n"
        "        data = sorted(enumerate(data), key=lambda t: t[1].get('index', t[0]))\n"
        "        vectors = [x['embedding'] for _, x in data]\n"
        "        dims = int(os.environ.get('EMBEDDING_DIMS','3072'))\n"
        "        if len(vectors) != len(texts) or any(len(v) != dims for v in vectors):\n"
        "            raise RuntimeError('Invalid embedding dimensions/count')\n"
        "        return vectors\n"
        "lm._request_embeddings = _embed_req\n"
        "mode = sys.argv[1]\n"
        "if mode == 'sync':\n"
        "    print(json.dumps({'lex': lm.sync(lexical_only=True)}))\n"
        "    try:\n"
        "        print(json.dumps({'sem': lm.sync(lexical_only=False)}))\n"
        "    except Exception as e:\n"
        "        print(json.dumps({'sem': {'failed': 1, 'error': str(e)[:200]}}))\n"
        "else:\n"
        "    q = sys.argv[2]\n"
        "    print(json.dumps([{'text': r.get('text','')[:160]}\n"
        "                      for r in lm.search(q, limit=3)]))\n")
    mos_sem_ok = False
    try:
        mp = subprocess.run([sys.executable, mos_sp, "sync"], env=mos_env,
                            capture_output=True, text=True, cwd=ROOT,
                            timeout=900)
        for line in mp.stdout.splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "sem" in d:
                mos_sem_ok = (d["sem"].get("vectors", 0) > 0
                              and not d["sem"].get("failed"))
        if mp.returncode != 0:
            log(f"mos sync rc={mp.returncode}: {mp.stderr[:200]}")
    except Exception as e:
        log(f"mos sync SKIP: {e}")
    log(f"mos-fts synced; semantic vectors: {'yes' if mos_sem_ok else 'no'}")
    # memo: temp MEMORY_DIR via memo note (respects 280-byte cap)
    import tempfile
    d = tempfile.mkdtemp(prefix="tier1-memo-")
    env = dict(os.environ, MEMORY_DIR=d)
    subprocess.run([MEMO, "init"], env=env, capture_output=True)
    for mm in mems:
        subprocess.run([MEMO, "note", mm["text"][:270]], env=env,
                       capture_output=True)

    # replay the 15 real-corpus queries against each new store.
    # NOTE: expect[] refers to the REAL corpus ids; the extracted stores only
    # contain SAMPLE notes, so absolute recall is not comparable — what we
    # measure is whether queries about sampled topics surface the extracted
    # memories at all (hit = any returned item whose text fuzzy-matches a
    # source note). Report raw hit counts + samples for human judgment.
    rep = {"n_mems": len(mems), "per_engine": {}}
    for q in QUERIES:
        # only score queries plausibly related to sampled notes: check term
        # overlap between query and any sample source text
        qt = set(re.findall(r"[a-z0-9]+", q["q"].lower()))
        src = " ".join(c["text"].lower() for c in sample)
        st = set(re.findall(r"[a-z0-9]+", src))
        if len(qt & st) < 2:
            continue
        am = subprocess.run([AMEM, "text-search", f, q["q"]],
                            capture_output=True, text=True)
        # privacy: persist ids/ranks only — raw result lines carry memory
        # text and must not land in results-tier1-extract.json
        rep["per_engine"].setdefault("amem", []).append(
            {"q": q["id"],
             "top_ids": [int(m.group(1)) for m in
                         re.finditer(r"Node (\d+)", am.stdout)][:5],
             "infra_error": am.returncode != 0})
        mr = subprocess.run([MEMO, "recall",
                             words_alt(q["q"])], env=env,
                            capture_output=True, text=True)
        rep["per_engine"].setdefault("memo", []).append(
            {"q": q["id"],
             "top_ids": [int(m.group(1)) for m in
                         re.finditer(r"^#(\d+)", mr.stdout, re.M)][:5],
             "infra_error": mr.returncode != 0})
        mq = subprocess.run([sys.executable, mos_sp, "search", q["q"]],
                            env=mos_env, capture_output=True, text=True,
                            cwd=ROOT, timeout=60)
        try:
            mos_hits = json.loads(mq.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            mos_hits = []
        rep["per_engine"].setdefault("mos-fts", []).append(
            {"q": q["id"], "n_hits": len(mos_hits),
             "infra_error": mq.returncode != 0})
        if mos_sem_ok:
            ms_env = dict(mos_env, MEMORY_OS_LOCAL_SEMANTIC_SEARCH="1")
            mq2 = subprocess.run([sys.executable, mos_sp, "search", q["q"]],
                                 env=ms_env, capture_output=True, text=True,
                                 cwd=ROOT, timeout=60)
            try:
                mos2_hits = json.loads(mq2.stdout.strip().splitlines()[-1])
            except (json.JSONDecodeError, IndexError):
                mos2_hits = []
            rep["per_engine"].setdefault("mos-semantic", []).append(
                {"q": q["id"], "n_hits": len(mos2_hits),
                 "infra_error": mq2.returncode != 0})
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(mos_dir, ignore_errors=True)
    os.remove(f); os.remove(lm_db)
    out = os.path.join(ROOT, "results-tier1-extract.json")
    json.dump(rep, open(out, "w"), indent=1)
    log(f"extraction eval wrote {out}")
    return rep


def words_alt(nl):
    ws = [w for w in re.findall(r"[A-Za-z0-9]+", nl) if len(w) > 2]
    return "|".join(ws) if ws else nl


# ---------- 3. amem MCP smoke ----------
def amem_mcp_smoke():
    """Minimal stdio JSON-RPC: initialize, tools/list, one recall call."""
    log("amem MCP smoke: agentic-memory-mcp serve -m real-corpus.amem")
    p = subprocess.Popen([AMCP, "serve", "-m", AMEM_FILE],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    def rpc(method, params=None, _id=[0]):
        _id[0] += 1
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": _id[0],
                                  "method": method,
                                  "params": params or {}}) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                return None
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == _id[0]:
                return msg
    try:
        init = rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "tier1-eval", "version": "0"}})
        p.stdin.write(json.dumps({"jsonrpc": "2.0",
                                  "method": "notifications/initialized"})
                      + "\n")
        p.stdin.flush()
        tools = rpc("tools/list")
        names = [t["name"] for t in
                 (tools or {}).get("result", {}).get("tools", [])]
        log(f"MCP tools: {names}")
        # recall path = memory_similar (query_text); memory_query is
        # filter-only (dates/types/confidence), memory_traverse needs an id
        result = None
        if "memory_similar" in names:
            result = rpc("tools/call",
                         {"name": "memory_similar",
                          "arguments": {"query_text":
                                        "llama-server stall watchdog restart",
                                        "top_k": 3}})
        elif "memory_query" in names:
            result = rpc("tools/call",
                         {"name": "memory_query", "arguments": {}})
        log(f"MCP recall -> "
            f"{'ok' if result and 'result' in result else 'no result'}")
        json.dump({"tools": names,
                   "call": ("memory_similar" if "memory_similar" in names
                            else "memory_query" if "memory_query" in names
                            else None),
                   # privacy: MCP results can contain memory text — persist
                   # size/type only, never content
                   "result_len": len(str(result)),
                   "result_ok": bool(result)},
                  open(os.path.join(ROOT, "results-tier1-mcp.json"), "w"),
                  indent=1)
    finally:
        p.terminate()


# ---------- 4. longmemory answer_from_evidence via :8080 ----------
def lm_evidence():
    log("longmemory answer_from_evidence via :8080 adapter")
    script = f"""
import {{ createMemory, answer_from_evidence }} from 'longmemory';
const m = await createMemory({{ store:'sqlite', db_path:'{LM_DB}' }});
const r = await m.recall({{ text:'llama-server stall watchdog restart',
                           mode:'associative' }});
const sources = (r.items||[]).slice(0,8).map((it,i)=>({{
  id: 's'+i,
  text: it.node?.content?.raw || '',
  observed_at: undefined,
}}));
const model = {{
  async generate(req) {{
    const resp = await fetch('{LLAMA}/v1/chat/completions', {{
      method:'POST', headers:{{'content-type':'application/json'}},
      body: JSON.stringify({{
        model:'local', temperature:0, max_tokens:req.max_tokens,
        chat_template_kwargs:{{enable_thinking:false}},
        messages:[{{role:'system',content:req.system}},
                  {{role:'user',content:req.user}}]}})
    }});
    const j = await resp.json();
    return {{ text: j.choices[0].message.content }};
  }}
}};
try {{
  // signature is answer_from_evidence(request, model) — request first
  const ans = await answer_from_evidence({{
    question:'How is llama-server kept alive and what happens on stalls?',
    sources,
    knowledge:'evidence-only',
    max_context_tokens:1024, max_output_tokens:1200,
    timeout_ms:300000,
  }}, model);
  console.log(JSON.stringify({{ok:true, status:ans.status, answer:ans.answer,
    citations_verified:ans.citations_verified,
    used_source_ids:ans.used_source_ids}}));
}} catch(e) {{
  console.log(JSON.stringify({{ok:false, error:String(e)}}));
}}
await m.close();
"""
    sp = os.path.join(ROOT, "tier1-evidence.mjs")
    open(sp, "w").write(script)
    p = subprocess.run([NODE, sp], capture_output=True, text=True,
                       cwd=ROOT, timeout=TIMEOUT+60)
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "{}"
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        data = {"ok": False, "error": p.stderr[:300] or "no output"}
    # privacy: the generated answer can quote memory text — persist the
    # wiring verdict (ok/status/citation flags) but drop the answer body
    if isinstance(data, dict):
        data.pop("answer", None)
    json.dump(data, open(os.path.join(ROOT, "results-tier1-evidence.json"),
                         "w"), indent=1)
    log(f"answer_from_evidence: {data.get('ok')} "
        f"status={data.get('status')} "
        f"citations_verified={data.get('citations_verified')}")


# ---------- 5. score vs Tier-0 baseline ----------
def score_vs_baseline():
    base = json.load(open(os.path.join(ROOT, "results.json")))
    summary = {"tier0_synthetic": {k: v["scores"] for k, v in base.items()},
               "tier1_real_corpus": None, "notes": []}
    rp = os.path.join(ROOT, "results-real.json")
    if os.path.exists(rp):
        real = json.load(open(rp))
        summary["tier1_real_corpus"] = real["scores"]
    summary["notes"] = [
        "memo-regex expect[] derived from memo recall itself -> oracle row, "
        "not evidence of quality (see real-bench-plan.md).",
        "Tier-0 corpus was synthetic keyword-friendly; real corpus is 243 "
        "one-line agent memories — compare directions, not absolute values.",
    ]
    json.dump(summary, open(os.path.join(ROOT, "results-tier1.json"), "w"),
              indent=1)
    log("wrote results-tier1.json (Tier-0 vs real-corpus comparison)")


def main():
    if not health_check():
        sys.exit(2)
    extraction_eval()
    try:
        amem_mcp_smoke()
    except Exception as e:
        log(f"amem MCP smoke failed (non-fatal): {e}")
    try:
        lm_evidence()
    except Exception as e:
        log(f"answer_from_evidence failed (non-fatal): {e}")
    score_vs_baseline()
    log("tier1-eval done")


if __name__ == "__main__":
    main()
