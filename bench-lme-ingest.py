#!/usr/bin/env python3
"""LongMemEval adapter — engine ingest (CPU-only, no LLM, no quota).

Builds per-question engine stores from bench-lme/corpus/<qid>.jsonl:

  bench-lme/amem/<qid>.amem    AgenticMemory graph (turns as 'episode'
                               nodes, bulk JSON import — node id ==
                               corpus line order)
  bench-lme/lm/<qid>.db       LongMemory sqlite (one db per question;
                               turn_id in metadata for hit mapping)
  bench-lme/memo/<qid>/       OptMem scratch MEMORY_DIR (memo import;
                               turn text truncated to ENTRY_CHARS=280B,
                               sessions date-sorted for the
                               non-decreasing-date requirement)

OptMem granularity note: ENTRY_CHARS=280 forces truncation — this arm
measures "raw turns crammed into note-sized slots", an LOWER-bound
proxy for real OptMem usage (agents write distilled notes, not raw
turns). Session-rollup needs an LLM -> Phase 3.

Usage: python3 bench-lme-ingest.py [--engines amem,lm,memo] [--sample N]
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

ENTRY_CHARS = 280
DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2})")

def iso_date(s):
    m = DATE_RE.search(s or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "2023-01-01"

def trunc_bytes(text, limit=ENTRY_CHARS):
    # memo import is line-based: collapse all whitespace first
    text = re.sub(r"\s+", " ", text).strip()
    b = text.encode("utf-8")[:limit]
    return b.decode("utf-8", errors="ignore")

def load_corpus(qid):
    return [json.loads(l) for l in
            open(os.path.join(CORPUS_DIR, f"{qid}.jsonl"))]

def ingest_amem(qid, turns):
    path = os.path.join(BENCH, "amem", f"{qid}.amem")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        subprocess.run([AMEM, "create", path], check=True,
                       capture_output=True)
    nodes = [{"type": "episode", "content": t["text"][:4000]}
             for t in turns]
    imp = os.path.join(BENCH, "amem", f"{qid}.import.json")
    with open(imp, "w") as f:
        json.dump({"nodes": nodes, "edges": []}, f)
    subprocess.run([AMEM, "import", path, imp], check=True,
                   capture_output=True)
    os.remove(imp)
    return path

def ingest_longmemory(qid, turns):
    """One node process per question; turn_id kept in metadata."""
    db = os.path.join(BENCH, "lm", f"{qid}.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    corpus = os.path.join(BENCH, "corpus", f"{qid}.jsonl")
    script = f"""
import {{ createMemory }} from 'longmemory';
import {{ readFileSync }} from 'fs';
const turns = readFileSync('{corpus}','utf8').split('\\n')
  .filter(l=>l.trim()).map(l=>JSON.parse(l));
const m = await createMemory({{ store:'sqlite', db_path:'{db}' }});
let fails = 0;
for (const t of turns) {{
  try {{
    await m.ingest({{ user_id:'lme-{qid}', text: t.text,
      metadata: {{ turn_id: t.turn_id, role: t.role,
                  session_id: t.session_id, date: t.date }} }});
  }} catch(e) {{ fails++; }}
}}
await m.close();
console.log(JSON.stringify({{ qid:'{qid}', ingested: turns.length-fails,
                              fails }}));
"""
    sp = os.path.join(BENCH, "lm", f"ingest-{qid}.mjs")
    open(sp, "w").write(script)
    p = subprocess.run([NODE, sp], capture_output=True, text=True,
                       cwd=ROOT, timeout=1800)
    os.remove(sp)
    if p.returncode != 0:
        print(f"  lm {qid} FAILED: {p.stderr[:300]}")
        return None
    return db

def ingest_optmem(qid, turns):
    """Scratch MEMORY_DIR + memo import. Sessions sorted by date so
    the non-decreasing-date invariant holds; equal dates allowed."""
    mdir = os.path.join(BENCH, "memo", qid)
    if os.path.exists(os.path.join(mdir, "map.json")):
        return mdir  # already ingested (import is not idempotent)
    os.makedirs(mdir, exist_ok=True)
    imp = os.path.join(mdir, "import.txt")
    # group turns by session POSITION (session_idx), sort sessions by
    # date, keep turn order. NOT session_id: 13/500 questions reuse a
    # session_id at two haystack positions with different dates —
    # grouping by sid merges them and mis-dates the second occurrence.
    by_sess = {}
    for t in turns:
        by_sess.setdefault(t["session_idx"], []).append(t)
    sessions = sorted(by_sess.items(),
                      key=lambda kv: iso_date(kv[1][0]["date"]))
    with open(imp, "w") as f:
        for sid, sts in sessions:
            d = iso_date(sts[0]["date"])
            for t in sts:
                f.write(f"{d} {trunc_bytes(t['text'])}\n")
    env = dict(os.environ, MEMORY_DIR=mdir)
    p = subprocess.run([MEMO, "import", imp], capture_output=True,
                       text=True, env=env, timeout=300)
    # id->turn mapping: OptMem ids are sequential in import order
    m = re.search(r"#(\d+) to #(\d+)", p.stdout)
    if m and p.returncode == 0:
        base, top = int(m.group(1)), int(m.group(2))
        ordered = [t["turn_id"] for _, sts in sessions for t in sts]
        mapping = {str(base + i): tid for i, tid in enumerate(ordered)}
        with open(os.path.join(mdir, "map.json"), "w") as f:
            json.dump(mapping, f)
    os.remove(imp)
    if p.returncode != 0:
        print(f"  memo {qid} FAILED: {p.stderr[:300] or p.stdout[:300]}")
        return None
    return mdir

def main():
    engines = ["amem", "lm", "memo"]
    sample = 0
    args = sys.argv[1:]
    if "--engines" in args:
        engines = args[args.index("--engines") + 1].split(",")
    if "--sample" in args:
        sample = int(args[args.index("--sample") + 1])
    # Iterate queries.json, NOT the corpus dir — a stale corpus file
    # (e.g. leftover from a different --seed export) must not be
    # ingested. Corpus and queries are regenerated together by
    # bench-lme-export.py; queries.json is the contract.
    qids = [q["qid"] for q in
            json.load(open(os.path.join(BENCH, "queries.json")))]
    if sample:
        qids = qids[:sample]
    for qid in qids:
        turns = load_corpus(qid)
        print(f"{qid}: {len(turns)} turns", flush=True)
        if "amem" in engines:
            ingest_amem(qid, turns)
        if "memo" in engines:
            ingest_optmem(qid, turns)
        if "lm" in engines:
            ingest_longmemory(qid, turns)
    print("ingest done")

if __name__ == "__main__":
    main()
