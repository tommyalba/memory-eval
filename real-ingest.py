#!/usr/bin/env python3
"""Export the real OptMem corpus and ingest it into AgenticMemory + LongMemory.

Reads ~/.optmem/memory/LOG.txt (fixed-width records: "#N YYYY-MM-DD text",
padded to LOG_REC=320 bytes). NEVER writes to ~/.optmem/memory.

Outputs:
  real-corpus.jsonl      neutral export: {id, text, ts, amem_type}
  real-corpus.amem       AgenticMemory store (via `amem` CLI, no LLM)
  longmemory-real.db     LongMemory sqlite store (via node, no LLM)

Usage: python3 real-ingest.py [--skip-amem] [--skip-lm]
"""
import json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.expanduser("~/.optmem/memory/LOG.txt")
AMEM = os.path.join(ROOT, "agentic-memory-0.2.5-linux-x86_64", "amem")
JSONL = os.path.join(ROOT, "real-corpus.jsonl")
AMEM_FILE = os.path.join(ROOT, "real-corpus.amem")
LM_DB = os.path.join(ROOT, "longmemory-real.db")

LINE_RE = re.compile(r"^#(\d+)\s+(\d{4}-\d{2}-\d{2})\s+(.*?)\s*$")

def classify(text: str) -> str:
    """Heuristic OptMem-note -> amem event type. Amem types:
    fact/decision/inference/correction/skill/episode."""
    t = text.lower()
    if re.search(r"\b(fix|fixed|bug|wrong|reject|rejected|errata|correction|"
                 r"contaminat|audit fix)\b", t):
        return "correction"
    if re.search(r"\b(decided|decision|won't|do not adopt|rejected|"
                 r"not a lever|stays|deferred|status quo)\b", t):
        return "decision"
    if re.search(r"\b(skill|SKILL\.md|agents?\.md|program\.md)\b", t):
        return "skill"
    if re.search(r"\b(lesson|insight|learned|finding|interpretation|"
                 r"real gap|ceiling)\b", t):
        return "inference"
    return "fact"

def export():
    rows = []
    for line in open(LOG):
        m = LINE_RE.match(line.rstrip("\n"))
        if not m:
            continue
        n, date, text = int(m.group(1)), m.group(2), m.group(3)
        # fixed-width padding leaves trailing spaces; rstrip in regex handles it
        rows.append({"id": n, "text": text, "ts": date,
                     "amem_type": classify(text)})
    with open(JSONL, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"exported {len(rows)} memories -> {JSONL}")
    return rows

def ingest_amem(rows):
    if os.path.exists(AMEM_FILE):
        os.remove(AMEM_FILE)
    subprocess.run([AMEM, "create", AMEM_FILE], check=True,
                   capture_output=True)
    t0 = time.time()
    fails = 0
    for r in rows:
        # session = months since epoch-ish: YYYY*12+MM keeps chronology numeric
        y, mo, _ = r["ts"].split("-")
        sess = int(y) * 12 + int(mo)
        p = subprocess.run([AMEM, "add", AMEM_FILE, r["amem_type"],
                            r["text"], "--session", str(sess)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            fails += 1
            if fails <= 3:
                print("amem add failed:", p.stderr[:200])
    print(f"amem: ingested {len(rows)-fails}/{len(rows)} in "
          f"{time.time()-t0:.1f}s -> {AMEM_FILE} (fails={fails})")

def ingest_longmemory(rows):
    if os.path.exists(LM_DB):
        os.remove(LM_DB)
    script = f"""
import {{ createMemory }} from 'longmemory';
import {{ readFileSync }} from 'fs';
const rows = readFileSync('{JSONL}','utf8').split('\\n')
  .filter(l => l.trim()).map(l => JSON.parse(l));
const m = await createMemory({{ store: 'sqlite', db_path: '{LM_DB}' }});
const t0 = Date.now();
let fails = 0;
for (const r of rows) {{
  try {{
    await m.ingest({{ user_id: 'optmem-real', text: r.text,
                     metadata: {{ optmem_id: r.id, ts: r.ts }} }});
  }} catch (e) {{ fails++; }}
}}
console.log(JSON.stringify({{ ingested: rows.length - fails, fails,
                              ingest_s: (Date.now()-t0)/1000 }}));
await m.close();
"""
    sp = os.path.join(ROOT, "lm-ingest-real.mjs")
    open(sp, "w").write(script)
    node = shutil.which("node") or os.path.expanduser(
        "~/.nvm/versions/node/v26.13.1/bin/node")
    out = subprocess.run([node, sp], capture_output=True, text=True,
                         cwd=ROOT)
    if out.returncode != 0:
        print("longmemory ingest failed:", out.stderr[:800])
        return
    print("longmemory:", out.stdout.strip().splitlines()[-1],
          "->", LM_DB)

def main():
    skip_amem = "--skip-amem" in sys.argv
    skip_lm = "--skip-lm" in sys.argv
    rows = export()
    if not skip_amem:
        ingest_amem(rows)
    if not skip_lm:
        ingest_longmemory(rows)

if __name__ == "__main__":
    main()
