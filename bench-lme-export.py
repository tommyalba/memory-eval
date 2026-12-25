#!/usr/bin/env python3
"""LongMemEval -> memory-eval adapter: export phase (CPU-only, no LLM).

Reads the official LongMemEval cleaned release
(~/library-text/code/LongMemEval/data/longmemeval_s_cleaned.json —
full per-question haystack histories) and emits per-question turn
corpora + query files for retrieval-only replay.

Ground truth: the benchmark's own `has_answer` flag marks turns that
contain answer-bearing evidence; `answer_session_ids` marks the
sessions. We use has_answer turns as `expect` ids — same convention
as real-corpus-queries.json.

Outputs (bench-lme/):
  corpus/<qid>.jsonl   one turn per line:
      {turn_id, session_id, session_idx, date, role, text, has_answer}
  queries.json         [{qid, question, question_type, question_date,
                         expect_turn_ids[]}]

Usage: python3 bench-lme-export.py [--sample N] [--seed S]
"""
import json, os, random, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser(
    "~/library-text/code/LongMemEval/data/longmemeval_s_cleaned.json")
# LME_OUT overrides the output dir (used by tests/test_invariants.py
# determinism check — never point it at the live bench-lme/).
OUT = os.environ.get("LME_OUT", os.path.join(ROOT, "bench-lme"))
CORPUS_DIR = os.path.join(OUT, "corpus")

def main():
    sample, seed = 0, 0
    args = sys.argv[1:]
    if "--sample" in args:
        sample = int(args[args.index("--sample") + 1])
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])

    data = json.load(open(SRC))
    if sample:
        rng = random.Random(seed)
        # stratified: round-robin across question types so the sample
        # covers all five abilities
        by_type = {}
        for q in data:
            by_type.setdefault(q["question_type"], []).append(q)
        for v in by_type.values():
            rng.shuffle(v)
        picked, i = [], 0
        while len(picked) < sample:
            added = False
            for t in sorted(by_type):
                if by_type[t] and len(picked) < sample:
                    picked.append(by_type[t].pop())
                    added = True
            if not added:
                break
        data = picked

    os.makedirs(CORPUS_DIR, exist_ok=True)
    # Remove stale corpora from prior exports (different --sample/--seed
    # leaves orphan files that ingest/replay would pick up — the
    # 2026-12-25 seed-0/seed-42 collision ingested 49 phantom qids).
    keep = {q["question_id"] for q in data}
    for f in os.listdir(CORPUS_DIR):
        if f.endswith(".jsonl") and f[:-6] not in keep:
            os.remove(os.path.join(CORPUS_DIR, f))
    queries = []
    n_turns = 0
    for q in data:
        qid = q["question_id"]
        expect = []
        n_sess = len(q["haystack_sessions"])
        with open(os.path.join(CORPUS_DIR, f"{qid}.jsonl"), "w") as f:
            for si, session in enumerate(q["haystack_sessions"]):
                date = (q["haystack_dates"][si]
                        if si < len(q["haystack_dates"]) else "")
                sid = (q["haystack_session_ids"][si]
                       if si < len(q["haystack_session_ids"]) else f"s{si}")
                for ti, turn in enumerate(session):
                    # turn_id embeds session POSITION (si), not just
                    # session_id: 13/500 questions reuse a session_id at
                    # two haystack positions with different dates —
                    # sid-only ids collide (found by
                    # tests/test_regressions.py corpus-integrity check).
                    tid = f"{qid}:{si}:{sid}:{ti}"
                    rec = {
                        "turn_id": tid, "qid": qid,
                        "session_id": sid, "session_idx": si,
                        "date": date, "role": turn.get("role", ""),
                        "text": turn.get("content", ""),
                        "has_answer": bool(turn.get("has_answer")),
                    }
                    f.write(json.dumps(rec) + "\n")
                    n_turns += 1
                    if rec["has_answer"]:
                        expect.append(tid)
        queries.append({
            "qid": qid, "question": q["question"],
            "question_type": q["question_type"],
            "question_date": q.get("question_date", ""),
            "expect_turn_ids": expect,
        })

    with open(os.path.join(OUT, "queries.json"), "w") as f:
        json.dump(queries, f, indent=1)
    print(f"exported {len(queries)} questions, {n_turns} turns "
          f"-> {OUT}")
    missing = sum(1 for q in queries if not q["expect_turn_ids"])
    print(f"questions with zero has_answer turns: {missing}")

if __name__ == "__main__":
    main()
