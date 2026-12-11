#!/usr/bin/env bash
# Tier-1 memory-eval — one command, fail-fast if llama-server :8080 is down.
# BLOCKED until no-reset-ab seq arm + queued rerun finish (2026-12-10).
set -euo pipefail
cd "$(dirname "$0")"

# Trivial health check BEFORE doing anything — clear message, exit 2.
if ! curl -sf --max-time 5 http://127.0.0.1:8080/health >/dev/null 2>&1; then
  echo "FAIL: llama-server :8080 did not answer /health." >&2
  echo "Tier 1 (LLM extraction eval, amem MCP, answer_from_evidence) needs" >&2
  echo "the local model. Wait for the no-reset-ab run to finish, then rerun:" >&2
  echo "  cd ~/projects/memory-eval && ./tier1-run.sh" >&2
  exit 2
fi
echo "llama-server :8080 healthy — starting tier1-eval.py"
exec python3 tier1-eval.py
