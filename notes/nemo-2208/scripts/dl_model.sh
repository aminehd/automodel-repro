#!/usr/bin/env bash
set -uxo pipefail
export HF_HUB_ENABLE_HXET=0
V=/home/amineh/WorkSpace/ClawClaude/contributions/nemo-2208-repro/.venv/bin/python
for i in 1 2 3 4 5 6; do
  echo "=== download attempt $i ==="
  $V - <<'PY' && break
from huggingface_hub import snapshot_download
p=snapshot_download("google/gemma-4-E2B-it",
    allow_patterns=["*.safetensors","*.json","*.jinja","tokenizer*"])
print("DOWNLOADED_TO", p)
PY
  echo "attempt $i failed, retrying"; sleep 5
done
