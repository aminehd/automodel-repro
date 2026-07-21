#!/usr/bin/env bash
set -uxo pipefail
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=4
VENV=/home/amineh/WorkSpace/ClawClaude/contributions/nemo-2208-repro/.venv
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12 --clear
# Retry loop: uv caches partial downloads, so repeated attempts resume/complete.
for i in 1 2 3 4 5; do
  echo "=== torch attempt $i ==="
  uv pip install --python "$VENV/bin/python" torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 && break
  echo "torch attempt $i failed; retrying"; sleep 3
done
for i in 1 2 3; do
  echo "=== transformers attempt $i ==="
  uv pip install --python "$VENV/bin/python" "transformers>=5.12" accelerate safetensors pillow numpy && break
  echo "tf attempt $i failed; retrying"; sleep 3
done
"$VENV/bin/python" -c "import torch,transformers; print('OK torch',torch.__version__,'cuda',torch.cuda.is_available(),'tf',transformers.__version__)"
