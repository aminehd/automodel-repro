"""Generic Modal app — parametrized entirely by env vars so one file serves every
case. Not run directly; ModalRunner shells ``modal run`` on it.

    REPRO_GPU     gpu spec, read at import for the @function decorator
    REPRO_IMAGE   JSON of ImageEnv  (repo_url, ref, torch, pip, ...)
    REPRO_CASE    JSON of {name, cmd: [...]}
"""

from __future__ import annotations

import json
import os

import modal

_IMG = json.loads(os.environ.get("REPRO_IMAGE", "{}"))
_GPU = os.environ.get("REPRO_GPU", "A100-80GB")

_url = _IMG.get("repo_url", "https://github.com/NVIDIA-NeMo/Automodel.git")
_ref = _IMG.get("ref")
_clone = f"git clone {'--branch ' + _ref + ' ' if _ref else ''}--depth 1 {_url} /repo"

image = (
    modal.Image.debian_slim(python_version=_IMG.get("python", "3.12"))
    .apt_install("git")
    .pip_install(_IMG.get("torch", "torch==2.10.0"), "setuptools", "wheel",
                 *_IMG.get("pip", []))
    .run_commands(_clone, "cd /repo && pip install -e . || true")
)

app = modal.App("automodel-repro")
_secret = [modal.Secret.from_name(_IMG["secret"])] if _IMG.get("secret") else []
_vol = ({"/root/.cache/huggingface": modal.Volume.from_name(_IMG["hf_volume"],
         create_if_missing=True)} if _IMG.get("hf_volume") else {})


@app.function(image=image, gpu=_GPU, timeout=_IMG.get("timeout_min", 60) * 60,
              secrets=_secret, volumes=_vol)
def run_case(case: dict) -> dict:
    import subprocess
    env = {**os.environ,
           "HUGGING_FACE_HUB_TOKEN": os.environ.get("HF_TOKEN", ""),
           "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    print("REPRO_CMD:", " ".join(case["cmd"]), flush=True)
    p = subprocess.run(case["cmd"], cwd="/repo", capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr
    print(out, flush=True)
    return {"out": out, "rc": p.returncode}


@app.local_entrypoint()
def main():
    case = json.loads(os.environ["REPRO_CASE"])
    res = run_case.remote(case)
    print(f"REPRO_RESULT_RC:{res['rc']}")
