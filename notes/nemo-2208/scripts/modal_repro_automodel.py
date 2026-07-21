# Stage 2: run the ACTUAL NeMo-Automodel gemma4_2b VLM finetune recipe on Modal,
# with attn_implementation=sdpa and local_batch_size=2 -- the documented #1883
# repro. Uses the real custom gemma4 model + collate + mask + MedPix images.
#
#   modal run modal_repro_automodel.py
import modal

app = modal.App("gemma4-2208-automodel")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", "setuptools", "wheel")
    .run_commands(
        "git clone --depth 1 https://github.com/NVIDIA-NeMo/Automodel.git /Automodel",
        # Install the repo + the deps the VLM gemma4 path actually needs, without
        # the heavy TE/flash extras (optional imports are safe_import-guarded).
        "cd /Automodel && pip install -e . || true",
        # Do NOT override transformers here — let `pip install -e .` pin it to the
        # repo's exact 5.12.1 (the maintainers' stack + eager WAR). We test that
        # version specifically vs 5.13.1.
        "pip install datasets pillow accelerate safetensors sentencepiece omegaconf",
        "python -c 'import transformers; print(\"TRANSFORMERS\", transformers.__version__)'",
        # qwen_vl_utils is required by the VLM collate even for gemma4; install
        # explicitly and verify the import so a failure is loud, not silent.
        "pip install qwen-vl-utils",
        "python -c 'import qwen_vl_utils; print(\"qwen_vl_utils OK\", qwen_vl_utils.__file__)'",
    )
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB:2",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def repro(config: str = "gemma4_2b.yaml", nproc: int = 2, steps: int = 30,
          lbs: int = 2, attn: str = "sdpa"):
    import os, subprocess, sys
    os.environ.setdefault("HF_HUB_ENABLE_HXET", "0")
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ.get("HF_TOKEN", "")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # avoid clip-step OOM/frag

    cmd = [
        "torchrun", f"--nproc-per-node={nproc}",
        "nemo_automodel/recipes/vlm/finetune.py",
        "-c", f"examples/vlm_finetune/gemma4/{config}",
        f"--step_scheduler.max_steps={steps}",
        f"--step_scheduler.local_batch_size={lbs}",
        f"--step_scheduler.global_batch_size={lbs * nproc}",
        f"--model.attn_implementation={attn}",
        "--model.use_liger_kernel=false",
        "--checkpoint.enabled=false",
        "--step_scheduler.val_every_steps=1000",
    ]
    print("RUNNING:", " ".join(cmd), flush=True)
    import transformers
    print("TRANSFORMERS_VERSION:", transformers.__version__, flush=True)
    p = subprocess.run(cmd, cwd="/Automodel", capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    lines = out.splitlines()
    # Setup/attention verification lines (head).
    setup = [l for l in lines if any(k in l.lower() for k in
             ["attn", "implement", "attention", "falling back", "fallback",
              "sdpa", "eager", "flash", "backend", "transformers"])]
    print("=== SETUP / ATTENTION VERIFICATION ===")
    print("\n".join(setup[:40]))
    print("=== TRAINING (loss/grad/nan) ===")
    keep = [l for l in lines if any(k in l.lower() for k in
            ["loss", "grad", "nan", "step", "error", "traceback", "nccl", "cuda", "oom"])]
    print("\n".join(keep[-120:]))
    print(f"\nRETURN CODE: {p.returncode}")
    nan_hit = "nan" in out.lower()
    print(f"NAN SEEN IN OUTPUT: {nan_hit}")
    return {"returncode": p.returncode, "nan": nan_hit}


@app.local_entrypoint()
def main(config: str = "gemma4_2b.yaml", nproc: int = 1, steps: int = 30, attn: str = "sdpa"):
    print(repro.remote(config=config, nproc=nproc, steps=steps, attn=attn))
