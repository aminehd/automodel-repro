# Faithful repro of #2208 on the NVIDIA NGC nemo-automodel DLC (26.02 = issue
# #1883's exact stack: torch 2.11 + TE + CUDA 13 + Automodel, compiled kernels).
# Runs the real gemma4 recipe with sdpa + lbs=2 and detects a REAL NaN by
# parsing the loss/grad_norm fields of each step line.
#   modal run modal_repro_ngc.py --config gemma4_2b.yaml --nproc 1 --steps 60
import modal

app = modal.App("gemma4-2208-ngc")
image = modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.02", add_python=None)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A100-80GB", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def repro(config: str = "gemma4_2b.yaml", nproc: int = 1, steps: int = 60, lbs: int = 2,
          attn: str = "sdpa"):
    import os, subprocess, re
    env = dict(os.environ)
    env["HUGGING_FACE_HUB_TOKEN"] = os.environ.get("HF_TOKEN", "")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    print(subprocess.run(["python", "-c",
        "import torch,transformers;print('STACK torch',torch.__version__,'cuda',torch.version.cuda,'tf',transformers.__version__);"
        "\ntry:\n import transformer_engine as te;print('TE',te.__version__)\nexcept Exception as e:print('TE?',e)"],
        capture_output=True, text=True, env=env).stdout, flush=True)

    # For a single process, run finetune.py DIRECTLY (no torchrun) so the child's
    # real Python traceback reaches stderr instead of being swallowed by
    # torchrun's elastic ChildFailedError wrapper (error_file: <N/A>).
    recipe = [
        "nemo_automodel/recipes/vlm/finetune.py",
        "-c", f"examples/vlm_finetune/gemma4/{config}",
        f"--step_scheduler.max_steps={steps}",
        f"--step_scheduler.local_batch_size={lbs}",
        f"--step_scheduler.global_batch_size={lbs * nproc}",
        f"--model.attn_implementation={attn}",
        "--checkpoint.enabled=false",
        "--step_scheduler.val_every_steps=100000",
    ]
    if nproc == 1:
        cmd = ["python"] + recipe
    else:
        cmd = ["torchrun", f"--nproc-per-node={nproc}"] + recipe
    print("RUNNING:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr

    # Parse each "step N | epoch E | loss L | grad_norm G" line; detect real NaN.
    steps_parsed = []
    first_nan = None
    for m in re.finditer(r"step (\d+) \| epoch \d+ \| loss ([^\s|]+) \| grad_norm ([^\s|]+)", out):
        s = int(m.group(1)); loss = m.group(2); gn = m.group(3)
        steps_parsed.append((s, loss, gn))
        if first_nan is None and ("nan" in loss.lower() or "nan" in gn.lower() or "inf" in loss.lower()):
            first_nan = s
    print("=== STACK/ATTN check ===")
    for l in out.splitlines():
        if any(k in l for k in ("attn_implementation:", "custom model implementation", "Falling back")):
            print("  ", l.strip()[:140])
    print(f"=== {len(steps_parsed)} steps parsed; first_nan={first_nan} ===")
    for s, loss, gn in steps_parsed[:6] + steps_parsed[-12:]:
        print(f"   step {s:3d} | loss {loss} | grad_norm {gn}")
    # error tail if it crashed: find the actual Python exception, not just the
    # last 25 lines (which for torchrun are the elastic wrapper). Print from the
    # last 'Traceback' onward, plus a generous tail.
    if p.returncode != 0:
        lines = out.splitlines()
        tb_idx = max((i for i, l in enumerate(lines) if "Traceback (most recent call last)" in l),
                     default=None)
        print("=== NONZERO RC; real traceback ===")
        if tb_idx is not None:
            for l in lines[tb_idx:tb_idx + 60]:
                print("  ", l[:220])
        else:
            print("  (no 'Traceback' found — dumping last 60 lines)")
            for l in lines[-60:]:
                print("  ", l[:220])
    result = {"first_nan": first_nan, "n_steps": len(steps_parsed), "rc": p.returncode}
    print("RESULT:", result)
    return result


@app.local_entrypoint()
def main(config: str = "gemma4_2b.yaml", nproc: int = 1, steps: int = 60, attn: str = "sdpa"):
    print(repro.remote(config=config, nproc=nproc, steps=steps, attn=attn))
