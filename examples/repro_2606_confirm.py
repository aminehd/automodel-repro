# Confirm @athitten's exact #2208 reproducer on the faithful NGC container 26.06.
#   Container: nvcr.io/nvidia/nemo-automodel:26.06  (the version that was missing)
#   torchrun --nproc-per-node=2 examples/vlm_finetune/finetune.py \
#     -c examples/vlm_finetune/gemma4/gemma4_2b.yaml \
#     --step_scheduler.local_batch_size 2 --model.attn_implementation sdpa
# Expected: NaN ~step 23, grad_norm NaN at the step before.
#   modal run repro_2606_confirm.py
import modal

app = modal.App("gemma4-2208-2606")
# The 26.06 DLC ships Automodel but not the VLM media extra; add qwen_vl_utils.
image = (modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.06", add_python=None)
         .pip_install("qwen-vl-utils"))
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100:2", timeout=45 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def repro(steps: int = 40):
    import os, subprocess, re
    env = dict(os.environ)
    tok = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        env[k] = tok
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    print(f"HF_TOKEN present={bool(tok)} len={len(tok)}", flush=True)
    print(subprocess.run(["python", "-c",
        "import os;from huggingface_hub import whoami\n"
        "try:\n print('WHOAMI', whoami(token=os.environ.get('HF_TOKEN'))['name'])\n"
        "except Exception as e:print('WHOAMI FAIL', repr(e)[:120])"],
        capture_output=True, text=True, env=env).stdout, flush=True)
    print(subprocess.run(["python", "-c",
        "import torch,transformers;print('STACK torch',torch.__version__,'cuda',torch.version.cuda,'tf',transformers.__version__)"],
        capture_output=True, text=True, env=env).stdout, flush=True)

    # @athitten's EXACT command + only a step cap (no other added flags).
    cmd = [
        "torchrun", "--nproc-per-node=2",
        "examples/vlm_finetune/finetune.py",
        "-c", "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
        "--step_scheduler.local_batch_size", "2",
        "--model.attn_implementation", "sdpa",
        "--step_scheduler.max_steps", str(steps),
    ]
    print("RUNNING:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr

    steps_seen, first_nan = [], None
    for m in re.finditer(r"step\s+(\d+)\b.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", out):
        s, loss, gn = int(m.group(1)), m.group(2), m.group(3)
        steps_seen.append((s, loss, gn))
        if first_nan is None and re.search(r"nan|inf", (loss + " " + gn), re.I):
            first_nan = s
    print(f"\n=== parsed {len(steps_seen)} steps, first_nan={first_nan}, rc={p.returncode} ===", flush=True)
    for s, loss, gn in steps_seen:
        mark = "  <-- NaN" if first_nan == s else ""
        print(f"   step {s:3d} | loss {loss:>10} | grad_norm {gn:>12}{mark}", flush=True)
    if p.returncode != 0 and not steps_seen:
        # find the CHILD's real error, not torchrun's wrapper: print error-signature
        # lines from the whole output + the first traceback block.
        lines = [l for l in out.splitlines() if l.strip() and "it/s]" not in l]
        print("--- error signatures ---", flush=True)
        for l in lines:
            if re.search(r"Error|Exception|assert|raise |No such|not found|missing|"
                         r"KeyError|TypeError|ValueError|RuntimeError|AttributeError|"
                         r"ImportError|unrecognized|unexpected|invalid|CUDA|token", l):
                print("  ", l[:220], flush=True)
        tb = next((i for i, l in enumerate(lines) if "Traceback (most recent call last)" in l), None)
        if tb is not None:
            print("--- first traceback ---", flush=True)
            for l in lines[tb:tb + 40]:
                print("  ", l[:220], flush=True)
    return {"first_nan": first_nan, "n_steps": len(steps_seen), "rc": p.returncode}


@app.local_entrypoint()
def main(steps: int = 40):
    print(repro.remote(steps=steps))
