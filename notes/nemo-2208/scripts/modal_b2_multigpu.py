# Phase B2: FAITHFUL multi-GPU repro of #2208. Single-GPU is exhausted (Phase A +
# B1 all clean, Ada & Hopper). #1883's clue: fsdp-only survives, TP4 fails -> a
# tensor-parallel-sharded reduction in bf16 is the trigger. So run the REAL
# current-main Automodel gemma4 recipe on 4xA100 with tp_size=4 + sdpa, watch
# grad_norm/loss per step for the NaN. If sdpa NaNs, run eager as the control that
# should stay clean (the shipped WAR) -> confirms fix direction.
#
#   modal run modal_b2_multigpu.py --steps 60
import modal

app = modal.App("gemma4-2208-b2")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", "setuptools", "wheel")
    .run_commands(
        "git clone --depth 1 https://github.com/NVIDIA-NeMo/Automodel.git /Automodel",
        "cd /Automodel && pip install -e . || true",
        # deps the vlm gemma4 path needs; let pip pin transformers to Automodel's req
        "pip install datasets pillow accelerate safetensors sentencepiece omegaconf qwen-vl-utils",
        "python -c 'import transformers,nemo_automodel; print(\"tf\",transformers.__version__)'",
        # confirm gemma4 config + custom model exist in current main
        "ls /Automodel/examples/vlm_finetune/gemma4/ && ls /Automodel/nemo_automodel/components/models/gemma4_moe/",
    )
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A100-80GB", timeout=45 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def debug1(config: str = "gemma4_2b.yaml", steps: int = 8):
    """Cheap single-GPU (tp=1) run just to surface the recipe's real startup error."""
    return b2.local(config=config, steps=steps, lbs=2, tp=1, nproc=1)


@app.function(image=image, gpu="A100-80GB:2", timeout=45 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def debug2(config: str = "gemma4_2b.yaml", steps: int = 12):
    """2-GPU (tp=2) run to surface the TP-sharding startup error cheaply."""
    return b2.local(config=config, steps=steps, lbs=2, tp=2, nproc=2)


@app.function(image=image, gpu="A100-80GB:4", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def b2(config: str = "gemma4_2b.yaml", steps: int = 60, lbs: int = 2,
       tp: int = 1, nproc: int = 4, ac: bool = False):
    import os, subprocess, re
    env = dict(os.environ)
    env["HUGGING_FACE_HUB_TOKEN"] = os.environ.get("HF_TOKEN", "")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    print(subprocess.run(["python", "-c",
        "import torch,transformers;print('STACK torch',torch.__version__,'cuda',torch.version.cuda,'tf',transformers.__version__,'gpus',torch.cuda.device_count())"],
        capture_output=True, text=True, env=env).stdout, flush=True)

    def run(attn):
        # FAITHFUL #2208: gemma4_2b is fsdp2 / tp=1. Multi-GPU here = pure DATA
        # PARALLEL (dp=nproc/tp). global_batch = local_batch * dp. The new element
        # vs single-GPU is the bf16 gradient reduce-scatter across dp ranks.
        dp = nproc // tp
        gbs = lbs * dp
        cmd = [
            "torchrun", f"--nproc-per-node={nproc}",
            "nemo_automodel/recipes/vlm/finetune.py",
            "-c", f"examples/vlm_finetune/gemma4/{config}",
            f"--step_scheduler.max_steps={steps}",
            f"--step_scheduler.local_batch_size={lbs}",
            f"--step_scheduler.global_batch_size={gbs}",
            f"--distributed.tp_size={tp}",
            f"--model.attn_implementation={attn}",
            # FAITHFUL: keep use_liger_kernel at the config default (true). The only
            # variables we change from the shipped config are attn (eager->sdpa) and
            # lbs (1->2) — exactly the issue's stated trigger.
            "--checkpoint.enabled=false",
            "--step_scheduler.val_every_steps=100000",
        ]
        if ac:
            # AC × kv-sharing × sdpa is the issue's stated trigger ("4b using AC").
            cmd.append("--distributed.activation_checkpointing=true")
        print(f"\n===== RUN attn={attn} tp={tp} nproc={nproc} =====", flush=True)
        print("CMD:", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, cwd="/Automodel", capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        steps_parsed, first_nan = [], None
        for m in re.finditer(r"step (\d+)\s*\|.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", out):
            s = int(m.group(1)); loss = m.group(2); gn = m.group(3)
            steps_parsed.append((s, loss, gn))
            if first_nan is None and any(x in (loss+gn).lower() for x in ("nan", "inf")):
                first_nan = s
        for s, loss, gn in steps_parsed[:6] + steps_parsed[-8:]:
            print(f"   step {s:3d} | loss {loss} | grad_norm {gn}", flush=True)
        print(f"   -> {len(steps_parsed)} steps parsed, first_nan={first_nan}, rc={p.returncode}", flush=True)
        if p.returncode != 0 and not steps_parsed:
            # dump the CHILD's real error: drop progress bars, print the last chunk
            # of everything (torchrun's wrapper traceback is only the tail; the real
            # child error sits earlier). Grep broadly + print a big tail.
            lines = [l for l in out.splitlines()
                     if "Loading weights" not in l and "it/s]" not in l and l.strip()]
            print("   --- error signatures ---", flush=True)
            for l in lines:
                if re.search(r"Error|Exception|Traceback|assert|raise |not found|No such|"
                             r"missing|unexpected|invalid|KeyError|TypeError|ValueError|"
                             r"RuntimeError|AttributeError|ImportError|CUDA|OOM|out of memory", l):
                    print("   ", l[:220], flush=True)
            print("   --- last 90 non-progress lines ---", flush=True)
            for l in lines[-90:]:
                print("   ", l[:220], flush=True)
        return {"attn": attn, "first_nan": first_nan, "n": len(steps_parsed), "rc": p.returncode}

    sdpa_res = run("sdpa")
    results = [sdpa_res]
    # only spend on the eager control if sdpa actually NaN'd (confirms WAR)
    if sdpa_res["first_nan"] is not None:
        results.append(run("eager"))
    print("\n==== SUMMARY ====", flush=True)
    for r in results:
        s = f"NaN@step{r['first_nan']}" if r["first_nan"] is not None else f"clean/{r['n']} steps (rc={r['rc']})"
        print(f"  attn={r['attn']:6s} {s}", flush=True)
    return results


@app.local_entrypoint()
def main(config: str = "gemma4_2b.yaml", steps: int = 60, tp: int = 1, nproc: int = 4,
         debug: str = "", ac: bool = False):
    if debug == "1":
        debug1.remote(config=config, steps=8)
    elif debug == "2":
        debug2.remote(config=config, steps=12)
    else:
        b2.remote(config=config, steps=steps, tp=tp, nproc=nproc, ac=ac)
