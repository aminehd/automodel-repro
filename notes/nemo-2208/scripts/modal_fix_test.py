# Test the FIX for #2208 directly: run the real Automodel gemma4 recipe with
# stock SDPA vs a numerically-stabilized SDPA (fp32 attention, mirroring eager's
# fp32-softmax upcast), same seed, and compare grad_norm spikes. If the patch
# flattens the spikes (and any NaN), that's the fix + evidence.
#
#   modal run modal_fix_test.py --config gemma4_2b.yaml --steps 40
import modal

app = modal.App("gemma4-2208-fix")

# sitecustomize.py is auto-imported by every Python worker (incl. torchrun
# children) when /patch is on PYTHONPATH. It rewrites the "sdpa" attention
# interface to run in fp32 when GEMMA4_FP32_ATTN=1.
PATCH = r'''
import os
if os.environ.get("GEMMA4_FP32_ATTN") == "1":
    import torch
    import transformers.integrations.sdpa_attention as _mod
    _orig = _mod.sdpa_attention_forward

    def fp32_sdpa(module, query, key, value, attention_mask=None, **kwargs):
        qd = query.dtype
        am = attention_mask
        if am is not None and torch.is_tensor(am) and am.dtype.is_floating_point:
            am = am.float()
        out, w = _orig(module, query.float(), key.float(), value.float(), am, **kwargs)
        return out.to(qd), (w.to(qd) if torch.is_tensor(w) else w)

    _mod.sdpa_attention_forward = fp32_sdpa
    # The model resolves attention via the ALL_ATTENTION_FUNCTIONS registry, which
    # holds a *reference* captured at import -> must overwrite the registry too.
    for modname in ("transformers.modeling_utils", "transformers.masking_utils"):
        try:
            reg = __import__(modname, fromlist=["ALL_ATTENTION_FUNCTIONS"]).ALL_ATTENTION_FUNCTIONS
            try:
                reg.register("sdpa", fp32_sdpa)
            except Exception:
                pass
            for attr in ("_global_mapping", "_local_mapping"):
                d = getattr(reg, attr, None)
                if isinstance(d, dict) and "sdpa" in d:
                    d["sdpa"] = fp32_sdpa
        except Exception:
            pass
    print("[PATCH] GEMMA4_FP32_ATTN active: sdpa attention runs in fp32", flush=True)
'''

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", "setuptools", "wheel")
    .run_commands(
        "git clone --depth 1 https://github.com/NVIDIA-NeMo/Automodel.git /Automodel",
        "cd /Automodel && pip install -e . || true",
        "pip install datasets pillow accelerate safetensors sentencepiece omegaconf qwen-vl-utils",
        "mkdir -p /patch",
    )
    .run_commands(f"cat > /patch/sitecustomize.py <<'EOF'\n{PATCH}\nEOF")
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A100-80GB", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def fix_test(config: str = "gemma4_2b.yaml", steps: int = 40, lbs: int = 2, nproc: int = 1):
    import os, subprocess, re
    base_env = dict(os.environ)
    base_env["HUGGING_FACE_HUB_TOKEN"] = os.environ.get("HF_TOKEN", "")
    base_env["TOKENIZERS_PARALLELISM"] = "false"
    base_env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    base_env["PYTHONPATH"] = "/patch:" + base_env.get("PYTHONPATH", "")

    cmd = [
        "torchrun", f"--nproc-per-node={nproc}",
        "nemo_automodel/recipes/vlm/finetune.py",
        "-c", f"examples/vlm_finetune/gemma4/{config}",
        f"--step_scheduler.max_steps={steps}",
        f"--step_scheduler.local_batch_size={lbs}",
        f"--step_scheduler.global_batch_size={lbs * nproc}",
        "--model.attn_implementation=sdpa",
        "--model.use_liger_kernel=false",
        "--checkpoint.enabled=false",
        "--step_scheduler.val_every_steps=100000",
    ]

    def run(fp32: bool):
        env = dict(base_env)
        env["GEMMA4_FP32_ATTN"] = "1" if fp32 else "0"
        p = subprocess.run(cmd, cwd="/Automodel", capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        patched = "[PATCH] GEMMA4_FP32_ATTN active" in out
        gnorms = [float(x) for x in re.findall(r"grad_norm\s+([0-9.]+)", out)]
        nan = "nan" in out.lower()
        # print the actual per-step training lines so we can SEE the NaN/where.
        steplines = [l.strip() for l in out.splitlines()
                     if re.search(r"\| step \d+ | step \d+ \| epoch", l) or ("grad_norm" in l and "step" in l)]
        print("  --- raw step lines ---")
        for l in steplines[-25:]:
            print("   ", l[:160])
        # any explicit nan/error context
        ctx = [l.strip() for l in out.splitlines()
               if "nan" in l.lower() or "error" in l.lower() or "traceback" in l.lower()]
        if ctx:
            print("  --- nan/error context ---")
            for l in ctx[-12:]:
                print("   ", l[:180])
        return {"patched": patched, "grad_norms": gnorms, "nan": nan, "rc": p.returncode}

    print("===== STOCK SDPA (bf16) =====", flush=True)
    stock = run(fp32=False)
    print(f"  patch_active={stock['patched']} rc={stock['rc']} nan={stock['nan']}")
    print(f"  grad_norms: {[round(x,1) for x in stock['grad_norms']]}")
    print(f"  MAX grad_norm = {max(stock['grad_norms']) if stock['grad_norms'] else 'n/a'}")

    print("\n===== PATCHED SDPA (fp32 attention) =====", flush=True)
    fixed = run(fp32=True)
    print(f"  patch_active={fixed['patched']} rc={fixed['rc']} nan={fixed['nan']}")
    print(f"  grad_norms: {[round(x,1) for x in fixed['grad_norms']]}")
    print(f"  MAX grad_norm = {max(fixed['grad_norms']) if fixed['grad_norms'] else 'n/a'}")

    def stats(g):
        if not g: return {}
        return {"max": max(g), "mean": sum(g)/len(g), "n_over_200": sum(1 for x in g if x > 200)}
    print("\n==== SUMMARY ====")
    print(f"  stock  : {stats(stock['grad_norms'])} nan={stock['nan']}")
    print(f"  patched: {stats(fixed['grad_norms'])} nan={fixed['nan']}")
    return {"stock": stats(stock["grad_norms"]), "patched": stats(fixed["grad_norms"])}


@app.local_entrypoint()
def main(config: str = "gemma4_2b.yaml", steps: int = 40, nproc: int = 1):
    print(fix_test.remote(config=config, steps=steps, nproc=nproc))
