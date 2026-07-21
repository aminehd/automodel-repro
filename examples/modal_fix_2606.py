# Fix matrix for #2208 on the faithful 26.06 container + H100 (where it NaNs).
# Runs, same seed/data, four ways and reports first-NaN step for each:
#   baseline   sdpa, stock            -> expect NaN @ ~22
#   eager      attn_impl=eager        -> expect clean (shipped WAR)
#   sdpa_math  sdpa, MATH backend only-> candidate fix (torch.backends toggle)
#   sdpa_fp32  sdpa, fp32 attention   -> candidate fix (upcast q/k/v like eager)
# A fix = turns the NaN clean while matching eager's loss.
#   modal run modal_fix_2606.py
import modal

app = modal.App("gemma4-2208-fix")

# sitecustomize.py is auto-imported by every python (incl. torchrun children) when
# /patch is on PYTHONPATH. FIX_MODE selects the intervention.
PATCH = r'''
import os
mode = os.environ.get("FIX_MODE", "none")
if mode == "math":
    import torch
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    print("[FIX] forced MATH sdpa backend", flush=True)
elif mode == "fp32":
    import torch
    import transformers.integrations.sdpa_attention as _m
    _orig = _m.sdpa_attention_forward
    def _fp32(module, query, key, value, attention_mask=None, **kw):
        qd = query.dtype
        am = attention_mask
        if am is not None and torch.is_tensor(am) and am.dtype.is_floating_point:
            am = am.float()
        out, w = _orig(module, query.float(), key.float(), value.float(), am, **kw)
        return out.to(qd), (w.to(qd) if torch.is_tensor(w) else w)
    _m.sdpa_attention_forward = _fp32
    for modname in ("transformers.modeling_utils", "transformers.masking_utils"):
        try:
            reg = __import__(modname, fromlist=["ALL_ATTENTION_FUNCTIONS"]).ALL_ATTENTION_FUNCTIONS
            for attr in ("_global_mapping", "_local_mapping"):
                d = getattr(reg, attr, None)
                if isinstance(d, dict) and "sdpa" in d:
                    d["sdpa"] = _fp32
        except Exception:
            pass
    print("[FIX] fp32 sdpa attention (upcast q/k/v)", flush=True)
'''

image = (modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.06", add_python=None)
         .pip_install("qwen-vl-utils")
         .run_commands("mkdir -p /patch",
                       f"cat > /patch/sitecustomize.py <<'PYEOF'\n{PATCH}\nPYEOF"))

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100:2", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def fix(steps: int = 28, only: str = ""):
    import os, subprocess, re
    tok = os.environ.get("HF_TOKEN", "")
    base = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        base[k] = tok
    base["TOKENIZERS_PARALLELISM"] = "false"
    base["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    import time

    def run(label, attn, fix_mode):
        env = dict(base)
        env["FIX_MODE"] = fix_mode
        env["PYTHONPATH"] = "/patch:" + env.get("PYTHONPATH", "")
        # --standalone => a fresh random rendezvous port each run (no collisions
        # across sequential torchruns in the same container).
        cmd = [
            "torchrun", "--standalone", "--nproc-per-node=2",
            "examples/vlm_finetune/finetune.py",
            "-c", "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
            "--step_scheduler.local_batch_size", "2",
            "--model.attn_implementation", attn,
            "--step_scheduler.max_steps", str(steps),
        ]
        p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        steps_seen, first_nan, patched = [], None, "[FIX]" in out
        for m in re.finditer(r"step\s+(\d+)\b.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", out):
            s, loss, gn = int(m.group(1)), m.group(2), m.group(3)
            steps_seen.append((s, loss, gn))
            if first_nan is None and re.search(r"nan|inf", loss + " " + gn, re.I):
                first_nan = s
        last = steps_seen[-1] if steps_seen else None
        print(f"\n===== {label} (attn={attn}, fix={fix_mode}, patch_active={patched}) =====", flush=True)
        print(f"   first_nan={first_nan}  n_steps={len(steps_seen)}  rc={p.returncode}", flush=True)
        if last:
            print(f"   last step {last[0]}: loss={last[1]} grad_norm={last[2]}", flush=True)
        if p.returncode != 0:              # dump why on ANY failure (5 steps != clean!)
            import re as _re
            lines = [x for x in out.splitlines() if x.strip() and "it/s]" not in x]
            print("   --- failure signatures ---", flush=True)
            for l in lines:
                if _re.search(r"Error|Exception|OutOfMemory|out of memory|assert|"
                              r"RuntimeError|CUDA|NCCL|killed|SIGKILL|Traceback", l):
                    print("   ", l[:200], flush=True)
            print("   --- tail ---", flush=True)
            for l in lines[-25:]:
                print("   ", l[:200], flush=True)
        time.sleep(5)                      # let GPU/ports free before the next run
        return {"label": label, "first_nan": first_nan, "n": len(steps_seen),
                "rc": p.returncode, "last_loss": last[1] if last else None}

    variants = {
        "eager":     ("eager", "none"),
        "sdpa_math": ("sdpa", "math"),
        "sdpa_fp32": ("sdpa", "fp32"),
    }
    picks = only.split(",") if only else list(variants)
    results = [run(name, *variants[name]) for name in picks if name in variants]
    print("\n==== FIX SUMMARY (H100:2, 26.06) ====", flush=True)
    for r in results:
        verdict = f"NaN@{r['first_nan']}" if r["first_nan"] is not None else f"CLEAN/{r['n']} (loss {r['last_loss']})"
        print(f"  {r['label']:14s} {verdict}", flush=True)
    return results


@app.local_entrypoint()
def main(steps: int = 28, only: str = ""):
    print(fix.remote(steps=steps, only=only))
