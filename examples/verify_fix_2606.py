# Shareable reproduction of the #2208 FIX.
#
# Runs @athitten's exact reproducer on the faithful stack
# (nvcr.io/nvidia/nemo-automodel:26.06 + 2xH100) with the fp32-SDPA fix from the
# PR branch installed. Baseline (plain sdpa) NaNs at step 22; with the fix,
# training runs clean.
#
#   PR:     https://github.com/NVIDIA-NeMo/Automodel/pull/3141
#   branch: aminehd/Automodel @ aminehd/fix/gemma4-sdpa-fp32-attn
#
#   modal run verify_fix_2606.py                 # run the fix (expect: clean)
#   modal run verify_fix_2606.py --baseline      # run plain sdpa (expect: NaN@22)
import modal

app = modal.App("gemma4-2208-verify-fix")

FORK = "https://github.com/aminehd/Automodel.git"
BRANCH = "aminehd/fix/gemma4-sdpa-fp32-attn"

# Pull the fix branch's real sdpa_fp32.py and enable it via sitecustomize — exactly
# what the branch's from_pretrained hook does (calls enable_gemma4_sdpa_fp32()).
image = (
    modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.06", add_python=None)
    .pip_install("qwen-vl-utils")
    .run_commands(
        f"git clone --branch {BRANCH} --depth 1 {FORK} /fix",
        "mkdir -p /patch",
        "cp /fix/nemo_automodel/components/models/gemma4_moe/sdpa_fp32.py "
        "/patch/_gemma4_sdpa_fp32.py",
        "cat > /patch/sitecustomize.py <<'PYEOF'\n"
        "import os\n"
        "if os.environ.get('GEMMA4_FP32_FIX') == '1':\n"
        "    import _gemma4_sdpa_fp32\n"
        "    _gemma4_sdpa_fp32.enable_gemma4_sdpa_fp32()\n"
        "    print('[FIX] gemma4 fp32 SDPA enabled from PR branch', flush=True)\n"
        "PYEOF",
    )
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100:2", timeout=45 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def run(steps: int = 30, baseline: bool = False):
    import os, subprocess, re
    tok = os.environ.get("HF_TOKEN", "")
    env = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        env[k] = tok
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = "/patch:" + env.get("PYTHONPATH", "")
    env["GEMMA4_FP32_FIX"] = "0" if baseline else "1"   # off = reproduce the NaN

    cmd = [
        "torchrun", "--standalone", "--nproc-per-node=2",
        "examples/vlm_finetune/finetune.py",
        "-c", "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
        "--step_scheduler.local_batch_size", "2",
        "--model.attn_implementation", "sdpa",
        "--step_scheduler.max_steps", str(steps),
    ]
    label = "BASELINE (no fix)" if baseline else "WITH FIX (fp32 SDPA)"
    print(f"===== {label} =====", flush=True)
    p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr

    fix_active = "[FIX] gemma4 fp32 SDPA enabled" in out
    steps_seen, first_nan = [], None
    for m in re.finditer(r"step\s+(\d+)\b.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", out):
        s, loss, gn = int(m.group(1)), m.group(2), m.group(3)
        steps_seen.append((s, loss, gn))
        if first_nan is None and re.search(r"nan|inf", loss + " " + gn, re.I):
            first_nan = s
    for s, loss, gn in steps_seen[:3] + steps_seen[-3:]:
        print(f"   step {s:3d} | loss {loss:>10} | grad_norm {gn:>12}", flush=True)
    print(f"\nfix_active={fix_active}  first_nan={first_nan}  n_steps={len(steps_seen)}", flush=True)
    if baseline:
        print("RESULT:", "reproduced NaN ✓" if first_nan is not None else "no NaN (unexpected)", flush=True)
    else:
        print("RESULT:", "FIX WORKS ✓ (no NaN)" if first_nan is None and len(steps_seen) >= steps - 2
              else "FIX FAILED", flush=True)
    return {"fix_active": fix_active, "first_nan": first_nan, "n_steps": len(steps_seen)}


@app.local_entrypoint()
def main(steps: int = 30, baseline: bool = False):
    print(run.remote(steps=steps, baseline=baseline))
