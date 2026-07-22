# Loss curve for PR #3141 review: gemma4_2b + SDPA, 100 steps with the fp32 fix,
# vs the plain-sdpa baseline (NaN @ step 22). Produces a shareable PNG + CSV.
#
#   modal run loss_curve_2606.py                 # baseline 30 + fix 100 -> png+csv
#   modal run loss_curve_2606.py --fix-steps 100 --baseline-steps 30
#
# Outputs (written next to this script's cwd):
#   out/gemma4_2b_sdpa_loss_curve.png
#   out/gemma4_2b_sdpa_fix.csv, out/gemma4_2b_sdpa_baseline.csv
import modal

app = modal.App("gemma4-2208-loss-curve")

FORK = "https://github.com/aminehd/Automodel.git"
BRANCH = "aminehd/fix/gemma4-sdpa-fp32-attn"

image = (
    modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.06", add_python=None)
    .pip_install("qwen-vl-utils", "matplotlib")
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


@app.function(image=image, gpu="H100:2", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def run_curves(fix_steps: int = 100, baseline_steps: int = 30):
    import os, subprocess, re
    tok = os.environ.get("HF_TOKEN", "")
    base = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        base[k] = tok
    base["TOKENIZERS_PARALLELISM"] = "false"
    base["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    base["PYTHONPATH"] = "/patch:" + base.get("PYTHONPATH", "")

    def train(steps, fix):
        env = dict(base)
        env["GEMMA4_FP32_FIX"] = "1" if fix else "0"
        cmd = [
            "torchrun", "--standalone", "--nproc-per-node=2",
            "examples/vlm_finetune/finetune.py",
            "-c", "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
            "--step_scheduler.local_batch_size", "2",
            "--model.attn_implementation", "sdpa",
            "--step_scheduler.max_steps", str(steps),
        ]
        print(f"===== {'FIX (fp32 SDPA)' if fix else 'BASELINE (plain sdpa)'}: {steps} steps =====", flush=True)
        p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        rows = []
        for m in re.finditer(r"step\s+(\d+)\b.*?loss\s+([^\s|]+).*?grad_norm\s+([^\s|]+)", out):
            def f(x):
                try:
                    return float(x)
                except ValueError:
                    return float("nan")
            rows.append((int(m.group(1)), f(m.group(2)), f(m.group(3))))
        first_nan = next((s for s, l, g in rows if l != l or g != g), None)
        print(f"  -> {len(rows)} steps, first_nan={first_nan}", flush=True)
        return rows

    fix = train(fix_steps, True)
    baseline = train(baseline_steps, False)

    # --- plot: loss (top) + grad_norm (bottom), fix vs baseline ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fs = [r[0] for r in fix]; fl = [r[1] for r in fix]; fg = [r[2] for r in fix]
    bs = [r[0] for r in baseline]; bl = [r[1] for r in baseline]; bg = [r[2] for r in baseline]
    b_nan = next((s for s, l, g in baseline if l != l or g != g), None)

    ax1.plot(fs, fl, color="#1f77b4", lw=2, label="SDPA + fp32 fix (PR #3141)")
    ax1.plot(bs, bl, color="#d62728", lw=1.5, ls="--", label="SDPA baseline")
    if b_nan is not None:
        ax1.axvline(b_nan, color="#d62728", ls=":", alpha=0.6)
        ax1.annotate(f"baseline NaN @ step {b_nan}", (b_nan, ax1.get_ylim()[1]),
                     color="#d62728", fontsize=9, va="top")
    ax1.set_ylabel("loss"); ax1.legend(); ax1.set_title("gemma4_2b + SDPA, lbs=2, 2xH100 (nemo-automodel:26.06)")
    ax1.grid(alpha=0.3)

    ax2.plot(fs, fg, color="#1f77b4", lw=2)
    ax2.plot(bs, bg, color="#d62728", lw=1.5, ls="--")
    if b_nan is not None:
        ax2.axvline(b_nan, color="#d62728", ls=":", alpha=0.6)
    ax2.set_ylabel("grad_norm"); ax2.set_xlabel("step"); ax2.grid(alpha=0.3)
    fig.tight_layout()

    import io
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130); buf.seek(0)
    png = buf.getvalue()
    print(f"\nfix: {len(fix)} steps (last loss {fl[-1]:.4f}), baseline NaN@{b_nan}", flush=True)
    return {"fix": fix, "baseline": baseline, "png": png}


@app.local_entrypoint()
def main(fix_steps: int = 100, baseline_steps: int = 30):
    import os
    res = run_curves.remote(fix_steps=fix_steps, baseline_steps=baseline_steps)
    os.makedirs("out", exist_ok=True)
    with open("out/gemma4_2b_sdpa_loss_curve.png", "wb") as f:
        f.write(res["png"])
    for name in ("fix", "baseline"):
        with open(f"out/gemma4_2b_sdpa_{name}.csv", "w") as f:
            f.write("step,loss,grad_norm\n")
            for s, l, g in res[name]:
                f.write(f"{s},{l},{g}\n")
    print("wrote out/gemma4_2b_sdpa_loss_curve.png + fix/baseline CSVs")
    print("fix last loss:", res["fix"][-1][1], "| fix steps:", len(res["fix"]))
