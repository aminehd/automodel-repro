# Throughput + peak-memory comparison for PR #3141: SDPA + fp32 fix vs eager.
# gemma4_2b, lbs=2, activation-checkpointing on (so eager fits on 2xH100), first
# ~20 steps. The recipe already logs "mem ... GiB" and "tps ..." per step, so we
# just parse them.
#
#   modal run throughput_mem_2606.py
import modal

app = modal.App("gemma4-2208-throughput")

FORK = "https://github.com/aminehd/Automodel.git"
BRANCH = "aminehd/fix/gemma4-sdpa-fp32-attn"

image = (
    modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.06", add_python=None)
    .pip_install("qwen-vl-utils")
    .run_commands(
        f"git clone --branch {BRANCH} --depth 1 {FORK} /fix",
        "mkdir -p /patch",
        "cp /fix/nemo_automodel/components/models/gemma4_moe/sdpa_fp32.py /patch/_gemma4_sdpa_fp32.py",
        "cat > /patch/sitecustomize.py <<'PYEOF'\n"
        "import os\n"
        "if os.environ.get('GEMMA4_FP32_FIX') == '1':\n"
        "    import _gemma4_sdpa_fp32\n"
        "    _gemma4_sdpa_fp32.enable_gemma4_sdpa_fp32()\n"
        "    print('[FIX] gemma4 fp32 SDPA enabled', flush=True)\n"
        "PYEOF",
    )
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100:2", timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def compare(steps: int = 22, only: str = ""):
    import os, subprocess, re, statistics
    tok = os.environ.get("HF_TOKEN", "")
    base = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        base[k] = tok
    base["TOKENIZERS_PARALLELISM"] = "false"
    base["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    base["PYTHONPATH"] = "/patch:" + base.get("PYTHONPATH", "")

    # step N | ... | mem X GiB | tps T(.../gpu) | ...
    row = re.compile(r"step\s+(\d+)\b.*?mem\s+([\d.]+)\s*GiB.*?tps\s+([\d.]+)", re.I)

    def run(label, attn, fix):
        env = dict(base)
        env["GEMMA4_FP32_FIX"] = "1" if fix else "0"
        cmd = [
            "torchrun", "--standalone", "--nproc-per-node=2",
            "examples/vlm_finetune/finetune.py",
            "-c", "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
            "--step_scheduler.local_batch_size", "2",
            "--model.attn_implementation", attn,
            "--step_scheduler.max_steps", str(steps),
            "--distributed.activation_checkpointing", "true",
        ]
        print(f"===== {label} (attn={attn}, AC on) =====", flush=True)
        p = subprocess.run(cmd, cwd="/opt/Automodel", capture_output=True, text=True, env=env)
        out = p.stdout + "\n" + p.stderr
        rows = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in row.finditer(out)]
        oom = bool(re.search(r"out of memory|OutOfMemory", out, re.I))
        if not rows:
            print(f"   no steps parsed (OOM={oom}, rc={p.returncode})", flush=True)
            for l in out.splitlines()[-15:]:
                print("   ", l[:160])
            return {"label": label, "rows": [], "oom": oom, "rc": p.returncode}
        # steady-state: skip first 5 warmup steps
        steady = [r for r in rows if r[0] >= 5]
        tps = [r[2] for r in steady] or [r[2] for r in rows]
        peak_mem = max(r[1] for r in rows)
        med_tps = statistics.median(tps)
        print(f"   steps {rows[0][0]}-{rows[-1][0]} | peak mem {peak_mem:.2f} GiB | median tps {med_tps:.1f}", flush=True)
        return {"label": label, "peak_mem": peak_mem, "median_tps": med_tps, "n": len(rows),
                "oom": oom, "rows": rows}

    fix = run("SDPA + fp32 fix", "sdpa", True) if only in ("", "fix") else {"label": "SDPA + fp32 fix", "peak_mem": None, "oom": False}
    eager = run("eager", "eager", False) if only in ("", "eager") else {"label": "eager", "peak_mem": None, "oom": False}

    print("\n==== THROUGHPUT / MEMORY (gemma4_2b, lbs=2, 2xH100, AC on, first ~20 steps) ====", flush=True)
    print(f"{'config':22s} {'peak mem (GiB)':>16s} {'median tps':>14s}", flush=True)
    for r in (fix, eager):
        if r.get("peak_mem") is None:
            print(f"{r['label']:22s} {'OOM' if r['oom'] else 'n/a':>16s} {'-':>14s}", flush=True)
        else:
            print(f"{r['label']:22s} {r['peak_mem']:>16.2f} {r['median_tps']:>14.1f}", flush=True)
    return {"fix": fix, "eager": eager}


@app.local_entrypoint()
def main(steps: int = 22, only: str = ""):
    import os
    res = compare.remote(steps=steps, only=only)
    os.makedirs("out", exist_ok=True)
    for key in ("fix", "eager"):
        rows = res.get(key, {}).get("rows")
        if rows:
            path = f"out/perstep_{key}.csv"
            with open(path, "w") as f:
                f.write("step,mem_gib,tps\n")
                for s, m, t in rows:
                    f.write(f"{s},{m},{t}\n")
            print("wrote", path, f"({len(rows)} steps)")
