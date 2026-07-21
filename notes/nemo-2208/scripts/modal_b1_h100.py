# Phase B1 (~$1-2): single H100 — reproduce #2208 on hardware that HAS the suspect
# kernels (Hopper cuDNN-attn + real head_dim=512 backend selection), which the
# local 4060 Ti (Ada) lacks.
#
# Experiment: real google/gemma-4-E2B-it, bf16, gradient-checkpointing ON (exercises
# the act-ckpt recompute path #1883 uses), length-imbalanced right-padded batch,
# AdamW, ~80 steps. Run 4 ways and compare grad_norm trajectory + first-NaN step +
# WHICH module goes NaN first (per-module backward hooks):
#     (a) sdpa DEFAULT  — all backends enabled, kernel auto-picks per layer (MIXED:
#         sliding head_dim=256 can use flash/cudnn, global head_dim=512 cannot)
#     (b) sdpa MATH-only    — one deterministic backend for every layer
#     (c) sdpa EFFICIENT-only
#     (d) eager             — the shipped workaround
# Hypothesis: (a) NaNs, (b)/(d) don't  => fix = pin one sdpa backend [Automodel-side].
#
#   modal run modal_b1_h100.py --steps 80
import modal

app = modal.App("gemma4-2208-b1")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "transformers>=5.12", "accelerate", "safetensors",
                 "sentencepiece", "huggingface_hub", "numpy")
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100", timeout=45 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def b1(model_id: str = "google/gemma-4-E2B-it", steps: int = 80, lr: float = 2e-4):
    import os, torch, torch.nn as nn
    from torch.nn.attention import SDPBackend
    import transformers
    from transformers import AutoTokenizer
    tok_env = os.environ.get("HF_TOKEN", "")
    print("STACK torch", torch.__version__, "cuda", torch.version.cuda,
          "transformers", transformers.__version__, "gpu", torch.cuda.get_device_name(0), flush=True)

    # ---- isolated head_dim=512 backend availability ON THIS GPU (Hopper) --------
    import torch.nn.functional as F
    print("\n=== isolated head_dim backend availability (Hopper) ===", flush=True)
    from torch.nn.attention import sdpa_kernel
    for D in (256, 512):
        avail = []
        for name, be in [("FLASH", SDPBackend.FLASH_ATTENTION),
                         ("MEM_EFF", SDPBackend.EFFICIENT_ATTENTION),
                         ("CUDNN", SDPBackend.CUDNN_ATTENTION),
                         ("MATH", SDPBackend.MATH)]:
            try:
                q = torch.randn(1, 2, 128, D, device="cuda", dtype=torch.bfloat16)
                with sdpa_kernel([be]):
                    F.scaled_dot_product_attention(q, q, q, is_causal=True)
                avail.append(name)
            except Exception:
                pass
        print(f"  head_dim={D}: available backends = {avail}", flush=True)

    # ---- load real model --------------------------------------------------------
    from transformers import Gemma4ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(model_id, token=tok_env)
    tok.padding_side = "right"

    # length-imbalanced batch -> heavy right padding on the short rows
    PROMPTS = [
        "Explain in thorough detail how self-attention works: queries, keys, values, scaling, and softmax. " * 6,
        "Hi.",
        "Write a long, vivid poem about the ocean at dawn, the colors of the sky, and the sound of the waves. " * 6,
        "2+2=?",
    ]

    def make_batch(step):
        a = PROMPTS[step % len(PROMPTS)]; b = PROMPTS[(step * 3 + 1) % len(PROMPTS)]
        enc = tok([a, b], return_tensors="pt", padding=True, truncation=True, max_length=896)
        ids = enc.input_ids.cuda(); am = enc.attention_mask.cuda()
        labels = ids.clone(); labels[am == 0] = -100
        return ids, am, labels

    def set_global_backends(backends):
        """Persist backend constraints through backward/recompute (like Automodel's
        _set_global_sdpa_backends). None = leave torch defaults (all enabled)."""
        allow = {b.name for b in backends} if backends else None
        for bname, setter in [("FLASH_ATTENTION", "enable_flash_sdp"),
                              ("EFFICIENT_ATTENTION", "enable_mem_efficient_sdp"),
                              ("MATH", "enable_math_sdp"),
                              ("CUDNN_ATTENTION", "enable_cudnn_sdp")]:
            fn = getattr(torch.backends.cuda, setter, None)
            if fn:
                fn(True if allow is None else (bname in allow))

    def run(label, impl, backends):
        torch.manual_seed(0)
        set_global_backends(backends if impl == "sdpa" else None)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, token=tok_env, attn_implementation=impl).cuda()
        # faithful: gradient checkpointing ON (the act-ckpt recompute path)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        # train the language model; freeze vision/audio towers + embeddings (memory + focus)
        for n, p in model.named_parameters():
            p.requires_grad_(not any(k in n for k in ("vision", "audio", "embed_tokens")))
        tparams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tparams, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        model.train()

        # per-module backward hook: record grad-norm of each decoder layer's output grad
        first_nan = {"step": None, "where": None}
        log = []
        for step in range(steps):
            ids, am, labels = make_batch(step)
            out = model(input_ids=ids, attention_mask=am, labels=labels)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # find first non-finite grad + its param name (the "where")
            gsq = 0.0; where_nan = None
            for n, p in model.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad
                if where_nan is None and not torch.isfinite(g).all():
                    where_nan = n
                gsq += float(g.detach().float().pow(2).sum())
            gnorm = gsq ** 0.5
            lval = float(loss.detach().float())
            log.append((step, lval, gnorm))
            if first_nan["step"] is None and (where_nan is not None or not torch.isfinite(loss)):
                first_nan = {"step": step, "where": where_nan or "loss"}
            opt.step()
            if step < 6 or (first_nan["step"] is not None and step <= first_nan["step"] + 1):
                mark = f"  <-- first NaN @ {first_nan['where']}" if first_nan["step"] == step else ""
                print(f"  [{label:16s}] step {step:3d} | loss {lval:9.4f} | grad_norm {gnorm:12.3f}{mark}", flush=True)
            if first_nan["step"] is not None and step >= first_nan["step"] + 2:
                break
        del model, opt; torch.cuda.empty_cache()
        gmax = max((g for _, _, g in log), default=float("nan"))
        return {"label": label, "first_nan": first_nan, "max_gnorm": gmax, "n": len(log)}

    results = []
    configs = [
        ("sdpa-DEFAULT", "sdpa", None),
        ("sdpa-MATH", "sdpa", [SDPBackend.MATH]),
        ("sdpa-EFFICIENT", "sdpa", [SDPBackend.EFFICIENT_ATTENTION]),
        ("eager", "eager", None),
    ]
    for label, impl, be in configs:
        print(f"\n===== {label} (grad-ckpt ON, lbs=2 imbalanced, lr={lr}) =====", flush=True)
        try:
            results.append(run(label, impl, be))
        except Exception as e:
            import traceback; traceback.print_exc()
            results.append({"label": label, "error": repr(e)})

    print("\n==== SUMMARY ====")
    for r in results:
        if "error" in r:
            print(f"  {r['label']:16s} ERROR {r['error'][:80]}")
        else:
            fn = r["first_nan"]
            s = f"NaN@step{fn['step']} ({fn['where']})" if fn["step"] is not None else f"clean/{r['n']} steps"
            print(f"  {r['label']:16s} {s:32s} max_gnorm={r['max_gnorm']:.2e}")
    return results


@app.local_entrypoint()
def main(steps: int = 80):
    b1.remote(steps=steps)
