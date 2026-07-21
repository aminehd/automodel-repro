# Modal repro for NVIDIA-NeMo/Automodel #2208 on a real multi/large GPU.
# Stage 1: real gemma-4-E2B, whole-language-model training, lbs=2 padded,
# sdpa vs eager, logging grad_norm every step (issue #1883 shows grad_norm
# goes NaN before loss). Runs on 1xA100-80GB (fits full model + AdamW).
#
#   modal run modal_repro.py
import modal

app = modal.App("gemma4-2208-repro")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.10.0",
        "transformers>=5.12",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "numpy",
    )
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=60 * 45,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def repro(model_id: str = "google/gemma-4-E2B-it", steps: int = 50, lr: float = 1e-4,
          train_whole: bool = True):
    import os, torch
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(model_id, token=os.environ["HF_TOKEN"])
    tok.padding_side = "right"

    PROMPTS = [
        "Explain how attention works in transformers, covering queries, keys and values in detail. " * 3,
        "Hi.",
        "Write a long detailed poem about the ocean at dawn, the color of the sky, and the sound of waves. " * 3,
        "List three prime numbers.",
        "Describe the full process of photosynthesis in plants, step by step, with the chemical reactions. " * 3,
        "2+2=?",
        "Summarize the history of the Roman empire in several detailed paragraphs covering its rise and fall. " * 2,
        "Ok.",
    ]

    def make_batch(i):
        a, b = PROMPTS[i % len(PROMPTS)], PROMPTS[(i * 3 + 1) % len(PROMPTS)]
        enc = tok([a, b], return_tensors="pt", padding=True, truncation=True, max_length=768)
        ids = enc.input_ids.cuda()
        attn = enc.attention_mask.cuda()
        labels = ids.clone()
        labels[attn == 0] = -100
        return ids, attn, labels

    def run(impl):
        torch.manual_seed(0)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, token=os.environ["HF_TOKEN"]).cuda()
        model.config._attn_implementation = impl
        model.config.text_config._attn_implementation = impl
        for m in model.modules():
            if hasattr(m, "config"):
                try: m.config._attn_implementation = impl
                except Exception: pass
        # Faithful-ish freezing: freeze vision/audio towers + embeddings, train the rest.
        for n, p in model.named_parameters():
            p.requires_grad_(not ("vision" in n or "audio" in n or "embed_tokens" in n))
        tparams = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tparams, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        model.train()
        log = []
        first_nan = None
        for step in range(steps):
            ids, attn, labels = make_batch(step)
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(tparams, 1e9)  # measure, don't clip
            lval = float(loss.detach().float())
            gval = float(gnorm.float())
            log.append((step, lval, gval))
            if first_nan is None and not (torch.isfinite(loss) and torch.isfinite(gnorm)):
                first_nan = step
            opt.step()
            if step < 15 or (first_nan is not None and step <= first_nan + 1):
                print(f"  [{impl}] step {step:3d} | loss {lval:9.4f} | grad_norm {gval:12.4f}"
                      + ("  <-- NaN" if first_nan == step else ""))
            if first_nan is not None and step >= first_nan + 2:
                break
        del model, opt; torch.cuda.empty_cache()
        return impl, first_nan, log

    results = {}
    for impl in ("eager", "sdpa"):
        print(f"\n===== {impl} (whole-LM train, lbs=2, lr={lr}) =====")
        impl_, fn, log = run(impl)
        results[impl_] = fn
        print(f"  -> {impl}: {'NaN at step '+str(fn) if fn is not None else 'no NaN in '+str(steps)+' steps'}")

    print("\n==== SUMMARY ====")
    for impl, fn in results.items():
        print(f"  {impl}: {'NaN@'+str(fn) if fn is not None else 'no NaN'}")
    return results


@app.local_entrypoint()
def main(model_id: str = "google/gemma-4-E2B-it", steps: int = 50, lr: float = 1e-4):
    print(repro.remote(model_id=model_id, steps=steps, lr=lr))
