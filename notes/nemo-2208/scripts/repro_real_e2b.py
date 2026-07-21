# Real-weights repro for #2208: load the actual gated google/gemma-4-E2B-it and
# compare sdpa vs eager on a right-padded lbs=2 batch, with REAL activation
# magnitudes. Memory-frugal: load once (10.25GB), toggle _attn_implementation,
# freeze all params (no 10GB grad buffers), require grad only on input embeddings.
#
# Question: do real weights make the sdpa path produce inf/NaN (or a much larger
# divergence / grad blowup) where eager stays finite?
import gc
import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

MODEL = "google/gemma-4-E2B-it"
DEV = "cuda"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    model = Gemma4ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)          # frugal: no param-grad buffers
    return tok, model


def get_text_model(model):
    # Gemma4ForConditionalGeneration -> .model (Gemma4Model) -> .language_model (text)
    lm = getattr(model, "model", model)
    return getattr(lm, "language_model", lm)


def set_impl(model, impl):
    model.config._attn_implementation = impl
    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = impl
    for m in model.modules():
        if hasattr(m, "config"):
            try:
                m.config._attn_implementation = impl
            except Exception:
                pass


def make_batch(tok):
    prompts = [
        "Explain in detail how a transformer attention mechanism works, step by step, "
        "including queries, keys, values, and the softmax normalization.",
        "What is 2+2?",   # much shorter -> right padding when batched
    ]
    enc = tok(prompts, return_tensors="pt", padding=True)
    return enc.input_ids.to(DEV), enc.attention_mask.to(DEV)


@torch.no_grad()
def forward_compare(tok, model):
    ids, attn = make_batch(tok)
    print(f"batch shape={tuple(ids.shape)} real_lens={attn.sum(1).tolist()}")
    text = get_text_model(model)
    outs = {}
    for impl in ("eager", "sdpa"):
        set_impl(model, impl)
        h = text(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        outs[impl] = h
        print(f"  [{impl}] fwd nan={bool(torch.isnan(h).any())} inf={bool(torch.isinf(h).any())} "
              f"mean|h|={h.abs().mean().item():.3e} max|h|={h.abs().max().item():.3e}")
    d = (outs["sdpa"] - outs["eager"]).abs()
    real = attn.unsqueeze(-1).bool().expand_as(d)
    mag = outs["eager"][real].abs().mean().item()
    print(f"  DIVERGENCE real: max={d[real].max().item():.3e} mean={d[real].mean().item():.3e} "
          f"REL={d[real].mean().item()/mag:.3e}")
    return ids, attn


def backward_compare(tok, model, ids, attn, n_train_layers=2):
    """Memory-frugal backward: keep input_ids path (cheap per-layer inputs),
    unfreeze only the last few decoder layers so grad buffers stay small, and
    compare grad NaN/blowup between sdpa and eager."""
    text = get_text_model(model)
    layers = list(text.layers)
    trainable = layers[-n_train_layers:]
    for impl in ("eager", "sdpa"):
        set_impl(model, impl)
        for p in model.parameters():
            p.requires_grad_(False)
        tparams = []
        for lyr in trainable:
            for p in lyr.parameters():
                p.requires_grad_(True)
                tparams.append(p)
        model.zero_grad(set_to_none=True)
        h = text(input_ids=ids, attention_mask=attn).last_hidden_state
        keep = attn.unsqueeze(-1).to(h.dtype)
        loss = (h * keep).float().pow(2).mean()
        loss.backward()
        gflat = torch.cat([p.grad.float().flatten() for p in tparams if p.grad is not None])
        print(f"  [{impl}] bwd loss={float(loss):.4e} grad_nan={bool(torch.isnan(gflat).any())} "
              f"grad_inf={bool(torch.isinf(gflat).any())} grad_norm={gflat.norm().item():.4e} "
              f"grad_absmax={gflat.abs().max().item():.4e}")
        del h, loss, gflat
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"torch={torch.__version__}")
    tok, model = load()
    print(f"loaded; GPU mem alloc={torch.cuda.memory_allocated()/1e9:.2f}GB")
    ids, attn = forward_compare(tok, model)
    backward_compare(tok, model, ids, attn)
