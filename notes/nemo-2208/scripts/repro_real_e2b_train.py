# Frugal multi-step training on REAL gemma-4-E2B to reproduce the "NaN after a
# few steps" under sdpa vs eager. Freeze all but the last K decoder layers (grad
# + optimizer state stay small), lbs=2 padded batches, AdamW. Run eager first,
# restore the trainable weights, run sdpa, compare NaN onset.
import copy, gc, sys
import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
from repro_real_e2b import get_text_model, set_impl

MODEL = "google/gemma-4-E2B-it"
DEV = "cuda"
STEPS = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 120
K = 4                     # train last K decoder layers
LR = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 1e-4

PROMPTS = [
    "Explain how attention works in transformers, covering queries, keys and values.",
    "Hi.",
    "Write a short poem about the ocean at dawn and the color of the sky.",
    "List three prime numbers.",
    "Describe the process of photosynthesis in plants in a couple of sentences.",
    "2+2=?",
]


def make_batch(tok, i):
    a, b = PROMPTS[i % len(PROMPTS)], PROMPTS[(i * 3 + 1) % len(PROMPTS)]
    enc = tok([a, b], return_tensors="pt", padding=True)
    ids = enc.input_ids.to(DEV)
    attn = enc.attention_mask.to(DEV)
    labels = ids.clone()
    labels[attn == 0] = -100
    return ids, attn, labels


def train(model, tok, impl, init_state, lm_head):
    # restore trainable weights to the shared starting point
    text = get_text_model(model)
    tlayers = list(text.layers)[-K:]
    with torch.no_grad():
        for lyr, st in zip(tlayers, init_state):
            for p, p0 in zip(lyr.parameters(), st):
                p.copy_(p0)
    set_impl(model, impl)
    for p in model.parameters():
        p.requires_grad_(False)
    tparams = []
    for lyr in tlayers:
        for p in lyr.parameters():
            p.requires_grad_(True); tparams.append(p)
    opt = torch.optim.AdamW(tparams, lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    first_nan, losses = None, []
    for step in range(STEPS):
        ids, attn, labels = make_batch(tok, step)
        h = text(input_ids=ids, attention_mask=attn).last_hidden_state
        logits = lm_head(h).float()
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        losses.append(float(loss.detach()))
        if first_nan is None and not torch.isfinite(loss):
            first_nan = step
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if first_nan is not None and step >= first_nan + 1:
            break
    del opt; gc.collect(); torch.cuda.empty_cache()
    return first_nan, losses


if __name__ == "__main__":
    print(f"torch={torch.__version__} steps={STEPS} K={K} lr={LR}")
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "right"
    model = Gemma4ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    text = get_text_model(model)
    # frozen tied lm_head for the loss
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        lm_head = torch.nn.Linear(model.config.text_config.hidden_size,
                                  model.config.text_config.vocab_size, bias=False).to(DEV, torch.bfloat16)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    # snapshot the last-K layers' initial weights (shared start for both impls)
    init_state = [[p.detach().clone() for p in lyr.parameters()] for lyr in list(text.layers)[-K:]]
    print(f"loaded; GPU={torch.cuda.memory_allocated()/1e9:.1f}GB")
    for impl in ("eager", "sdpa"):
        fn, losses = train(model, tok, impl, init_state, lm_head)
        tag = f"NaN@step{fn}" if fn is not None else "no NaN"
        print(f"  {impl:6s}: {tag:12s} | losses[:5]={[round(x,3) for x in losses[:5]]} "
              f"[-3:]={[round(x,3) for x in losses[-3:]]}")
