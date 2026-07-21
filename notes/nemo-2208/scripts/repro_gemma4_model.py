# Faithful repro for #2208 using the REAL gemma4 E2B text architecture (config
# is ungated). google/gemma-4-E2B-it = model_type gemma4, head_dim=256, MQA
# (kv_heads=1), num_kv_shared_layers=20/35, sliding_window=512, dense.
# We scale down depth/vocab but keep the architecture-specific knobs, then run
# padded lbs=2 under sdpa vs eager (identical init), fwd+bwd + multi-step.
import sys, json
import torch
from huggingface_hub import hf_hub_download
from transformers import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

DEV, DT = "cuda", torch.bfloat16
STEPS = 40
LBS, SEQ, PAD = 2, 40, 10


def real_text_cfg_dict():
    p = hf_hub_download("google/gemma-4-E2B-it", "config.json")
    return json.load(open(p))["text_config"]


def make_config():
    tc = real_text_cfg_dict()
    # Keep architecture-defining fields; shrink depth & vocab to fit/run fast.
    tc = dict(tc)
    N = 10
    lt = list(tc["layer_types"])[:N]        # real ordering: full_attention sits at idx 4
    assert "full_attention" in lt, lt
    first_full = lt.index("full_attention")
    tc["layer_types"] = lt
    tc["num_hidden_layers"] = N
    # Shared layers read KV from the last non-shared layer of their type, so the
    # full_attention layer must stay in the non-shared prefix -> kv_shared < N-first_full.
    tc["num_kv_shared_layers"] = N - (first_full + 1)   # =5 for first_full=4
    tc["vocab_size"] = 2048
    tc.pop("torch_dtype", None)
    cfg = Gemma4TextConfig(**{k: v for k, v in tc.items() if k != "architectures"})
    return cfg


def make_batch(cfg, gen):
    ids = torch.randint(1, cfg.vocab_size, (LBS, SEQ), generator=gen).to(DEV)
    attn = torch.ones(LBS, SEQ, dtype=torch.long, device=DEV)
    attn[1, SEQ - PAD:] = 0
    ids[1, SEQ - PAD:] = 0
    labels = ids.clone()
    labels[attn == 0] = -100
    return ids, attn, labels


def build(attn_impl, cfg):
    torch.manual_seed(0)
    m = Gemma4TextModel(cfg).to(DEV, DT)
    m.config._attn_implementation = attn_impl
    return m


def single_step(cfg):
    ids, attn, labels = make_batch(cfg, torch.Generator().manual_seed(1))
    res = {}
    for impl in ("eager", "sdpa"):
        m = build(impl, cfg).eval()
        for p in m.parameters():
            p.requires_grad_(True)
        h = m(input_ids=ids, attention_mask=attn).last_hidden_state
        keep = attn.unsqueeze(-1).to(h.dtype)
        loss = (h * keep).float().pow(2).mean()
        loss.backward()
        gnan = any(p.grad is not None and torch.isnan(p.grad).any() for p in m.parameters())
        res[impl] = dict(fwd_nan=bool(torch.isnan(h).any()), fwd_inf=bool(torch.isinf(h).any()),
                         grad_nan=bool(gnan), h=h.detach().float())
    diff = (res["sdpa"]["h"] - res["eager"]["h"]).abs()
    real = attn.unsqueeze(-1).bool().expand_as(diff)
    dr = diff[real].max().item()
    dp = diff[~real].max().item() if (~real).any() else 0.0
    print(f"[single] eager fwd_nan={res['eager']['fwd_nan']} grad_nan={res['eager']['grad_nan']} | "
          f"sdpa fwd_nan={res['sdpa']['fwd_nan']} fwd_inf={res['sdpa']['fwd_inf']} grad_nan={res['sdpa']['grad_nan']} | "
          f"max|sdpa-eager| REAL={dr:.3e} PAD={dp:.3e}")


def train(attn_impl, cfg, lr, use_ac):
    m = build(attn_impl, cfg).train()
    if use_ac:
        m.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(123)
    first_nan, losses = None, []
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(DEV, DT)
    torch.manual_seed(7)
    lm_head.reset_parameters()
    for step in range(STEPS):
        ids, attn, labels = make_batch(cfg, gen)
        h = m(input_ids=ids, attention_mask=attn).last_hidden_state
        logits = lm_head(h).float()
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        losses.append(float(loss.detach()))
        if first_nan is None and not torch.isfinite(loss):
            first_nan = step
        opt.zero_grad(); loss.backward(); opt.step()
        if first_nan is not None and step >= first_nan + 2:
            break
    return first_nan, losses


if __name__ == "__main__":
    lr = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    use_ac = "--ac" in sys.argv
    cfg = make_config()
    print(f"torch={torch.__version__} gemma4 head_dim={cfg.head_dim} kv_heads={cfg.num_key_value_heads} "
          f"kv_shared={cfg.num_kv_shared_layers}/{cfg.num_hidden_layers} sliding={cfg.sliding_window} "
          f"qpre={getattr(cfg,'query_pre_attn_scalar',None)} lr={lr} ac={use_ac}")
    single_step(cfg)
    for impl in ("eager", "sdpa"):
        fn, losses = train(impl, cfg, lr, use_ac)
        tag = f"NaN@step{fn}" if fn is not None else "no NaN"
        print(f"  {impl:6s}: {tag:12s} | losses[:6]={[round(x,3) for x in losses[:6]]} last={losses[-1]:.4g}")
