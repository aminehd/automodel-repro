# Test the #2658 overflow pattern in the gemma4 CUSTOM-model mask flow:
# model.py:685 converts an incoming 4D mask to additive (finfo.min), then
# model.py:735 passes it to HF create_causal_mask. If HF ADDS its own finfo.min
# causal/padding plane on top of the incoming finfo.min, cells masked by BOTH
# sum to -3.39e38 + -3.39e38 -> bf16 -inf (the confirmed NaN-grad hazard).
import json, os
import torch
from huggingface_hub import hf_hub_download
from transformers import Gemma4TextConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

DT = torch.bfloat16
DEV = "cuda"
FMIN = torch.finfo(DT).min


def e2b_cfg():
    tc = json.load(open(hf_hub_download("google/gemma-4-E2B-it", "config.json")))["text_config"]
    tc = {k: v for k, v in tc.items() if k != "architectures"}
    tc.pop("torch_dtype", None)
    return Gemma4TextConfig(**tc)


def report(name, m):
    if m is None:
        print(f"  {name}: None"); return
    if m.dtype == torch.bool:
        print(f"  {name}: bool, fully_masked_rows={int((~m).all(-1).sum())}"); return
    n_inf = int((m == float('-inf')).sum())
    print(f"  {name}: dtype={m.dtype} min={m.min().item():.3e} -inf_cells={n_inf} "
          f"{'*** OVERFLOW ***' if n_inf else 'ok'}")


def run(attn_impl):
    cfg = e2b_cfg()
    cfg._attn_implementation = attn_impl
    B, S = 2, 40
    emb = torch.zeros(B, S, cfg.hidden_size, dtype=DT, device=DEV)
    pos = torch.arange(S, device=DEV).unsqueeze(0).expand(B, -1)

    # Build a 4D ADDITIVE incoming mask (what model.py:685 produces from a 4D
    # bool mask): finfo.min at padded key columns, 0 elsewhere. This mimics a
    # ragged batch (sample 1 right-padded from position 25).
    add_in = torch.zeros(B, 1, S, S, dtype=DT, device=DEV)
    add_in[1, :, :, 25:] = FMIN

    print(f"\n=== attn_implementation={attn_impl}: incoming 4D ADDITIVE mask -> create_causal_mask ===")
    mk = dict(config=cfg, inputs_embeds=emb, attention_mask=add_in, past_key_values=None, position_ids=pos)
    try:
        report("full_attention   ", create_causal_mask(**mk))
        report("sliding_attention", create_sliding_window_causal_mask(**mk))
    except Exception as e:
        print(f"  raised: {type(e).__name__}: {str(e)[:160]}")

    # For contrast: the same but passing a 2D mask (the standard finetune path).
    m2d = torch.ones(B, S, dtype=torch.long, device=DEV); m2d[1, 25:] = 0
    mk2 = dict(config=cfg, inputs_embeds=emb, attention_mask=m2d, past_key_values=None, position_ids=pos)
    print(f"  --- (contrast) 2D mask path ---")
    report("full_attention 2D ", create_causal_mask(**mk2))


if __name__ == "__main__":
    print(f"torch={torch.__version__} finfo.min={FMIN:.3e}  (2*finfo.min overflows bf16 -> -inf)")
    for impl in ("eager", "sdpa"):
        run(impl)
