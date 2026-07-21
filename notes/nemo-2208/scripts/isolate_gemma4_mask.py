# Test the #2658 root-cause pattern for gemma4 (#2208): does building the 4D
# additive attention mask for a PADDED bf16 batch produce -inf cells (from
# summing two finfo.min planes: causal/sliding + padding)? An -inf additive
# mask is the confirmed NaN-grad hazard. This is single-GPU cheap — just the
# mask builders the custom gemma4 model calls (modeling path for E2B: HF
# create_causal_mask / create_sliding_window_causal_mask).
import os, json
import torch
from huggingface_hub import hf_hub_download
from transformers import Gemma4TextConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

DT = torch.bfloat16
DEV = "cuda"


def e2b_cfg():
    tc = json.load(open(hf_hub_download("google/gemma-4-E2B-it", "config.json")))["text_config"]
    tc = {k: v for k, v in tc.items() if k != "architectures"}
    tc.pop("torch_dtype", None)
    return Gemma4TextConfig(**tc)


def check(name, mask):
    if mask is None:
        print(f"  {name}: None (SDPA is_causal skip)")
        return
    if isinstance(mask, torch.Tensor):
        if mask.dtype == torch.bool:
            print(f"  {name}: shape={tuple(mask.shape)} dtype=bool (SDPA boolean mask) "
                  f"fully_masked_rows={int((~mask).all(-1).sum().item())}")
            return
        has_inf = torch.isinf(mask).any().item()
        has_neg_inf = (mask == float("-inf")).any().item()
        n_neginf = int((mask == float("-inf")).sum().item())
        mn = mask.min().item()
        finfo_min = torch.finfo(mask.dtype).min
        print(f"  {name}: shape={tuple(mask.shape)} dtype={mask.dtype} min={mn:.3e} "
              f"finfo.min={finfo_min:.3e} | -inf cells={n_neginf} has_inf={has_inf}")
    else:
        print(f"  {name}: type={type(mask).__name__} (not a plain tensor)")


def build_masks(attn_impl):
    cfg = e2b_cfg()
    cfg._attn_implementation = attn_impl
    B, S = 2, 40
    inputs_embeds = torch.zeros(B, S, cfg.hidden_size, dtype=DT, device=DEV)
    attention_mask = torch.ones(B, S, dtype=torch.long, device=DEV)
    attention_mask[1, 25:] = 0                       # right-pad sample 1 (lbs>=2)
    position_ids = torch.arange(S, device=DEV).unsqueeze(0).expand(B, -1)
    mk = dict(config=cfg, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
              past_key_values=None, position_ids=position_ids)
    print(f"\n=== attn_implementation={attn_impl} (padded lbs=2, bf16) ===")
    check("full_attention   ", create_causal_mask(**mk))
    check("sliding_attention", create_sliding_window_causal_mask(**mk))


if __name__ == "__main__":
    print(f"torch={torch.__version__}")
    for impl in ("eager", "sdpa"):
        build_masks(impl)
