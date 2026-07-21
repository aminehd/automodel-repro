# Minimal deterministic repro for NVIDIA-NeMo/Automodel issue #2208.
#
# Hypothesis under test: a *fully-masked query row* in the attention mask makes
# PyTorch's fused SDPA return NaN, while HF's eager attention (which fills the
# mask with a large *finite* negative, torch.finfo(dtype).min) stays finite.
# That asymmetry is exactly "eager fine, sdpa NaN".
#
# We do NOT need the gemma4 model or any download for this: it isolates the
# masked-softmax numerics. Run:  python3 repro_masked_softmax_nan.py
import torch
import torch.nn.functional as F

torch.manual_seed(0)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
B, H, Sq, Sk, D = 1, 2, 4, 4, 8


def eager_attention(q, k, v, additive_mask):
    """HF-style eager path: scores + additive mask, then softmax, then @ v.

    In HF the additive mask uses torch.finfo(dtype).min for masked positions,
    NOT -inf. A fully-masked row of finfo.min softmaxes to a (finite) uniform
    distribution rather than 0/0 = NaN.
    """
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = (q @ k.transpose(-1, -2)) * scale
    scores = scores + additive_mask
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


def make_masks(fully_masked_row: int | None):
    """Build a causal mask; optionally force one query row to be fully masked
    (all keys forbidden), which is what a padded/left-padded or image-masked
    query position looks like once the collate + mask builder is done.

    Returns (bool_mask, additive_inf, additive_finfo) where True == allowed.
    """
    allowed = torch.tril(torch.ones(Sq, Sk, dtype=torch.bool, device=DEV))
    if fully_masked_row is not None:
        allowed[fully_masked_row, :] = False

    neg_inf = torch.zeros(Sq, Sk, device=DEV, dtype=DTYPE)
    neg_inf.masked_fill_(~allowed, float("-inf"))

    finfo = torch.zeros(Sq, Sk, device=DEV, dtype=DTYPE)
    finfo.masked_fill_(~allowed, torch.finfo(DTYPE).min)

    return allowed, neg_inf, finfo


def run(label, fully_masked_row):
    q = torch.randn(B, H, Sq, D, device=DEV, dtype=DTYPE)
    k = torch.randn(B, H, Sk, D, device=DEV, dtype=DTYPE)
    v = torch.randn(B, H, Sk, D, device=DEV, dtype=DTYPE)

    bool_mask, add_inf, add_finfo = make_masks(fully_masked_row)
    bm = bool_mask[None, None]                 # broadcast to (B,H,Sq,Sk)
    add_inf_b = add_inf[None, None]
    add_finfo_b = add_finfo[None, None]

    results = {}
    # SDPA with a boolean mask (True = keep).
    results["sdpa_bool"] = F.scaled_dot_product_attention(q, k, v, attn_mask=bm)
    # SDPA with an additive -inf mask (how a naive builder writes it).
    results["sdpa_add_-inf"] = F.scaled_dot_product_attention(q, k, v, attn_mask=add_inf_b)
    # SDPA with an additive finfo.min mask (HF eager-style fill).
    results["sdpa_add_finfo"] = F.scaled_dot_product_attention(q, k, v, attn_mask=add_finfo_b)
    # Eager softmax with -inf fill (0/0 on a dead row).
    results["eager_-inf"] = eager_attention(q, k, v, add_inf_b)
    # Eager softmax with finfo.min fill (HF's actual choice).
    results["eager_finfo"] = eager_attention(q, k, v, add_finfo_b)

    print(f"\n=== {label} (fully_masked_row={fully_masked_row}) ===")
    for name, out in results.items():
        has_nan = torch.isnan(out).any().item()
        # report NaN only on the row of interest when applicable
        row_nan = (
            torch.isnan(out[..., fully_masked_row, :]).any().item()
            if fully_masked_row is not None else False
        )
        flag = "NaN" if has_nan else "ok "
        extra = f"  (dead-row NaN={row_nan})" if fully_masked_row is not None else ""
        print(f"  {name:16s}: {flag}{extra}")
    return results


if __name__ == "__main__":
    print(f"device={DEV} dtype={DTYPE} torch={torch.__version__}")
    print(f"cuda_sdp_kernels: flash={torch.backends.cuda.flash_sdp_enabled()} "
          f"mem_eff={torch.backends.cuda.mem_efficient_sdp_enabled()} "
          f"math={torch.backends.cuda.math_sdp_enabled()}")

    # Baseline: normal causal mask, no dead row -> everything should be ok.
    run("baseline causal (no dead row)", None)

    # The bug condition: one query row is fully masked.
    run("fully-masked query row", 1)
