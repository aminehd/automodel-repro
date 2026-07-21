# Follow-up repro for issue #2208: the FORWARD of SDPA is fine for a
# fully-masked row on torch 2.5.1 (returns 0). Test whether the BACKWARD
# produces NaN gradients for a dead row -- that would explain "NaN loss after
# a few steps" (bad grads corrupt the weights over iterations) and the
# eager-vs-sdpa asymmetry if the two paths differ in the backward.
import torch
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
B, H, Sq, Sk, D = 1, 2, 4, 4, 8


def eager_attention(q, k, v, additive_mask):
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = (q @ k.transpose(-1, -2)) * scale + additive_mask
    return torch.softmax(scores, dim=-1) @ v


def masks(dead_row):
    allowed = torch.tril(torch.ones(Sq, Sk, dtype=torch.bool, device=DEV))
    if dead_row is not None:
        allowed[dead_row, :] = False
    add_inf = torch.zeros(Sq, Sk, device=DEV, dtype=DTYPE).masked_fill(~allowed, float("-inf"))
    add_finfo = torch.zeros(Sq, Sk, device=DEV, dtype=DTYPE).masked_fill(~allowed, torch.finfo(DTYPE).min)
    return allowed[None, None], add_inf[None, None], add_finfo[None, None]


def grad_check(label, fn, dead_row):
    q = torch.randn(B, H, Sq, D, device=DEV, dtype=DTYPE, requires_grad=True)
    k = torch.randn(B, H, Sk, D, device=DEV, dtype=DTYPE, requires_grad=True)
    v = torch.randn(B, H, Sk, D, device=DEV, dtype=DTYPE, requires_grad=True)
    out = fn(q, k, v)
    # Simulate a loss that ignores the dead row (label=-100 there): only the
    # LIVE rows contribute. This mirrors MaskedCrossEntropy dropping padded
    # positions. If grads are still NaN, the dead row poisons q/k/v grads.
    if dead_row is not None:
        keep = torch.ones(Sq, device=DEV, dtype=DTYPE)
        keep[dead_row] = 0.0
        loss = (out * keep[None, None, :, None]).sum()
    else:
        loss = out.sum()
    loss.backward()
    gnan = {
        "grad_q": torch.isnan(q.grad).any().item(),
        "grad_k": torch.isnan(k.grad).any().item(),
        "grad_v": torch.isnan(v.grad).any().item(),
    }
    any_nan = any(gnan.values())
    flag = "NaN" if any_nan else "ok "
    detail = " ".join(f"{k2}={'N' if v2 else '.'}" for k2, v2 in gnan.items())
    print(f"  {label:24s}: fwd_nan={torch.isnan(out).any().item()!s:5s} bwd={flag} [{detail}]")


def run(dead_row):
    bm, add_inf, add_finfo = masks(dead_row)
    print(f"\n=== dead_row={dead_row} (loss ignores the dead row) ===")
    grad_check("sdpa_bool",        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=bm), dead_row)
    grad_check("sdpa_add_-inf",    lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=add_inf), dead_row)
    grad_check("sdpa_add_finfo",   lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=add_finfo), dead_row)
    grad_check("eager_add_-inf",   lambda q, k, v: eager_attention(q, k, v, add_inf), dead_row)
    grad_check("eager_add_finfo",  lambda q, k, v: eager_attention(q, k, v, add_finfo), dead_row)


if __name__ == "__main__":
    print(f"device={DEV} dtype={DTYPE} torch={torch.__version__}")
    run(None)   # baseline
    run(1)      # one fully-masked query row
