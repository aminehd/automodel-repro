"""Phase A — most-isolated-possible backward tests for #2208 candidates.

Each test replicates ONLY the suspect operation (verbatim from gemma4_moe source),
feeds adversarial inputs, backprops, and reports NaN/Inf + grad magnitude in bf16
vs fp32. No model, no network, no Modal. Runs on the local 4060 Ti.

We are testing hypotheses to *rule in or out*, not to confirm a story. A test that
shows "no NaN, bounded grad" is a valid, valuable result — it eliminates a suspect.
"""
import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


def _report(name, t):
    fin = torch.isfinite(t).all().item()
    mx = t.abs().max().item() if t.numel() else float("nan")
    print(f"    {name:34s} finite={fin!s:5s}  max|.|={mx:.3e}")
    return fin, mx


# ---------------------------------------------------------------------------
# #2 — Router top-k weight renormalization  (model.py:246, Automodel-owned)
#   weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-20)
# Question: can the backward 1/s^2 term explode? Only if the top-k prob sum s
# gets tiny. But s >= top-1 prob >= 1/num_experts, so is it actually reachable?
# ---------------------------------------------------------------------------
def test_router_renorm():
    print("\n[#2] Router top-k renorm — does 1/s^2 backward explode?")
    E, K = 128, 4  # num_experts, top_k (gemma4-ish)

    def run(logits, dtype, label):
        logits = logits.to(dtype).detach().requires_grad_(True)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(dtype)  # router is fp32 in src
        weights, indices = torch.topk(probs, k=K, dim=-1)
        s = weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        wnorm = weights / s
        # backprop a unit-ish upstream grad
        (wnorm.float().sum()).backward()
        print(f"  {label} ({dtype}):  s.min={s.min().item():.3e}")
        _report("d logits", logits.grad)
        return logits.grad

    N = 2048
    # (a) flat router: near-uniform logits -> each prob ~1/E, s ~ K/E
    for dt in (torch.float32, torch.bfloat16):
        run(torch.randn(N, E) * 1e-3, dt, "flat  ")
    # (b) peaked router: large logits -> top-1 ~1, s ~1
    for dt in (torch.float32, torch.bfloat16):
        run(torch.randn(N, E) * 30.0, dt, "peaked")
    # (c) adversarial: try to force a tiny top-k sum (all experts equally tiny AND
    #     the "winners" barely above the rest) — the worst case for 1/s^2.
    for dt in (torch.float32, torch.bfloat16):
        run(torch.full((N, E), 0.0).normal_(0, 1e-6), dt, "advers")


# ---------------------------------------------------------------------------
# #1 — Attention softmax in bf16 vs fp32  (HF Gemma4Attention, upstream)
# Isolated: logits = scale * q@k^T ; softmax ; @v ; backward. Stress with large
# logits (saturated softmax) which is where bf16 backward loses precision.
# eager upcasts softmax to fp32; the fused sdpa path does not.
# ---------------------------------------------------------------------------
def test_attention_softmax():
    print("\n[#1] Attention softmax bf16 (no upcast) vs fp32 upcast — grad error/NaN")
    B, H, Sq, Sk, D = 2, 8, 128, 128, 256  # gemma4 head_dim=256
    scale = D ** -0.5

    def make(dtype):
        torch.manual_seed(1)
        q = torch.randn(B, H, Sq, D, device=DEV, dtype=dtype)
        k = torch.randn(B, H, Sk, D, device=DEV, dtype=dtype)
        v = torch.randn(B, H, Sk, D, device=DEV, dtype=dtype)
        return q, k, v

    def attn(q, k, v, upcast, logit_gain):
        q = q.detach().requires_grad_(True); k = k.detach().requires_grad_(True); v = v.detach().requires_grad_(True)
        logits = (q @ k.transpose(-1, -2)) * scale * logit_gain
        if upcast:
            p = F.softmax(logits.float(), dim=-1).to(q.dtype)   # eager-style fp32 softmax
        else:
            p = F.softmax(logits, dim=-1)                        # fused-sdpa-style in-dtype softmax
        out = p @ v
        out.float().pow(2).mean().backward()
        return q.grad, k.grad, v.grad

    # fp32 reference (truth)
    for gain in (1.0, 10.0, 50.0):   # logit_gain stresses saturation
        print(f"  --- logit_gain={gain} ---")
        qf, kf, vf = make(torch.float32)
        gq_ref, gk_ref, gv_ref = attn(qf, kf, vf, upcast=True, logit_gain=gain)
        qb, kb, vb = make(torch.bfloat16)
        gq_up, _, _ = attn(qb, kb, vb, upcast=True, logit_gain=gain)
        qb, kb, vb = make(torch.bfloat16)
        gq_no, _, _ = attn(qb, kb, vb, upcast=False, logit_gain=gain)
        def relerr(g, ref):
            return (g.float() - ref).norm().item() / (ref.norm().item() + 1e-20)
        _report("bf16 upcast  d q finite", gq_up)
        _report("bf16 NO-upcast d q finite", gq_no)
        print(f"    grad relerr vs fp32:  upcast={relerr(gq_up, gq_ref):.2%}   NO-upcast={relerr(gq_no, gq_ref):.2%}")


# ---------------------------------------------------------------------------
# #5 — bool-4D -> additive -inf mask  (model.py:430-435, Automodel-owned)
#   additive.masked_fill(~mask, finfo.min); then softmax over a row. Does a
#   fully-masked row produce NaN in the *forward*, and NaN grad in backward?
# ---------------------------------------------------------------------------
def test_mask_conversion():
    print("\n[#5] bool->additive -inf mask: dead-row softmax forward+backward")
    dtype = torch.bfloat16
    S = 64
    for dead in (False, True):
        mask = torch.ones(1, 1, S, S, dtype=torch.bool, device=DEV).tril()
        if dead:
            mask[:, :, 5, :] = False    # query row 5 sees nothing (fully masked)
        additive = torch.zeros(1, 1, S, S, dtype=dtype, device=DEV)
        additive = additive.masked_fill(~mask, torch.finfo(dtype).min)
        logits = torch.randn(1, 1, S, S, device=DEV, dtype=dtype, requires_grad=True)
        p = F.softmax(logits + additive, dim=-1)
        v = torch.randn(1, 1, S, 16, device=DEV, dtype=dtype)
        out = p @ v
        out.float().sum().backward()
        tag = "dead-row" if dead else "no-dead-row"
        f1, _ = _report(f"{tag}: forward out", out)
        _report(f"{tag}: d logits", logits.grad)


# ---------------------------------------------------------------------------
# #6 — RMSNorm rsqrt(var+eps)  (HF Gemma4RMSNorm). Backward finiteness with
#   tiny variance (near-zero input) and huge variance.
# ---------------------------------------------------------------------------
def test_rmsnorm():
    print("\n[#6] RMSNorm rsqrt backward — tiny/huge variance in bf16")
    eps = 1e-6
    def rms(x):
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + eps)).to(x.dtype)
    for scale, label in [(1e-4, "near-zero"), (1.0, "normal"), (1e4, "huge")]:
        x = (torch.randn(512, 2048, device=DEV, dtype=torch.bfloat16) * scale).detach().requires_grad_(True)
        y = rms(x)
        y.float().pow(2).sum().backward()
        _report(f"{label:10s} d x", x.grad)


if __name__ == "__main__":
    print(f"device={DEV}  torch={torch.__version__}")
    test_router_renorm()
    test_attention_softmax()
    test_mask_conversion()
    test_rmsnorm()
    print("\nDONE.")


# ---------------------------------------------------------------------------
# #1b — the ACTUAL sdpa fused kernel vs eager (the real #2208 difference).
# eager = manual q@k^T -> mask -> fp32 softmax -> @v.  sdpa = F.sdpa fused kernel
# under each backend. bf16, causal mask, backward. Which NaNs / diverges?
# ---------------------------------------------------------------------------
def test_real_sdpa_kernel():
    from torch.nn.attention import sdpa_kernel, SDPBackend
    print("\n[#1b] REAL F.sdpa fused kernel vs eager — bf16 backward, causal")
    B, H, S, D = 2, 8, 512, 256
    scale = D ** -0.5

    def inputs(dtype, gain):
        torch.manual_seed(3)
        q = (torch.randn(B, H, S, D, device=DEV) * gain).to(dtype).detach().requires_grad_(True)
        k = (torch.randn(B, H, S, D, device=DEV) * gain).to(dtype).detach().requires_grad_(True)
        v = torch.randn(B, H, S, D, device=DEV).to(dtype).detach().requires_grad_(True)
        return q, k, v

    def eager(q, k, v):
        cm = torch.triu(torch.full((S, S), float("-inf"), device=DEV), 1)
        logits = (q.float() @ k.float().transpose(-1, -2)) * scale + cm
        p = F.softmax(logits, dim=-1)
        out = (p @ v.float()).to(q.dtype)
        out.float().pow(2).mean().backward()
        return q.grad.float().clone()

    def run_sdpa(q, k, v, backend):
        with sdpa_kernel([backend]):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        out.float().pow(2).mean().backward()
        return q.grad.float().clone()

    for gain in (1.0, 5.0):
        print(f"  --- input_gain={gain} (larger -> bigger logits) ---")
        qf, kf, vf = inputs(torch.float32, gain)
        ref = eager(qf, kf, vf)
        for name, backend in [("FLASH", SDPBackend.FLASH_ATTENTION),
                              ("MEM_EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
                              ("MATH", SDPBackend.MATH)]:
            try:
                qb, kb, vb = inputs(torch.bfloat16, gain)
                g = run_sdpa(qb, kb, vb, backend)
                rel = (g - ref).norm().item() / (ref.norm().item() + 1e-20)
                print(f"    sdpa[{name:13s}] finite={torch.isfinite(g).all().item()!s:5s} "
                      f"grad relerr vs fp32-eager={rel:.2%}")
            except Exception as e:
                print(f"    sdpa[{name:13s}] backend unavailable: {type(e).__name__}")
        # bf16 eager for comparison
        qb, kb, vb = inputs(torch.bfloat16, gain)
        ge = eager(qb, kb, vb)
        rele = (ge - ref).norm().item() / (ref.norm().item() + 1e-20)
        print(f"    eager[bf16 fp32-softmax] finite={torch.isfinite(ge).all().item()!s:5s} grad relerr vs fp32-eager={rele:.2%}")


# ---------------------------------------------------------------------------
# #1c — gemma4-SPECIFIC: head_dim=512 (global-attn layers) vs 256 (sliding).
# FLASH supports head_dim<=256, so the global layers (D=512) can't use FLASH and
# fall back. Probe backend availability + whether sdpa grads match eager per D.
# ---------------------------------------------------------------------------
def test_head_dim_512():
    from torch.nn.attention import sdpa_kernel, SDPBackend
    print("\n[#1c] head_dim 256 (sliding) vs 512 (global) — backend availability + grad match")
    B, H, S = 2, 4, 256
    for D in (256, 512):
        scale = D ** -0.5
        print(f"  === head_dim={D} ===")
        def inp(dtype):
            torch.manual_seed(7)
            q = torch.randn(B, H, S, D, device=DEV).to(dtype).detach().requires_grad_(True)
            k = torch.randn(B, H, S, D, device=DEV).to(dtype).detach().requires_grad_(True)
            v = torch.randn(B, H, S, D, device=DEV).to(dtype).detach().requires_grad_(True)
            return q, k, v
        # fp32 eager truth
        qf, kf, vf = inp(torch.float32)
        cm = torch.triu(torch.full((S, S), float("-inf"), device=DEV), 1)
        p = F.softmax((qf.float() @ kf.float().transpose(-1, -2)) * scale + cm, dim=-1)
        ((p @ vf.float()).pow(2).mean()).backward()
        ref = qf.grad.float().clone()
        for name, be in [("FLASH", SDPBackend.FLASH_ATTENTION),
                         ("MEM_EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
                         ("MATH", SDPBackend.MATH)]:
            qb, kb, vb = inp(torch.bfloat16)
            try:
                with sdpa_kernel([be]):
                    out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=True, scale=scale)
                out.float().pow(2).mean().backward()
                rel = (qb.grad.float() - ref).norm().item() / (ref.norm().item() + 1e-20)
                print(f"    [{name:13s}] AVAILABLE  finite={torch.isfinite(qb.grad).all().item()!s:5s} relerr={rel:.2%}")
            except Exception as e:
                print(f"    [{name:13s}] UNAVAILABLE -> {type(e).__name__}: {str(e)[:70]}")
        # default (let kernel choose, all backends enabled) — what the model actually gets
        qb, kb, vb = inp(torch.bfloat16)
        out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=True, scale=scale)
        out.float().pow(2).mean().backward()
        rel = (qb.grad.float() - ref).norm().item() / (ref.norm().item() + 1e-20)
        print(f"    [DEFAULT auto ] finite={torch.isfinite(qb.grad).all().item()!s:5s} relerr={rel:.2%}")
