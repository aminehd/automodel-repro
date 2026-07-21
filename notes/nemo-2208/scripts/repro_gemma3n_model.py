# Decisive repro for issue #2208: run a TINY native-HF gemma3n text model on a
# right-padded lbs=2 batch under sdpa vs eager (identical weights), forward +
# backward, and report where NaN/divergence appears. gemma-4-E2B/E4B are
# gemma3n arch (kv-sharing, sliding window 512, final_logit_softcapping, NO
# attn softcap). No gated weights needed -- we test the mask/attention wiring.
import torch
from transformers import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import Gemma3nTextModel

DEV = "cuda"
DT = torch.bfloat16


def make_config():
    # Small but structurally faithful: sliding+full layer mix, kv sharing.
    return Gemma3nTextConfig(
        vocab_size=1024,
        vocab_size_per_layer_input=1024,
        hidden_size=256,
        hidden_size_per_layer_input=64,
        intermediate_size=512,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=8,
        num_kv_shared_layers=2,
        max_position_embeddings=128,
        rope_theta=10000.0,
        torch_dtype="bfloat16",
    )


def build(attn_impl, cfg):
    torch.manual_seed(0)  # identical init across attn impls
    model = Gemma3nTextModel(cfg)
    model = model.to(DEV, DT).eval()
    model.config._attn_implementation = attn_impl
    return model


def make_batch(cfg):
    # Two sequences of DIFFERENT real lengths -> right padding (lbs=2).
    L = 20
    torch.manual_seed(1)
    input_ids = torch.randint(1, cfg.vocab_size, (2, L), device=DEV)
    attn = torch.ones(2, L, dtype=torch.long, device=DEV)
    # sequence 1 is 6 tokens shorter -> 6 right-pad positions
    attn[1, L - 6:] = 0
    input_ids[1, L - 6:] = 0  # pad id
    return input_ids, attn


def run(attn_impl, cfg, input_ids, attn):
    model = build(attn_impl, cfg)
    for p in model.parameters():
        p.requires_grad_(True)
    out = model(input_ids=input_ids, attention_mask=attn)
    h = out.last_hidden_state
    fwd_nan = torch.isnan(h).any().item()
    fwd_inf = torch.isinf(h).any().item()
    # Loss only over REAL (unpadded) positions, mimicking label=-100 on pads.
    keep = attn.unsqueeze(-1).to(h.dtype)
    loss = (h * keep).float().pow(2).mean()
    loss.backward()
    gnan = any(
        (p.grad is not None and torch.isnan(p.grad).any().item())
        for p in model.parameters()
    )
    return {
        "attn": attn_impl,
        "fwd_nan": fwd_nan,
        "fwd_inf": fwd_inf,
        "loss": float(loss.detach().float()),
        "grad_nan": gnan,
        "h": h.detach().float(),
    }


if __name__ == "__main__":
    print(f"torch={torch.__version__}")
    cfg = make_config()
    print(f"layer_types={getattr(cfg, 'layer_types', None)} "
          f"num_kv_shared={cfg.num_kv_shared_layers} sliding={cfg.sliding_window}")
    input_ids, attn = make_batch(cfg)

    r_sdpa = run("sdpa", cfg, input_ids, attn)
    r_eager = run("eager", cfg, input_ids, attn)

    for r in (r_eager, r_sdpa):
        print(f"  {r['attn']:6s}: fwd_nan={r['fwd_nan']} fwd_inf={r['fwd_inf']} "
              f"grad_nan={r['grad_nan']} loss={r['loss']:.6g}")

    # Divergence between the two paths on REAL positions.
    diff = (r_sdpa["h"] - r_eager["h"]).abs()
    real = attn.unsqueeze(-1).bool()
    print(f"  max|sdpa-eager| over REAL positions: {diff[real].max().item():.4e}")
    print(f"  max|sdpa-eager| over PAD  positions: {diff[~real].max().item():.4e}")
