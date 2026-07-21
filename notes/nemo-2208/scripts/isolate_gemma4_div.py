# Isolate the sdpa-vs-eager divergence in gemma4: is it padding-triggered
# (lbs>=2) or fundamental (present even at lbs=1, no padding)?
import torch
from repro_gemma4_model import make_config, build

DEV = "cuda"


def compare(tag, ids, attn):
    outs = {}
    for impl in ("eager", "sdpa"):
        m = build(impl, cfg).eval()
        with torch.no_grad():
            outs[impl] = m(input_ids=ids, attention_mask=attn).last_hidden_state.float()
    d = (outs["sdpa"] - outs["eager"]).abs()
    real = attn.unsqueeze(-1).bool().expand_as(d)
    print(f"{tag:32s} max|sdpa-eager| REAL={d[real].max().item():.3e} "
          f"mean_REAL={d[real].mean().item():.3e}")


if __name__ == "__main__":
    cfg = make_config()
    g = torch.Generator().manual_seed(1)

    # Case A: lbs=1, NO padding (single full sequence).
    ids1 = torch.randint(1, cfg.vocab_size, (1, 40), generator=g).to(DEV)
    attn1 = torch.ones(1, 40, dtype=torch.long, device=DEV)
    compare("A: lbs=1 no-pad", ids1, attn1)

    # Case B: lbs=2, NO padding (both full).
    ids2 = torch.randint(1, cfg.vocab_size, (2, 40), generator=g).to(DEV)
    attn2 = torch.ones(2, 40, dtype=torch.long, device=DEV)
    compare("B: lbs=2 no-pad", ids2, attn2)

    # Case C: lbs=2 WITH right padding on sample 1.
    ids3 = ids2.clone()
    attn3 = attn2.clone()
    attn3[1, 30:] = 0
    ids3[1, 30:] = 0
    compare("C: lbs=2 right-pad", ids3, attn3)

    # Report divergence on the UNPADDED sample (row 0) of case C separately.
    outs = {}
    for impl in ("eager", "sdpa"):
        m = build(impl, cfg).eval()
        with torch.no_grad():
            outs[impl] = m(input_ids=ids3, attention_mask=attn3).last_hidden_state.float()
    d = (outs["sdpa"] - outs["eager"]).abs()
    print(f"{'C row0 (fully real)':32s} max={d[0].max().item():.3e}")
    print(f"{'C row1 real part [:30]':32s} max={d[1, :30].max().item():.3e}")
