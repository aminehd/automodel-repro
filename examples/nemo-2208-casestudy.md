# Case study: NVIDIA-NeMo/Automodel #2208 — "Gemma4 NaN with SDPA"

The bug that this tool was built to chase. It's a good example of the honest
outcome config-driven repro is *for*: a rigorous negative that redirects the
search, instead of a confident guess.

## The claim

> Some gemma4 models with `local_batch_size >= 2` and `attn_impl: sdpa` throw a
> NaN loss after a few steps. Workaround: `eager` attention (PR #2199).

The tempting story (from sibling issues) is a **dead-row softmax**: padding makes
a whole attention window fall on masked tokens → `softmax(all -inf) = 0/0 = NaN`,
which the fused SDPA kernel doesn't guard and `eager` dodges by upcasting to fp32.

## What the bench ran

`configs/gemma4_sdpa_nan.toml` — flip only `attn` (eager→sdpa) and `lbs` (→2) from
the shipped config, across a matrix:

| case | where | result |
|---|---|---|
| `gemma4_2b_sdpa_1gpu` | 1×A100 | ✓ clean |
| `gemma4_2b_sdpa_dp2` | 2×A100 (FSDP2 dp=2) | ✓ clean |
| `gemma4_2b_sdpa_dp4` | 4×A100 (FSDP2 dp=4) | ✓ clean |
| `gemma4_2b_sdpa_dp2_ac` | 2×A100 + activation checkpointing | ✓ clean |
| `gemma4_2b_eager_dp2` | 2×A100, `parity` vs sdpa | ✓ matches sdpa |

All on `transformers 5.12.1 / torch 2.10` (current pinned stack). Seven runs, zero
NaNs, sdpa and eager converging identically.

## Ruling out the popular mechanism

Isolated bf16 backward probes (single GPU, ~free) on the *actual* stack:

- A **fully-masked softmax row** returns finite on torch 2.5.1, 2.10 and the
  faithful Hopper build — no `0/0`. Modern PyTorch (pytorch#131060) makes a dead
  row return 0. The HF gemma4 mask has **zero** dead rows anyway (it clamps).
- The fp32-softmax upcast eager does and sdpa doesn't makes a **negligible**
  gradient-error difference (28.26% vs 28.31% at saturated logits).
- The real fused SDPA kernels (flash / mem-efficient / math) give **identical**
  bf16 gradients to eager (~6.9% each) — no NaN, no divergence.
- gemma4's global-attention layers have `head_dim=512`, past FLASH's 256 limit, so
  those layers silently fall back to mem-efficient/math — a real structural quirk,
  but still finite on every backend and both GPU generations.

**Conclusion:** the dead-row story is false on every version that can be run
today. The NaN is not a single-forward numerical event.

## A separate, reproducible bug found along the way

Forcing `tp>1` on the 2b VLM path (`configs/gemma4_tp_crash.toml`) crashes at
startup in HF `modeling_gemma4.py` — `torch.where` mixing a `DTensor` with a plain
tensor in the multimodal-embedding merge. Distinct from the NaN, but concrete and
`expect = "crash"` pins it.

## Takeaways

- The bug is version- and/or environment-specific: it does not reproduce on the
  current pinned stack across single- and multi-GPU, all backends, with/without
  activation checkpointing. #1883 was filed on transformers `5.5.0.dev0` (older).
- Config-driven repro made "prove a negative" cheap and legible: the matrix, the
  hardware, and the expectation all live in one auditable file, and a run that
  *disagreed* with `expect` would have been the headline.
