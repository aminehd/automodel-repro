# Issue #2208 (Gemma4 NaN with SDPA) — investigation findings

**Machine:** 1× RTX 4060 Ti (16GB), driver CUDA 12.8.
**Repro env:** `.venv` = torch 2.10.0+cu128, transformers 5.13.1 (repo pins
torch 2.10+cu130, unusable here — cu130 needs driver ≥580).

## Architecture (corrected)
`gemma4_2b`/`4b` load `google/gemma-4-E2B-it`/`-E4B-it`. **These are `model_type:
gemma4`** (arch `Gemma4ForConditionalGeneration`) — NOT gemma3n (an earlier wrong
turn). The **config.json is ungated** (`hf_hub_download` needs no token; only the
weights are gated). Real E2B text config:
`head_dim=256, num_attention_heads=8, num_key_value_heads=1 (MQA),
num_kv_shared_layers=20/35, sliding_window=512, use_bidirectional_attention=None,
final_logit_softcapping=30, NO attn_logit_softcapping, dense`.
In Automodel, `Gemma4ForConditionalGeneration` → the **custom** model
`components/models/gemma4_moe/model.py`, which for the non-packed lbs≥2 path
delegates masks to HF `create_causal_mask` / `create_sliding_window_causal_mask`.

## Hypotheses RULED OUT (with evidence)
1. **"Fully-masked SDPA softmax row → NaN" (brief #1): disproven** on torch 2.5.1
   AND 2.10, fwd+bwd. Modern SDPA returns 0 for a dead row (no NaN); it's *eager
   with additive `-inf`* that NaNs, and `finfo.min` fixes it. Reverse of the issue.
2. **Attn-logit soft-capping (#2): N/A.** gemma4 (and gemma3n) have no
   `attn_logit_softcapping`; gemma4 text attention is called with `softcap=None`.
3. **Bidirectional image mask: N/A for 2b/4b.** `use_bidirectional_attention=None`
   for E2B — that path (vision groups) only applies to 26B-A4B / 31B.
4. **bf16 overflow from large activations: ruled out.** `q_norm`/`k_norm` (RMSNorm)
   bound the attention logits; amplifying the residual stream 512× still no NaN.

## KEY FINDING — gemma4 attention is ill-conditioned in bf16
Faithful scaled-down gemma4 built from the real E2B config (`repro_gemma4_model.py`,
`isolate_gemma4_div.py`): `scaling=1.0` (not `1/√head_dim`) + a saturating,
near-one-hot softmax makes attention **precision-sensitive**.

| measurement (bf16) | eager | sdpa |
|---|---|---|
| forward divergence sdpa-vs-eager | **21% relative** (→ 2e-6 in fp32) | |
| forward error vs fp32 truth | 27.7% | 28.5% |
| backward (grad) error vs fp32 truth | 294% | **333%** |

- The divergence is **pure bf16 precision** (vanishes in fp32).
- **sdpa is consistently worse than eager**, forward and backward. eager's explicit
  **fp32-softmax upcast** (`modeling_gemma4.py:854`) is the extra stabilizer.
- gemma3n in the same harness diverges only ~1e-3 → this is gemma4-specific.
- This is consistent with "eager converges, sdpa NaNs after a few steps," but it is
  NOT a clean "sdpa is buggy": both bf16 paths are imprecise; sdpa is marginally worse.
- **Isolation:** the divergence is present even at lbs=1, no padding — it is
  *fundamental to gemma4 bf16 attention*, not created by padding. lbs≥2 + real
  weights + training dynamics is what likely tips it from "imprecise" to "NaN."

## Real-weights results (gated E2B loaded, 10.25GB, torch 2.10)
`repro_real_e2b.py` / `repro_real_e2b_train.py`. With the ACTUAL trained weights the
sdpa-vs-eager gap is much smaller than random init and **no NaN reproduced** under
anything that fits 1×16GB:
- single fwd+bwd, lbs=2 padded: fwd REL **3.2%**, grad REL **0.8%**, no NaN/inf.
- long seq (700 tok, sliding-window 512 ENGAGED), extreme padding (real_lens [700,3]):
  fwd REL **2.4%**, no NaN.
- 120-step frugal training (last-4-layers, AdamW, lbs=2): no NaN, eager==sdpa.
Trained weights are far better-conditioned than random, so the standing bf16
discrepancy stays ~2-3% and does not blow up in the configs that fit on one GPU.

## Not yet reproduced
No actual NaN reproduced on 1×16GB — with random OR real weights, short/long seq,
extreme padding, single/multi-step, ±AC. The real NaN evidently needs the FULL
training setup that doesn't fit one GPU:
- The actual multi-GPU fine-tune (configs run `torchrun --nproc-per-node=2`, FSDP
  dp=2) with whole-language-model AdamW updates, or
- The real image-heavy VLM data (MedPix; 256+ image tokens/sample) driving
  whole-model training over many steps, or
- The 31B TP4/TP4+PP2 path (impossible on 1 GPU).

Two concrete ways forward:
1. **Run Automodel's real `gemma4_2b_peft.yaml` recipe at lbs=2 with `attn_impl:
   sdpa`** — LoRA keeps memory down, uses the ACTUAL custom model + collate + mask
   + dataset. Most faithful local repro; needs vlm extras + MedPix dataset.
2. **Ask maintainer athitten on the issue** for the NaN traceback / first tensor to
   go NaN / torch+transformers versions (promised but never posted) — decisive and
   cheap. External action → needs Amineh's approval before posting.

## Cross-references (from reading related issues/PRs)
- **Issue #1883** (closed) — the SAME bug on 4b, closed as "can't repro on tf 5.5",
  recurs as #2208. Gives the symptom: **`grad_norm` NaN at step 11, THEN loss NaN at
  step 12** → the NaN is born in the **backward**, not the forward. (8×H100, tf
  5.5.0.dev0, torch 2.11/CUDA13.1, FSDP2 bf16.) Links transformers#45201.
- **transformers#45201** — gemma4 hybrid head_dim: sliding layers **256**, GLOBAL
  (full-attention) layers **512** (E2B globals at [4,9,14,19,24,29,34]). Bigger
  logits under `scaling=1.0` on those layers.
- **PR #2658** (merged) — sibling fix (deepseek-v4): additive mask built by SUMMING
  two `finfo.min` planes → bf16 `-inf` → "NaN grad_norm at step 0". Fix: `torch.where`
  (single `finfo.min`). Same single-GPU-can't-repro caveat as here.

## -inf overflow (#2658 pattern) RULED OUT for gemma4
`isolate_gemma4_mask.py` / `isolate_gemma4_additive_sum.py`: HF `create_causal_mask` /
`create_sliding_window_causal_mask` for the E2B config on a padded bf16 batch produce
**0 `-inf` cells** (min = `finfo.min`), even when fed a pre-built 4D additive
`finfo.min` mask — HF clamps rather than sums. gemma4's own packed builder uses
`torch.where`. So gemma4 masks are clean; the #2658 mechanism does not apply.

## Root cause (best supported, still needs multi-GPU confirmation)
**gemma4 SDPA attention is gradient-unstable in bf16; eager is not.** eager upcasts
its softmax to fp32 (`modeling_gemma4.py:854`); SDPA's kernel does not. Measured: sdpa
gradients 333% vs eager 294% off fp32 truth; #1883 shows `grad_norm` NaN precedes loss
NaN. The instability is concentrated on the global-attention layers (`head_dim=512`,
`scaling=1.0`). Single-GPU can't push it to NaN (eager attention-sink + better-
conditioned trained weights keep it finite), matching #2658's caveat.

## Fix lever (tested; ordering is the signal — needs multi-GPU NaN to fully confirm)
`gradvec` test on the faithful gemma4 model, gradient error vs fp32 truth:
- eager bf16: **294%**
- sdpa bf16 default (fused flash/mem-eff): **333%**  ← worst, and the path that NaNs
- sdpa bf16 **MATH backend (non-fused)**: **270%**  ← best, beats eager

→ The **fused SDPA kernel** is the extra-instability source; the non-fused MATH
backend is more stable than eager. So the fix direction is **stabilize gemma4's
sdpa attention** (force a higher-precision / non-fused path, at least on the
`head_dim=512` global layers) rather than only falling back to eager (the current
WAR). Confirm against the real multi-GPU NaN before landing.

## Repro scripts (in this dir)
- `repro_masked_softmax_nan.py`, `repro_backward_nan.py` — dead-row SDPA (ruled out #1)
- `inspect_gemma.py` — gemma model/config knobs
- `repro_gemma3n_*.py` — earlier (wrong-arch) text repros; kept for the record
- `repro_gemma4_model.py`, `isolate_gemma4_div.py` — the faithful gemma4 repros
