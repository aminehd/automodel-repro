# #2208 Gemma4-SDPA-NaN — Exhaustive backward-instability audit + fix-site ranking

Goal: enumerate **every** code site in the gemma4 forward that can birth a
backward (gradient) NaN/Inf in bf16, rank by likelihood, tag the fix **owner**
(HF-upstream vs Automodel), and mark which are **single-GPU testable** (cheap)
vs **need multi-GPU** (paid). Then Phase A runs the cheap isolated tests; Phase B
runs one instrumented multi-GPU confirmation with grad hooks on the survivors.

Evidence anchors (from #1883 / our probes):
- Failure is **backward-first**: `grad_norm` → NaN *before* loss.
- Appears after **several steps** (~11), not step 0 → accumulation-driven.
- **bf16-specific**; **TP4 worse than FSDP-only** → interacts with a
  tensor-parallel-sharded reduction (attention softmax OR MoE all-to-all/router).
- Dead-row softmax mechanism **already refuted** (SDPA returns finite on every
  torch we can run; HF masks have zero dead rows).
- gemma4 **attention is HF's `Gemma4Attention`** (upstream). Router, MoE dispatch,
  norms placement, softcap, layer_scalar, mask-build, CP path are **Automodel-owned**.
- Experts already clamp SwiGLU in fp32 (`moe/layers.py:114-117`) → expert compute is guarded.
- CP ring-attention path already has explicit dead-row `nan_to_num_`/`masked_fill(0)` guards → CP is guarded.

Fix-owner tags: **[HF]** upstream transformers · **[AM]** Automodel · **[HF→AM]**
lives in HF but Automodel can patch/config/pin around it.

---

## RANKED CANDIDATES

### #1 — Attention softmax in bf16 on the fused SDPA kernel  **[HF→AM]**  ★★★★★
- **Site:** HF `modeling_gemma4.py` attention; eager upcasts softmax to fp32
  (`~:854`), the fused SDPA kernel does **not**. `scaling` applied pre-softmax; no
  `attn_logit_softcapping` in gemma4.
- **Mechanism:** large pre-softmax logits (scaled word-embed ×√H feeds attention;
  scaling≠1/√d) → near-one-hot bf16 softmax → backward `p⊙(g − Σpg)` loses
  precision when p saturates → grad Inf/NaN accumulates over steps. TP4 reshards
  the softmax reduction → worse (matches the clue).
- **Fix shapes:** (a) [HF] make sdpa path upcast q/k/v (or softmax) to fp32 like
  eager; (b) [AM] force `MATH`/fp32 SDPA backend for gemma4 when sdpa selected
  (`resolve_sdpa_method`/`kernel_patches`); (c) [AM] keep `eager` default (already shipped).
- **Measured:** fused-SDPA grad error **333%** > eager **294%** > MATH **270%** vs fp32 truth (scaled repro).
- **Test:** single-GPU **partial** (grad-error vs fp32, already done) — the *NaN* itself needs accumulation + likely TP → **multi-GPU** to confirm.

### #2 — Router top-k weight renormalization division  **[AM]**  ★★★★☆
- **Site:** `model.py:246` `weights = weights / weights.sum(-1,keepdim).clamp(min=1e-20)` (Gemma4Gate).
- **Mechanism:** router math is fp32 (good), but the renorm divides by the sum of
  the **top-k** softmax probs. When the selected experts are all near-uniform-tiny,
  `s` is small; `clamp(min=1e-20)` guards the **forward** divide but **not** the
  backward magnitude — `∂(x/s)/∂s = −x/s²`, so `s≈1e-10` gives a ~1e20 gradient
  spike. Compounds over steps; interacts with EP/TP sharding of the router.
- **Fix shapes:** larger floor (e.g. clamp to a fraction of uniform), or renormalize
  via `softmax` over the top-k logits directly (no explicit divide), or detach the sum.
- **Test:** **single-GPU YES** — feed adversarial hidden states that flatten the
  router, backprop, watch the grad on `proj.weight`/`scale`. Cheap, decisive.

### #3 — MoE expert dispatch / GroupedExperts scatter-back under EP/TP  **[AM]**  ★★★☆☆
- **Site:** `moe/layers.py` GroupedExperts `y[token_ids] += w*expert(x)`; all-to-all under EP.
- **Mechanism:** empty-expert / token-drop / all-to-all reduction can leave rows
  with no contribution or double-counted grads under EP/TP; the "TP4 worse" clue
  points here as much as at attention. Expert *compute* is fp32-clamped (guarded),
  but the **dispatch/combine** reduction is the exposed part.
- **Fix shapes:** guard empty-expert rows; verify grad routing in `_route_kv_grads`-style combine.
- **Test:** mostly **multi-GPU** (EP/all-to-all only meaningful with ≥2 EP ranks); single-GPU can sanity-check the scatter-back only.

### #4 — ScaledWordEmbedding ×√H feeding attention  **[HF]**  ★★☆☆☆
- **Site:** `Gemma4TextScaledWordEmbedding` (embeds ×√hidden ≈ ×45).
- **Mechanism:** inflates activations → larger attention logits → amplifies #1. Indirect (a multiplier on #1, not an independent NaN source).
- **Test:** single-GPU (feeds #1's test).

### #5 — Bool-4D → additive `-inf` mask conversion  **[AM]**  ★★☆☆☆
- **Site:** `model.py:430-435` `_convert_bool_4d_mask_to_additive` uses `finfo.min`; VLM 4D-bool path only.
- **Mechanism:** the #2658 pattern (a fully-`-inf` row → NaN) — **but** we proved
  HF masks don't produce dead rows, and this path is VLM-bool-only. Kept for completeness.
- **Test:** single-GPU YES (inspect converted mask for all-min rows).

### #6 — RMSNorm `rsqrt(var+eps)` (7× per layer)  **[HF]**  ★☆☆☆☆
- **Mechanism:** backward `−½(var+eps)^{-3/2}`; guarded by `eps`, only bites if var explodes (which would be a *symptom* of #1, not a cause). Low.
- **Test:** single-GPU.

### #7 — `final_logit_softcapping` tanh  **[AM]**  ★☆☆☆☆
- **Site:** `model.py:1175-1177 / 1284-1287` `logits/30 → tanh → ×30`.
- **Mechanism:** tanh grad `1−tanh²` bounded → self-limiting. Very low.

### #8 — `layer_scalar` per-layer multiply  **[AM]**  ☆☆☆☆☆
- **Site:** `model.py:425` `x * self.layer_scalar` (buffer=1). Trivial; ruled out.

---

## PLAN

**Phase A — cheap single-GPU isolation (≈free, do first):**
1. #2 router renorm — adversarial flat-router batch → check grad spike; try the
   softmax-over-topk fix → confirm spike flattens. *(best Automodel-PR candidate)*
2. #1 attention — fp32 vs bf16 sdpa grad-error on one A100 (extend earlier numbers on real E2B weights).
3. #5 mask conversion + #6 RMSNorm — quick grad-finiteness sanity (rule in/out).

**Phase B — one instrumented multi-GPU confirmation (paid, only after A):**
- 4–8×A100, current-main gemma4, FSDP2 + TP=4, bf16, sdpa, 100+ steps.
- Register backward hooks emitting per-module grad-norm on: attention out, router
  weights, each expert combine, per-decoder-layer. First module to go NaN = the site.
- Compare sdpa vs eager vs (sdpa+MATH backend) vs (sdpa+fp32 attn) → which flattens it.

Whichever site Phase B fingers, the fix owner is already tagged → PR goes to
Automodel (#2/#3/#5 or backend-selection for #1) or transformers (#1 upcast).

---

## PHASE A RESULTS (local RTX 4060 Ti, torch 2.5.1, bf16) — 2026-07-15

`isolated_backward_tests.py`. Every isolated single-forward numerical event is CLEAN.

| # | Candidate | Result | Verdict |
|---|-----------|--------|---------|
| #2 | Router renorm | `s.min ≥ 0.031` (= topk/E) in ALL regimes; clamp never activates; grad finite & tiny | **RULED OUT** |
| #5 | bool→additive mask | dead-row forward AND backward finite (uses `finfo.min`, row→uniform not 0/0) | **RULED OUT** |
| #6 | RMSNorm rsqrt | finite for near-zero/normal/huge variance (eps guards) | **RULED OUT** |
| #1 | softmax fp32-upcast | upcast vs no-upcast grad relerr 28.26% vs 28.31% — **negligible difference** | upcast irrelevant |
| #1b | REAL fused sdpa kernel | FLASH/MEM_EFF/MATH = 6.96/6.95/6.94%, bf16-eager = 6.94% — **identical, no NaN** | sdpa ≈ eager in isolation |

**Conclusion:** the NaN is NOT a single-forward numerical event. No single-GPU
forward+backward (nor prior single-GPU multi-step, `repro_real_e2b_train.py`)
reproduces it. It is an emergent **distributed + multi-step** phenomenon → Phase B
(multi-GPU TP) is required, now justified by exhaustion rather than assumed.

**NEW LEAD (top Phase B hypothesis): sdpa backend non-determinism under
activation checkpointing.** `resolve_sdpa_method` (model_init.py:1219-1223) warns
cudnn SDPA "may not be selected during recomputation, causing: Recomputed values
have different metadata than during forward pass." If forward and the act-ckpt
recompute pick DIFFERENT backends, attention outputs mismatch → corrupted grads
compound → NaN. Eager has no backend to disagree on → deterministic across
recompute → explains why eager fixes it WITHOUT any isolated precision gap.
This reframes the fix as **[AM] pin the sdpa backend across forward/recompute**
(deterministic single-backend) rather than a precision upcast.

**Phase B instrumentation focus:** (1) log which sdpa backend fires in forward vs
recompute per layer; (2) per-module backward grad-norm hooks; (3) compare
sdpa-default vs sdpa-single-pinned-backend vs eager. What TP4 reshards (MoE
all-to-all #3, TP linear all-reduce) also stays instrumented as the alt hypothesis.
