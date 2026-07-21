# Decision test for #2208: does the "fully-masked-row -> softmax(all -inf) = NaN"
# mechanism actually fire on the FAITHFUL stack (NGC nemo-automodel:26.02 =
# torch 2.10a0/nv25.11 + TE + transformers 5.0.0 + compiled kernels)?
#
# Three probes, cheapest -> most faithful:
#   A. synthetic SDPA kernel: one fully-masked query row (bool mask). NaN?
#   B. real google/gemma-4-E2B-it, sdpa, two very-different-length right-padded
#      seqs -> outputs.logits.isnan().any()?
#   C. inspect the mask the real model actually builds: are there any fully
#      -masked query rows (all -inf / all -large-neg) after mask construction?
#
#   modal run modal_decision_test.py
import modal

app = modal.App("gemma4-2208-decision")
image = modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.02", add_python=None)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A100-80GB", timeout=30 * 60,
              secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/root/.cache/huggingface": hf_cache})
def decide(model_id: str = "google/gemma-4-E2B-it"):
    import os, torch, transformers
    tok_env = os.environ.get("HF_TOKEN", "")
    os.environ["HUGGING_FACE_HUB_TOKEN"] = tok_env
    print("STACK torch", torch.__version__, "cuda", torch.version.cuda,
          "transformers", transformers.__version__, flush=True)

    # ---- Probe A: synthetic fully-masked row through raw SDPA ----------------
    print("\n=== PROBE A: synthetic fully-masked row -> raw sdpa ===", flush=True)
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    for dt in (torch.bfloat16, torch.float32):
        q = torch.randn(1, 2, 6, 8, device="cuda", dtype=dt)
        k = torch.randn(1, 2, 10, 8, device="cuda", dtype=dt)
        v = torch.randn(1, 2, 10, 8, device="cuda", dtype=dt)
        mask = torch.ones(1, 1, 6, 10, dtype=torch.bool, device="cuda")
        mask[:, :, -1, :] = False  # last query row sees nothing (a padded token)
        out = sdpa(q, k, v, mask)
        # also test additive -inf mask form (what eager/HF may build)
        amask = torch.zeros(1, 1, 6, 10, device="cuda", dtype=dt)
        amask[:, :, -1, :] = float("-inf")
        out2 = sdpa(q, k, v, attn_mask=amask)
        print(f"  dtype={str(dt):15s} bool-mask NaN={bool(out.isnan().any())}  "
              f"additive(-inf) NaN={bool(out2.isnan().any())}", flush=True)

    # ---- Probe B: real model, sdpa, length-imbalanced right-padded batch ------
    print("\n=== PROBE B: real gemma-4-E2B, sdpa, imbalanced right-padded batch ===", flush=True)
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(model_id, token=tok_env)
        tok.padding_side = "right"
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, token=tok_env,
                attn_implementation="sdpa").cuda().eval()
        except Exception:
            # gemma4 may be a conditional-generation class
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16, token=tok_env,
                attn_implementation="sdpa").cuda().eval()
        # extreme length imbalance -> the short seq gets many right-pads
        texts = ["Explain in detail how attention, queries, keys and values interact. " * 8,
                 "Hi."]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        ids = enc.input_ids.cuda(); am = enc.attention_mask.cuda()
        print(f"  seq_len={ids.shape[1]} pad_counts={(am == 0).sum(1).tolist()}", flush=True)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=am)
        logits = out.logits
        # only look at NON-pad positions for the short seq (pads are legitimately junk)
        nan_all = bool(logits.isnan().any())
        nan_real = bool(logits[am.bool()].isnan().any())
        print(f"  logits NaN (all positions)={nan_all}  NaN (real tokens only)={nan_real}", flush=True)
    except Exception as e:
        import traceback
        print("  PROBE B error:", repr(e))
        traceback.print_exc()

    # ---- Probe C: does the real mask construction leave a fully-masked row? ---
    print("\n=== PROBE C: inspect real mask for fully-masked rows ===", flush=True)
    try:
        from transformers.masking_utils import create_causal_mask
        # build the same kind of 4D float mask the model uses, sdpa impl
        cfg = model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        bsz, qlen = ids.shape
        dummy_embed = torch.zeros(bsz, qlen, 1, device="cuda", dtype=torch.bfloat16)
        cache_pos = torch.arange(qlen, device="cuda")
        m = create_causal_mask(
            config=text_cfg, input_embeds=dummy_embed, attention_mask=am,
            cache_position=cache_pos, past_key_values=None)
        if m is None:
            print("  create_causal_mask returned None (sdpa may use is_causal path)")
        else:
            neg = torch.finfo(m.dtype).min if m.dtype.is_floating_point else 0
            # a fully-masked query row = every key <= very-negative (float) or all False (bool)
            if m.dtype == torch.bool:
                dead = (~m).all(-1)
            else:
                dead = (m <= neg / 2).all(-1)
            print(f"  mask dtype={m.dtype} shape={tuple(m.shape)} "
                  f"fully-masked rows={int(dead.sum())}", flush=True)
    except Exception as e:
        import traceback
        print("  PROBE C error:", repr(e))
        traceback.print_exc()

    print("\n=== VERDICT INPUTS collected above ===", flush=True)
    return "done"


@app.local_entrypoint()
def main(model_id: str = "google/gemma-4-E2B-it"):
    print(decide.remote(model_id=model_id))
