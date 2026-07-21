import modal
app = modal.App("tokcheck")
image = modal.Image.debian_slim().pip_install("huggingface_hub")
@app.function(image=image, secrets=[modal.Secret.from_name("huggingface")])
def check():
    import os
    from huggingface_hub import whoami, HfApi
    keys = [k for k in os.environ if "HF" in k or "HUGG" in k or "TOKEN" in k]
    print("env keys:", keys)
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print("token len:", len(tok) if tok else None)
    try:
        print("WHOAMI:", whoami(token=tok).get("name"))
    except Exception as e:
        print("WHOAMI FAIL:", repr(e)[:150])
    try:
        info = HfApi().model_info("google/gemma-4-E2B-it", token=tok)
        print("gemma-4-E2B access: OK", info.gated)
    except Exception as e:
        print("gemma-4-E2B access FAIL:", repr(e)[:150])
@app.local_entrypoint()
def main(): check.remote()
