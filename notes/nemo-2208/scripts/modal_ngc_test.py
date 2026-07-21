# Validate the NVIDIA NGC nemo-automodel DLC (26.02 = issue #1883's stack) pulls
# on Modal and has the faithful stack (torch 2.11 + TE + Automodel + compiled
# extensions) that my pip env lacked.
#   modal run modal_ngc_test.py
import modal

app = modal.App("ngc-automodel-check")

# NGC images are pullable with an anonymous/`$oauthtoken` login. Try without a
# secret first; if Modal reports auth error we'll add an NGC key secret.
image = modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.02", add_python=None)


@app.function(image=image, gpu="A10G", timeout=600)
def check():
    import subprocess
    print(subprocess.run(
        ["python", "-c",
         "import torch,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda);"
         "print('transformers',transformers.__version__);"
         "import nemo_automodel;print('automodel',getattr(nemo_automodel,'__version__','?'),nemo_automodel.__file__);"
         "try:\n import transformer_engine as te;print('TE',te.__version__)\nexcept Exception as e:print('TE MISSING',e)"],
        capture_output=True, text=True).stdout)
    # confirm the gemma4 example configs + recipe are present in the image
    print(subprocess.run(["bash", "-lc",
        "ls /opt/Automodel/examples/vlm_finetune/gemma4/ 2>/dev/null | head; "
        "echo '---'; find / -name finetune.py -path '*vlm*' 2>/dev/null | head -2"],
        capture_output=True, text=True).stdout)


@app.local_entrypoint()
def main():
    check.remote()
