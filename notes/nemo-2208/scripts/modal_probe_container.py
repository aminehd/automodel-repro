# What does the NGC container's /opt/Automodel actually contain? Find the gemma4
# configs + recipe + whether the custom gemma4 model is registered.
import modal

app = modal.App("ngc-probe")
image = modal.Image.from_registry("nvcr.io/nvidia/nemo-automodel:26.02", add_python=None)


@app.function(image=image, timeout=600)
def probe():
    import subprocess
    print(subprocess.run(["bash", "-lc", r"""
      cd /opt/Automodel 2>/dev/null && echo "PWD=$(pwd)" || echo "no /opt/Automodel"
      echo '--- git describe ---'; git -C /opt/Automodel describe --tags --always 2>/dev/null; git -C /opt/Automodel log --oneline -1 2>/dev/null
      echo '--- examples tree (vlm) ---'; find /opt/Automodel/examples -iname '*gemma4*' 2>/dev/null | head -20
      echo '--- any gemma4 yaml anywhere ---'; find /opt/Automodel -iname '*gemma4*.yaml' 2>/dev/null | head -20
      echo '--- vlm example configs ---'; ls -R /opt/Automodel/examples/vlm_finetune 2>/dev/null | head -40
      echo '--- custom gemma4 model present? ---'; ls /opt/Automodel/nemo_automodel/components/models/ 2>/dev/null | grep -i gemma
      echo '--- registry has gemma4? ---'; grep -i 'gemma4\|gemma_4\|Gemma4' /opt/Automodel/nemo_automodel/_transformers/registry.py 2>/dev/null | head
      echo '--- installed automodel version ---'; python -c "import nemo_automodel,os;print('ver',getattr(nemo_automodel,'__version__','?'));print('file',nemo_automodel.__file__)"
    """], capture_output=True, text=True).stdout)


@app.local_entrypoint()
def main():
    probe.remote()
