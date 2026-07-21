# Discover which gemma model(s) transformers 5.12 exposes and their key
# attention-relevant config knobs (softcapping, sliding window, kv-sharing).
# This tells us whether google/gemma-4-E2B-it is gemma3n-native or gemma4.
import transformers, inspect, importlib, json

print("transformers", transformers.__version__)

for name in ["gemma", "gemma2", "gemma3", "gemma3n", "gemma4"]:
    try:
        mod = importlib.import_module(f"transformers.models.{name}")
        cfgmod = importlib.import_module(f"transformers.models.{name}.configuration_{name}")
        classes = [n for n in dir(mod) if n[0].isupper()]
        print(f"\n=== {name} present ===")
        print("  classes:", [c for c in classes if "Config" in c or "ForConditional" in c or "TextModel" in c or "ForCausalLM" in c])
    except Exception as e:
        print(f"\n=== {name}: NOT present ({type(e).__name__}) ===")

# Dump softcap / sliding-window fields on the text configs we care about.
for name, cfgcls in [
    ("gemma2", "Gemma2Config"),
    ("gemma3n", "Gemma3nTextConfig"),
    ("gemma4", "Gemma4TextConfig"),
]:
    try:
        cfgmod = importlib.import_module(f"transformers.models.{name}.configuration_{name}")
        cls = getattr(cfgmod, cfgcls)
        sig = inspect.signature(cls.__init__)
        interesting = {k: (v.default if v.default is not inspect._empty else "REQ")
                       for k, v in sig.parameters.items()
                       if any(t in k for t in ["softcap", "sliding", "kv_shared", "layer_types", "attn_logit", "final_logit", "num_hidden"])}
        print(f"\n--- {cfgcls} interesting defaults ---")
        print(json.dumps(interesting, default=str, indent=2))
    except Exception as e:
        print(f"\n--- {cfgcls}: {type(e).__name__}: {e} ---")
