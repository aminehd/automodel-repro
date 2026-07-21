# Multi-step training repro for #2208: train a tiny native-HF gemma3n text model
# under sdpa vs eager (identical init + data), padded lbs>=2 batches, and watch
# for NaN onset "after a few steps". This tests whether the eager fp32-softmax
# upcast (vs SDPA in-kernel softmax) diverges under training dynamics.
import sys
import torch
from transformers import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import Gemma3nForCausalLM

DEV = "cuda"
DT = torch.bfloat16
STEPS = 60
LBS = 2
SEQ = 24
PAD = 6  # right-pad the 2nd sample by this many tokens


def make_config():
    return Gemma3nTextConfig(
        vocab_size=1024, vocab_size_per_layer_input=1024,
        hidden_size=256, hidden_size_per_layer_input=64, intermediate_size=512,
        num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, sliding_window=8, num_kv_shared_layers=2,
        max_position_embeddings=128, rope_theta=10000.0, torch_dtype="bfloat16",
    )


def make_batch(cfg, gen):
    input_ids = torch.randint(1, cfg.vocab_size, (LBS, SEQ), generator=gen, device="cpu").to(DEV)
    attn = torch.ones(LBS, SEQ, dtype=torch.long, device=DEV)
    attn[1, SEQ - PAD:] = 0
    input_ids[1, SEQ - PAD:] = 0
    labels = input_ids.clone()
    labels[attn == 0] = -100  # ignore pad in loss
    return input_ids, attn, labels


def train(attn_impl, cfg, lr, use_ac=False):
    torch.manual_seed(0)
    model = Gemma3nForCausalLM(cfg).to(DEV, DT).train()
    model.config._attn_implementation = attn_impl
    model.model.config._attn_implementation = attn_impl
    if use_ac:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    gen = torch.Generator().manual_seed(123)
    first_nan = None
    losses = []
    for step in range(STEPS):
        input_ids, attn, labels = make_batch(cfg, gen)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        loss = out.loss
        losses.append(float(loss.detach().float()))
        if first_nan is None and (torch.isnan(loss) or torch.isinf(loss)):
            first_nan = step
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first_nan is not None and step >= first_nan + 2:
            break
    return first_nan, losses


if __name__ == "__main__":
    lr = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    use_ac = "--ac" in sys.argv
    cfg = make_config()
    print(f"torch={torch.__version__} lr={lr} steps={STEPS} lbs={LBS} pad={PAD} ac={use_ac}")
    for impl in ("eager", "sdpa"):
        first_nan, losses = train(impl, cfg, lr, use_ac=use_ac)
        tag = f"NaN@step{first_nan}" if first_nan is not None else "no NaN"
        shown = ", ".join(f"{x:.3f}" for x in losses[:8])
        last = f" ... last={losses[-1]:.4g}" if losses else ""
        print(f"  {impl:6s}: {tag:12s} | first losses: {shown}{last}")
