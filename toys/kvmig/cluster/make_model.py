"""Create a scaled-down, randomly initialised model for replay.

Outputs are replayed (fixed lengths, ignore_eos), so model quality is irrelevant; only the
architecture matters: compute per token and KV bytes per token. This lets you choose a size that
fits an A16 GPU while keeping a real architecture and tokenizer.

  python cluster/make_model.py --base Qwen/Qwen2.5-1.5B --layers 14 --out models/qwen-mini
  (run inside the vLLM image: apptainer exec vllm.sif python3 cluster/make_model.py ...)

Any field left unset keeps the base model's value.
"""
import argparse

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="HF id or dir of the architecture/tokenizer to copy")
ap.add_argument("--layers", type=int)
ap.add_argument("--hidden", type=int)
ap.add_argument("--intermediate", type=int)
ap.add_argument("--heads", type=int)
ap.add_argument("--kv-heads", type=int)
ap.add_argument("--max-pos", type=int)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = AutoConfig.from_pretrained(a.base)
for k, v in {"num_hidden_layers": a.layers, "hidden_size": a.hidden, "intermediate_size": a.intermediate,
             "num_attention_heads": a.heads, "num_key_value_heads": a.kv_heads,
             "max_position_embeddings": a.max_pos}.items():
    if v is not None:
        setattr(cfg, k, v)
if a.hidden or a.heads:
    cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16)
model.save_pretrained(a.out)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
kv = 2 * cfg.num_hidden_layers * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * hd * 2
n = sum(p.numel() for p in model.parameters())
print(f"saved {a.out}: {n / 1e9:.2f}B params ({n * 2 / 1e9:.1f} GB fp16), KV {kv} B/token")
