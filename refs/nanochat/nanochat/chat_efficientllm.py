#!/usr/bin/env python3
"""Chat with EfficientLLM-134M"""
import sys
import os
import json
import torch
from huggingface_hub import snapshot_download

model_id = "xrxing/EfficientLLM-134M"
cache_dir = os.path.expanduser("~/.cache/efficientllm")
print(f"Downloading {model_id}...")
model_path = snapshot_download(repo_id=model_id, cache_dir=cache_dir, local_files_only=False)
print(f"Downloaded to {model_path}")

# Restore original config.json (the 757 hidden size) if we corrupted it earlier
config_path = os.path.join(model_path, "config.json")
with open(config_path) as f:
    config = json.load(f)
if config.get("hidden_size") != 757:
    print("Restoring hidden_size to 757...")
    config["hidden_size"] = 757
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

# Patch the custom code to not require flash_attn
custom_code_path = os.path.join(model_path, "inverse_llama2.py")
with open(custom_code_path) as f:
    code = f.read()
code = code.replace(
    "if is_flash_attn_2_available():\n    from flash_attn import flash_attn_func, flash_attn_varlen_func\n    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa",
    "try:\n    from flash_attn import flash_attn_func, flash_attn_varlen_func\n    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input\nexcept ImportError:\n    pass"
)
with open(custom_code_path, "w") as f:
    f.write(code)

# Patch LlamaConfig validation to allow 757 not divisible by 5
import transformers.models.llama.configuration_llama as llama_config
llama_config.LlamaConfig.validate_architecture = lambda self: None

from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
).to(device)

tokenizer = AutoTokenizer.from_pretrained(model_path)

param_count = sum(p.numel() for p in model.parameters())
print(f"Loaded! {param_count/1e6:.0f}M params\n")

if len(sys.argv) > 1:
    prompt = " ".join(sys.argv[1:])
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs, max_new_tokens=128, temperature=0.7, do_sample=True,
        pad_token_id=tokenizer.eos_token_id or 0
    )
    print(tokenizer.decode(out[0], skip_special_tokens=True))
else:
    print("Interactive mode. Type 'quit' to exit.\n")
    while True:
        prompt = input("> ")
        if prompt.lower() in ("quit", "exit"):
            break
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs, max_new_tokens=128, temperature=0.7, do_sample=True,
            pad_token_id=tokenizer.eos_token_id or 0
        )
        print(tokenizer.decode(out[0], skip_special_tokens=True))
        print()
