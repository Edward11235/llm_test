#!/usr/bin/env python3
"""
Chat with the 150M model (pretrained or SFT'd).
Usage:
  python chat.py                     # SFT model
  python chat.py --original          # pretrained (base) model
  python chat.py "your prompt here"  # single prompt mode
"""
import os, sys, torch

from model import GPT, GPTConfig
from data import load_tokenizer

# Tokenizer (nanochat)
tokenizer = load_tokenizer()
BOS = 32759
USER_S = 32760
USER_E = 32761
ASST_S = 32762
ASST_E = 32763

VOCAB_SIZE = 32768

BASE_DIR = os.path.dirname(__file__)
SFT_PATH = os.path.join(BASE_DIR, "sft", "sft_final.pt")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
BEST_PATH = os.path.join(CKPT_DIR, "model_best.pt")
FINAL_PATH = os.path.join(CKPT_DIR, "model_final_bare.pt")

device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig(vocab_size=VOCAB_SIZE, n_positions=1024)
model = GPT(config).to(device)
model.eval()

# Determine which checkpoint to load
mode = "original"
if len(sys.argv) > 1 and sys.argv[1] == "--original":
    mode = "original"
    sys.argv = [sys.argv[0]] + sys.argv[2:]
else:
    # Try SFT first, then best pretrained, then final pretrained
    for ckpt_path in [SFT_PATH, BEST_PATH, FINAL_PATH]:
        if os.path.exists(ckpt_path):
            mode = "sft" if ckpt_path == SFT_PATH else "pretrained"
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            # Handle both full save and state_dict-only
            if 'model_state_dict' in sd:
                sd = sd['model_state_dict']
            elif isinstance(sd, dict) and 'model' in sd:
                sd = sd['model']
            sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            print(f"Loaded {mode} model: {ckpt_path}")
            break
    else:
        print("No SFT or pretrained checkpoint found! Loading uninitialized model (will be random).")

total = sum(p.numel() for p in model.parameters())
print(f"{total/1e6:.1f}M params")

def tokenize_for_chat(text):
    return tokenizer.encode_ordinary(text)

def format_chat(history):
    tokens = [BOS]
    for msg in history:
        role, content = msg["role"], msg["content"]
        if role == "user":
            tokens.append(USER_S)
            tokens.extend(tokenize_for_chat(content))
            tokens.append(USER_E)
        elif role == "assistant":
            tokens.append(ASST_S)
            tokens.extend(tokenize_for_chat(content))
            tokens.append(ASST_E)
    return tokens

# Single prompt mode
if len(sys.argv) > 1:
    prompt = " ".join(sys.argv[1:])
    tokens = [BOS, USER_S] + tokenize_for_chat(prompt) + [USER_E, ASST_S]
    inp = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model.generate(inp, max_new=128, temp=0.7, top_k=50, eos_id=ASST_E)
    resp = tokenizer.decode(out[0][len(inp[0]):].tolist())
    print(resp)
else:
    # Interactive mode
    print("Interactive. Type 'quit' to exit.\n")
    history = []
    while True:
        prompt = input("\nUser: ")
        if prompt.lower() in ("quit", "exit"):
            break
        history.append({"role": "user", "content": prompt})
        tokens = format_chat(history)
        inp = torch.tensor(tokens[-1500:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            out = model.generate(inp, max_new=128, temp=0.7, top_k=50, eos_id=ASST_E)
        resp = tokenizer.decode(out[0][len(inp[0]):].tolist())
        print(f"\nAssistant: {resp}")
        history.append({"role": "assistant", "content": resp})
