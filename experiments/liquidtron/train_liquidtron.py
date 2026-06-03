#!/usr/bin/env python3
"""
train_liquidtron.py — Train LiquidTron + Transformer Baseline
"""
import os, sys, math, time, argparse, random
from datetime import datetime
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from tqdm import tqdm

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import model
sys.path.insert(0, os.path.join(_PROJ, 'experiments', 'liquidtron'))
from model import LiquidTron, TransformerBaseline, configs as MODEL_CONFIGS

# Import data generator and tokenizer explicitly by path
spec_data = os.path.join(_PROJ, 'experiments', 'liquidtron', 'data.py')
spec_tok = os.path.join(_PROJ, 'experiments', 'tinycoder', 'tokenizer.py')

def load_data_generator():
    import importlib.util
    sys.path.insert(0, os.path.join(_PROJ, 'experiments', 'tinycoder'))
    spec = importlib.util.spec_from_file_location("tinycoder_data", spec_data.replace('liquidtron', 'tinycoder'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CodeGenerator()

# Actually, let's just inline a minimal data generator
class SimpleDataGen:
    """Generates code + QA data without external dependencies."""
    def __init__(self):
        self.rng = random.Random(42 + os.getpid())
        # QA pairs
        self.qa = [
            ("Q: What is a list comprehension?\nA:", " [x**2 for x in range(10)] creates squares"),
            ("Q: How do I read a file?\nA:", " with open('file.txt', 'r') as f: content = f.read()"),
            ("Q: What is a decorator?\nA:", " A function that extends another function's behavior"),
            ("Q: How do I handle exceptions?\nA:", " try/except blocks catch and handle errors"),
            ("Q: What is a lambda?\nA:", " A small anonymous function: lambda x: x*2"),
            ("Q: How do I sort a dict by value?\nA:", " sorted(d.items(), key=lambda x: x[1])"),
            ("Q: What's the difference between list and tuple?\nA:", " Lists mutable, tuples immutable"),
            ("Q: How do I use argparse?\nA:", " parser = argparse.ArgumentParser()"),
            ("Q: Explain list slicing\nA:", " my_list[start:stop:step]"),
            ("Q: How do I write a unit test?\nA:", " unittest.TestCase with assertEqual"),
        ]
        # Code templates
        self.code_templates = [
            "def fibonacci(n):\n    a, b = 0, 1\n    result = []\n    for _ in range(n):\n        result.append(a)\n        a, b = b, a + b\n    return result",
            "def is_palindrome(s):\n    s = s.lower().replace(' ', '')\n    return s == s[::-1]",
            "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
            "def circle_area(radius):\n    return math.pi * radius ** 2",
            "def safe_divide(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None",
            "def read_file(path):\n    with open(path, 'r') as f:\n        return f.read()",
            "def write_file(path, content):\n    with open(path, 'w') as f:\n        f.write(content)",
            "def count_vowels(s):\n    vowels = 'aeiou'\n    return sum(1 for c in s.lower() if c in vowels)",
            "def find_max(lst):\n    return max(lst) if lst else None",
            "def reverse_list(lst):\n    return lst[::-1]",
            "import json\n\ndef save_json(data, path):\n    with open(path, 'w') as f:\n        json.dump(data, f, indent=2)",
            "def merge_dicts(d1, d2):\n    result = d1.copy()\n    result.update(d2)\n    return result",
            "def chunk_list(lst, n):\n    return [lst[i:i+n] for i in range(0, len(lst), n)]",
            "def flatten(lst):\n    return [item for sublist in lst for item in sublist]",
            "class Counter:\n    def __init__(self):\n        self.count = 0\n    def increment(self):\n        self.count += 1\n    def reset(self):\n        self.count = 0",
        ]
        # Instruction templates
        self.instructions = [
            "Write a function to check if even:\ndef is_even(n):\n    return n % 2 == 0",
            "Write a function to find duplicates:\ndef find_dupes(lst):\n    return list({x for x in lst if lst.count(x) > 1})",
        ]
    
    def generate_batch(self, n):
        texts = []
        for _ in range(n):
            r = self.rng.random()
            if r < 0.5:
                texts.append(self.rng.choice(self.code_templates))
            elif r < 0.85:
                q, a = self.rng.choice(self.qa)
                texts.append(q + a)
            else:
                texts.append(self.rng.choice(self.instructions))
        return texts

# Load tokenizer
def load_tokenizer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tinycoder_tok", 
        os.path.join(_PROJ, 'experiments', 'tinycoder', 'tokenizer.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TinyCoderTokenizer()


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A'
    print(f"Device: {device} ({gpu_name})")

    cfg = MODEL_CONFIGS[args.preset]
    is_liquid = 'liquid' in args.preset
    ModelClass = LiquidTron if is_liquid else TransformerBaseline
    model = ModelClass(cfg).to(device)

    total = sum(p.numel() for p in model.parameters())
    ne = model.non_embedding_params
    print(f"Model: {args.arch} ({args.preset})")
    print(f"  Total params: {total/1e6:.1f}M")
    print(f"  Non-embedding: {ne/1e6:.1f}M")

    if args.compile:
        model = torch.compile(model, dynamic=False)
        print(f"  Compiled: yes")

    batch_size = args.batch
    seq_len = cfg.n_positions
    tok_per_param = 8
    target_tokens = int(tok_per_param * ne)
    tokens_per_step = batch_size * seq_len
    n_steps = max(100, target_tokens // tokens_per_step)

    print(f"\nTraining:")
    print(f"  Batch: {batch_size} × {seq_len} = {tokens_per_step:,} tok/step")
    print(f"  Steps: {n_steps}")

    data_gen = SimpleDataGen()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = max(1, n_steps // 20)

    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_id

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.arch}_{args.run}_{timestamp}"
    out_dir = os.path.join(_PROJ, 'experiments', 'liquidtron', 'runs', run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output: {out_dir}")

    best_loss = float('inf')
    loss_history = []
    pbar = tqdm(total=n_steps, desc=f"{args.arch}")
    model.train()

    target_achieved = False
    for step in range(n_steps):
        if step < warmup:
            lr_frac = min(1.0, (step + 1) / warmup)
        else:
            prog = (step - warmup) / (n_steps - warmup)
            lr_frac = 0.1 + 0.9 * (1 + math.cos(math.pi * prog)) / 2
        for g in optimizer.param_groups:
            g['lr'] = args.lr * lr_frac

        texts = data_gen.generate_batch(batch_size)
        x_list, y_list = [], []
        for text in texts:
            ids = tokenizer.encode(text, add_bos=True)
            if len(ids) > seq_len + 1:
                ids = ids[:seq_len + 1]
            elif len(ids) < seq_len + 1:
                ids = ids + [pad_id] * (seq_len + 1 - len(ids))
            x_list.append(torch.tensor(ids[:seq_len], dtype=torch.long))
            y_list.append(torch.tensor(ids[1:seq_len + 1], dtype=torch.long))

        x = torch.stack(x_list).to(device)
        y = torch.stack(y_list).to(device)

        logits, loss = model(x, targets=y)
        loss_val = loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

        loss_history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val

        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss_val:.4f}', 'best': f'{best_loss:.4f}'})

        if best_loss < 1.5 and not target_achieved and step > n_steps // 3:
            target_achieved = True
            print(f"\n  ✓ Target loss < 1.5 achieved at step {step+1}!")

    pbar.close()
    print(f"\nBest loss: {best_loss:.4f}  |  Target < 1.5: {'✓' if best_loss < 1.5 else '✗'}")

    if args.run != "debug":
        ckpt = {
            'step': step+1, 'model_dict': model.state_dict(),
            'loss': best_loss, 'config': cfg.__dict__,
            'loss_history': loss_history, 'arch': args.arch,
            'target_achieved': best_loss < 1.5,
        }
        torch.save(ckpt, os.path.join(out_dir, 'final.pt'))
        torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
        print(f"Saved: {out_dir}/")

    return best_loss


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['liquidtron', 'transformer'], default='liquidtron')
    parser.add_argument('--preset', default='liquidtron-19M')
    parser.add_argument('--run', default='debug')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--compile', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    train(args)
