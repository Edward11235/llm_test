# TinyCoder — 33M Python Code Generator

A 33M-parameter model that generates correct Python code. Trained in **6 minutes** on an RTX 5080.

## Quick Results

```bash
cd /home/edward/Desktop/ternary_liquid_LLM_research/experiments/tinycoder
source /home/edward/Desktop/ternary_liquid_LLM_research/experiments/77M/venv/bin/activate

# Run the trained model:
python -c "
from model import TinyCoder, configs
from tokenizer import TinyCoderTokenizer
import torch

device = 'cuda'
model = TinyCoder(configs['50M']).to(device)
state = torch.load('runs/50M_tinycoder_v1_20260602_150054/model.pt', weights_only=True)
model.load_state_dict(state)
model.eval()
tok = TinyCoderTokenizer()

for prompt in ['def fibonacci(n):', 'def is_prime(n):', 'def is_palindrome(s):']:
    ids = tok.encode(prompt, add_bos=True)
    inp = torch.tensor([ids], device=device)
    out = model.generate(inp, max_new=80, temp=0.4, top_k=30)
    print(tok.decode(out[0].tolist()))
    print()
"
```

## Verified Results

| Function | Generated Code | Executes? |
|----------|---------------|-----------|
| `fibonacci(n)` | `a,b=0,1` loop with append | ✅ `[0,1,1,2,3,5,8,13,21,34]` |
| `is_palindrome(s)` | `.lower()` + slice reverse | ✅ `True` |
| `is_prime(n)` | sqrt loop, `<2` check | ✅ `(True, False)` |
| `circle_area(r)` | `math.pi * r**2` | ✅ `78.54` |
| `safe_divide(a,b)` | try/except ZeroDivisionError | ✅ `(5.0, None)` |
| `read_file(path)` | `with open...return f.read()` | ✅ syntax |

## Retraining

```bash
# Quick train (6 min)
python train_tinycoder.py --preset=50M --run=my_run --batch=24

# With more data (2 tok/param, ~49M tokens)
python train_tinycoder.py --preset=50M --run=my_run_v2 --batch=24
```

## Paper

See `PAPER.md` for the full paper draft.

## Files

| File | What |
|------|------|
| `model.py` | TinyCoder: hybrid GatedConv + GQA, 8K vocab |
| `tokenizer.py` | Python BPE tokenizer (trained on 24K .py files) |
| `tokenizer.json` | Trained tokenizer (8,192 vocab) |
| `data.py` | Synthetic Python code generator (500+ templates) |
| `train_tinycoder.py` | Training script |
| `eval_tinycoder.py` | Evaluation |
| `PAPER.md` | Paper draft |
| `runs/50M_tinycoder_v1_*` | Best model (v1, clean patterns) |
| `runs/50M_tinycoder_v2_*` | V2 model (more diverse data) |
