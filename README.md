# LeetCode Small LLM

**Train a small LLM (~200M params) to solve LeetCode problems by reading English descriptions and writing Python code.**

## Quick Start

```bash
# 1. Activate environment
source experiments/77M/venv/bin/activate

# 2. Train the model
cd leetcode_small
python3 -B -u train.py --data data/sequences_lc_fixed.pkl --n-steps 5000 ...

# 3. Watch training
# Open http://localhost:8899 in your browser

# 4. Test the model
python3 -B -u -c "
from tokenizer import LeetCodeTokenizer, BOS_ID
from model import make_model
# ... generate and test code
"
```

## Folder Structure

```
llm_test/
├── README.md                         ← this file
├── leetcode_small/                   ★ current project focus
│   ├── model.py                      ← GPT model (RoPE, GQA, ReLU², RMSNorm)
│   ├── train.py                      ← training loop (pretrain / SFT)
│   ├── tokenizer.py                  ← 512-token custom Python tokenizer (STABLE)
│   ├── tokenizer_v2.py               ← 2048-token tokenizer with English words (experimental)
│   ├── monitor.py                    ← dashboard on port 8899
│   ├── PROGRESS.md                   ← full development log (start here)
│   ├── .gitignore                    ← excludes large files
│   ├── runs/
│   │   ├── v6_fixed/                 ← 50M model checkpoint (proven working)
│   │   └── sft_v6/                   ← 199M model checkpoint (latest)
│   └── data/                         ← pickled training sequences (gitignored)
│
├── python_dataset/                   ← 4 curated English+code datasets
│   ├── leetcode/                     ← 2,641 pairs
│   ├── codeexercise/                 ← 27,224 pairs
│   ├── codeforces/                   ← 869 Python pairs
│   ├── nemotron/                     ← 21 pairs (CoT reasoning subset)
│   ├── download_all.py               ← re-fetch all datasets
│   └── README.md                     ← dataset documentation
│
├── plan/
│   └── leetcode_small_plan.md        ← full plan + next steps
│
├── experiments/
│   ├── 77M/                          ← shared PyTorch venv (torch 2.12, CUDA 13.2)
│   │   └── venv/                     ← activate with source experiments/77M/venv/bin/activate
│   ├── leetcodeformer/               ← synthetic LeetCode test problems
│   │   └── leetcode_data.py          ← 34 problems with test functions
│   └── ...                           ← other experiments (ICL, bitnet, etc.)
│
├── refs/
│   ├── nanochat/                     ← Karpathy's nanochat (reference)
│   ├── archive/                      ← old docs (architecture, FP8, BitNet, ternary)
│   └── old/                          ← old reference files (150M model, ClimbMix loader)
│
├── docs/
│   ├── INDEX.md                      ← documentation index
│   ├── PROJECT_STATUS.md             ← old status (superseded by PROGRESS.md)
│   └── STATUS.md                     ← old training status (superseded)
│
└── archive/                          ← old experiments (FP8, etc.)
```

## Files in `leetcode_small/`

| File | Purpose |
|------|---------|
| `model.py` | 200M GPT: 18L×768D, 12H/4KV GQA, 8× FFN=6144, RoPE, ReLU², RMSNorm. Also supports smaller sizes via arguments. |
| `train.py` | Full training loop: data loading, warmup cosine LR, gradient accumulation, logging, eval, checkpoint saving, code samples generation. |
| `tokenizer.py` | **Stable** 512-token custom tokenizer. Python keywords(35), operators(40), VAR slots(100), builtins(100), numbers(100), byte fallback(133). |
| `tokenizer_v2.py` | Experimental 2048-token tokenizer with English words, bigrams, INDENT token. Not stable yet. |
| `monitor.py` | Flask-like HTTP server on port 8899. Shows live training progress, loss curve, generated code samples. Refresh every 2s. |
| `PROGRESS.md` | Complete development history from zero to 200M model — 12 phases, 10 lessons learned. |

## How To Use

### Train a model
```bash
cd leetcode_small
source ../experiments/77M/venv/bin/activate

# Pretrain on English+code pairs
python3 -B -u train.py --data data/sequences_lc_fixed.pkl \
  --n-steps 5000 --batch-size 24 --max-seq-len 512 \
  --n-embd 768 --n-layer 18 --n-head 12 --n-kv-head 4 --n-inner 6144 \
  --warmup-steps 500 --lr 3e-4 --out-dir runs/my_run

# SFT on LeetCode-only data
python3 -B -u train.py --data data/sft_v5.pkl \
  --n-steps 2000 --batch-size 24 --max-seq-len 512 \
  --n-embd 768 --n-layer 18 --n-head 12 --n-kv-head 4 --n-inner 6144 \
  --warmup-steps 200 --lr 5e-5 --out-dir runs/my_sft
```

### Watch training
Open `http://localhost:8899` in your browser.

### Test code generation
```python
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID
from model import make_model
from leetcode_data import PROBLEM_TEMPLATES

tok = LeetCodeTokenizer()
model, _ = make_model(vocab_size=512, device='cuda')
# Load checkpoint
# Generate: sig→body, then exec with test cases
```

### Build training data from datasets
```bash
# On new machine, re-fetch all datasets
cd ~/Desktop/python_dataset
pip install datasets requests
python download_all.py

# Then build .pkl files for training
cd ~/Desktop/llm_test/leetcode_small
python3 -B -u -c "
from prepare_data import download_leetcode, ...
"
```

## Hardware

| GPU | VRAM | Max Batch | ETA 5000 steps |
|-----|------|-----------|----------------|
| RTX PRO 6000 | 96 GB | 24 (safe) | ~1 hour |
| RTX 4090 | 24 GB | 12 (safe) | ~2 hours |

Always use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to prevent fragmentation OOMs.

## Key Lessons

1. **Never change the tokenizer mid-project** — every shift in vocab indices invalidates all prior checkpoints
2. **Strip class wrappers** from LeetCode solutions — `class Solution:` adds 8-space indentation
3. **LeetCode-only data beats mixed data** — CodeExercise (27K) is docstring-heavy and pollutes code generation
4. **500-token vocab is enough** for Python code + English problem descriptions when using byte fallback

## Status

The 50M proof-of-concept generates syntactically valid Python with algorithmic patterns (DSU, KMP).
The 200M model needs one clean train from scratch with a stable tokenizer to reach production quality.
See `plan/leetcode_small_plan.md` for the exact next steps.
