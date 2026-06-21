# LeetCode Small LLM — Plan

## Goal
Build a ~200M parameter LLM that reads English LeetCode problem descriptions and generates correct Python solutions. Target: solve easy problems like **two_sum**, **contains_duplicate**, **fizzbuzz**.

---

## What's Done ✅

### Phase 1: Foundation (50M proof-of-concept)
- **Architecture**: GPT with RoPE, GQA (8H/2KV), ReLU², RMSNorm — 14L×576D, 49.4M params
- **Tokenizer**: 512-token custom vocab (keywords, operators, VAR slots, byte fallback)
- **Variable normalization**: AST-based replacement of user identifiers → VAR_0..VAR_N
- **Result**: Model generated real algorithmic patterns (DSU, KMP) with proper Python indentation
- **Checkpoint**: `runs/v6_fixed/model_final.pt`

### Phase 2: Datasets
- **4 datasets collected** at `~/Desktop/python_dataset/`:
  | Dataset | Pairs | Source |
  |---------|-------|--------|
  | leetcode/ | 2,641 | newfacade/LeetCodeDataset |
  | codeexercise/ | 27,224 | codefuse-ai/CodeExercise-Python-27k |
  | codeforces/ | 869 | open-r1/codeforces-cots (97% C++, filtered) |
  | nemotron/ | 21 | nvidia/Nemotron-SFT-Competitive-Programming-v2 (subset) |
- **Total**: 30,755 English+code pairs
- **Download script**: `download_all.py` — re-runnable on new machine

### Phase 3: 200M Model
- **Architecture**: 18L×768D, 12H/4KV GQA, 8× FFN (6144)
- **Vocab sizes tested**: 512, 1024, 1536, 2048
- **Training runs**: 8+ pretrain + 6 SFT runs (various tokenizer/data configs)
- **Best pretrain**: v8_200m — 8000 steps, loss 0.076, 102K sequences
- **Best SFT**: sft_lc2 — 2000 steps with INDENT token, loss 0.108

### Phase 4: Infrastructure
- **Dashboard**: monitor.py on port 8899 (live training progress, loss curve, code samples)
- **Progress log**: PROGRESS.md (full development history)
- **Code generation tests**: 34 synthetic LeetCode problems with test functions

---

## Key Lessons Learned 🔑

1. **Tokenizer stability is critical**: Every change to the tokenizer invalidates ALL prior training because vocab indices shift. Never change the tokenizer between pretrain and SFT.
2. **Class wrapper breaks indentation**: LeetCode solutions are inside `class Solution:` — stripping the class and dedenting by 4 spaces is essential for proper code generation.
3. **Data quality > quantity**: CodeExercise (27K) is docstring-heavy and overwhelmed the LeetCode data (2.6K). LeetCode-only training produces better code.
4. **OOM prevention**: 200M model fits in 28GB at batch=24, seq=512. Batch=48 needs 55GB. Batch=96 causes OOM at 95GB.
5. **INDENT token approach**: Adding a dedicated 4-space INDENT token works in theory but requires training from scratch (not fine-tuning).

---

## Plan: Next Steps 🎯

### Step 1: Clean Train from Scratch (1.5 hours)
The critical fix: use the **original unmodified tokenizer** (512-token, byte-level indentation) + 200M architecture + class-stripped LeetCode data. Do NOT change the tokenizer at any point.

```bash
# Pretrain: 5000 steps on English→code pairs
python3 -B -u train.py --data data/sequences_lc_fixed.pkl \
  --n-steps 5000 --batch-size 24 --max-seq-len 512 \
  --n-embd 768 --n-layer 18 --n-head 12 --n-kv-head 4 --n-inner 6144 \
  --warmup-steps 500 --log-every 200 --eval-every 2000 \
  --grad-accum 1 --lr 3e-4 --out-dir runs/pretrain_clean
```

```bash
# SFT: 2000 steps on LeetCode-only class-stripped data
python3 -B -u train.py --data data/sft_v5.pkl \
  --n-steps 2000 --batch-size 24 --max-seq-len 512 \
  --n-embd 768 --n-layer 18 --n-head 12 --n-kv-head 4 --n-inner 6144 \
  --warmup-steps 200 --log-every 200 --eval-every 1000 \
  --grad-accum 1 --lr 5e-5 --out-dir runs/sft_clean
```

### Step 2: Test Code Generation (10 min)
```bash
# Load the SFT model and test on all 34 problems
python3 -B -u -c "
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID
from model import make_model
from leetcode_data import PROBLEM_TEMPLATES
# ... test each problem with sig→body generation
"
```

### Step 3: RLPIF — Execution Feedback RL (1 hour)
If the model generates proper indented code but incorrect answers:
- Generate N samples per problem
- Execute each against test cases
- Reward: +1.0 correct, +0.3 runs but wrong, -0.1 error
- REINFORCE policy gradient update

### Step 4: Iterate
- If model still fails: add more LeetCode-like training data
- If model overfits to specific problems: increase augmentation
- Target: solve two_sum, contains_duplicate, fizzbuzz

---

## Hardware Requirements

| Component | Needed |
|-----------|--------|
| GPU | RTX 4090 (24GB) or RTX PRO 6000 (96GB) |
| Batch size | 24 on 96GB GPU, 12 on 24GB GPU |
| Seq len | 512 tokens (English + code) |
| Model size | 200M params (~800MB weights) |
| VRAM | safe: 28GB @ batch=24, seq=512 |
| Time | ~1.5h per full pretrain + SFT |

---

## Data Pipeline

```mermaid
flowchart LR
    A[LeetCode Dataset] --> B[Strip class wrapper]
    B --> C[Normalize variables]
    C --> D[Tokenize with 512-tokenizer]
    D --> E[Pack as BOS+English+EOS+Code+EOS]
    E --> F[Pretrain / SFT]
```

## Files

| File | Purpose |
|------|---------|
| `model.py` | 200M GPT with RoPE, GQA, ReLU² |
| `train.py` | Training loop with logging, eval, checkpoint |
| `tokenizer.py` | Original 512-token tokenizer (stable) |
| `tokenizer_v2.py` | 2048-token experimental tokenizer |
| `monitor.py` | Dashboard on port 8899 |
| `PROGRESS.md` | Full development history |
