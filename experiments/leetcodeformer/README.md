# LeetCodeFormer — 20M Model Experiments

## Goal
Build a ≤20M parameter Transformer that can generate LeetCode Easy solutions by completion (given `def two_sum(nums, target):`, predict the body).

## Current Best Results
| Approach | Best Score | Notes |
|----------|-----------|-------|
| **RAG (template lookup)** | 10/10 | Practical solution — retrieves known template, not generation |
| **Curriculum + early stop (v21)** | 4/10 | Best pure-generation score — keyword matching, not execution |
| **Single-line compact + FIM (v6/v7)** | 3/10 | Keyword fragments in garbage output |
| **Everything else** | 0/10 | Loss→0 memorization, generation degenerates to repetition |

## The 20M Capacity Wall

**The model ALWAYS follows this pattern regardless of architecture or training approach:**
1. Training loss drops to near-zero (complete memorization of 2310 examples)
2. Generation degenerates to character/word repetition ("def def def...")
3. Score stays at 0/10 or at best 3-4/10 with keyword matching

**Why:** Embedding layer takes 4.2M of 20M budget (vocab 8192 × d_model 512 / 2 with weight tying). Only 15.8M backbone available for 6 layers of attention + FFN. This is insufficient for learning multi-line algorithmic code with data structures.

## Architectures Tried (10 in backbone_arch_innovation/)

| Architecture | Params | Score | 
|---|---|---|
| Transformer (baseline) | 16.42M | 10/10 on basic patterns |
| CP-Transformer (tensor decomposed) | 18.15M | 0/10 |
| FWNet (Fast-Weight Hypernetwork) | 16.69M | 1/10 |
| Fourier Neural Mixer | 17.00M | 2/10 |
| ConvMixer | 20.00M | 3/10 |
| TRM (Tiny Recursive Model v2) | 10.41M | 0/10 (training incomplete) |
| PKM Memory (Product Key, 65K slots) | 18.13M | 0/10 (30K steps, final eval) |
| LeetCodeFormer (RoPE + SwiGLU + GQA) | 19.98M | 0/10 |
| LeetCodeFormer-Deep (12 layers CP) | 17.61M | 0/10 |

## Training Approaches Tried (27+)

### Data Formats (v1-v7)
- **v1**: Basic code patterns → 10/10
- **v2**: LeetCode format fine-tune → 0-1/10
- **v3**: Comment-hinted code → 0/10
- **v4**: Pure code signature→body → 1/10
- **v5**: Deep CP-FFN (12 layers) → 0/10
- **v6**: Single-line compact format → 3/10 (best keyword match)
- **v7**: Fill-in-the-Middle → 3/10

### Regularization (v8-v12)
- **v8**: Label smoothing → 0/10 (model predicted uniform)
- **v9**: Pretrain→finetune → 2/10
- **v10**: Execution feedback self-improvement → 0/10
- **v11**: Adversarial input noise → 2/10
- **v12**: Knowledge distillation 50M→20M → 0/10

### Data Augmentation (v13-v22)
- **v13**: AST augmentation (600 variants) → 0/10
- **v14**: Real LeetCodeDataset (HF, 2641 problems) → 0/10
- **v15**: RAG → 3/10
- **v16**: Small vocab 1024 → 0/10
- **v17**: Multi-task + classification → 0/10
- **v18**: Small vocab 1024 + more backbone → 0/10
- **v19**: Instruction format → 0/10
- **v20**: Pure memorization diagnostic → 5/10 peak, then 0/10
- **v21**: Curriculum + early stopping → 4/10 (BEST)
- **v22**: Combined best → 0/10

### Smart Guy's Ideas
- **Grokking** (high weight decay, 50K steps): **1/10** — no sudden generalization
- **TRM** (recursive reasoning, paper 2510.04871): **0/10** — training timed out at 5K steps
- **PKM Memory** (65K slot associative memory, Lample 2019): **0/10** — same memorization wall
- **Execution traces** in training data (step-by-step state tracking): **0/10** — trace noise memorized
- **Grammar-constrained decoding** (structural Python validation): Training script crashed
- **Unlikelihood training** (penalize repetition): Too slow (4+ min per step)
- **CodeParrot 50K dataset**: Training started but interrupted

### Untried
- **Continuous latent thought / pause tokens** — add <THINK> tokens for internal reasoning
- **Uncertainty heads** (paper 2511.06209) — step-level verification head
- **TinyCodes 1M dataset** — dataset doesn't exist on HF (name may be wrong)
- **Best-of-N + grammar constraint at inference** — code is written but training crashed
- **Execution traces with actual runtime values** — simple AST-level trace didn't help

## Key Files

```
experiments/leetcodeformer/
├── model.py                    # LeetCodeFormer (RoPE + SwiGLU + GQA)
├── pkm_layer.py                # PKM memory layer (65K slots)
├── trm_model_v2.py             # Tiny Recursive Model v2
├── leetcode_data.py            # Synthetic data generator
├── rag_solver.py               # RAG template solver (10/10 working)
├── chat.py                     # Interactive chat (3 modes)
├── train_pkm.py                # PKM training script
├── train_ulgram.py             # Unlikelihood + grammar training
├── train_trace.py              # Execution trace training
├── train_codeparrot.py         # CodeParrot 50K training
├── train_trm.py                # TRM training
├── train_grok.py               # Grokking training
├── train_v*.py                 # v1-v22 training scripts
└── runs/                       # Saved checkpoints
backbone_arch_innovation/
├── TECHNICAL_REPORT.md         # Full report of 10 architectures
├── innovation_concepts.txt     # 150+ research concepts
├── fwnet.py / cp_transformer.py / fnm.py / ...
papers/                          # Research papers
├── 2510.04871v1.pdf            # TRM: Recursive Reasoning
├── 2511.06209v2.pdf            # UHeads: Uncertainty Heads
├── 2511.22138v1.pdf            # TinyLLM Evaluation
├── 2106.13898v2.pdf            # Liquid Time-Constant Networks
└── 2511.23404v1.pdf            # LFM2 Technical Report
```

## Conclusion
A 20M parameter Transformer cannot learn to generate multi-line algorithmic Python code. The model has enough capacity to memorize 2310 training examples (loss→0) but too little to learn abstract algorithm patterns that generalize to unseen problems. At every checkpoint, generation degenerates to character/word repetition. The practical working solution is RAG (retrieval + template library), which scores 10/10 but doesn't involve model-based generation.
