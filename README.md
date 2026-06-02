# Ternary Liquid LLM Research

**Goal**: Lower the in-context learning emergence threshold from 10B to ~100M parameters through data engineering.

## Folder Structure

```
ternary_liquid_LLM_research/
├── README.md                          ← this file
│
├── plan/                              ← research plans & hypotheses
│   └── plan.md                        ← ICL emergence research plan
│
├── lib/                               ← shared code library
│   ├── model.py                       ← GPT model (RoPE, GQA, ReLU²)
│   └── data.py                        ← data loader utilities
│
├── experiments/                       ← all training experiments
│   ├── icl/                           ★ ICL emergence research (current focus)
│   │   ├── train_icl.py               ← main training script (auto-scales to GPU)
│   │   ├── icl_data.py                ← episode generator + ICL-inductive data
│   │   ├── icl_eval.py                ← ICL evaluation benchmarks
│   │   ├── run.sh                     ← experiment runner
│   │   ├── configs/                   ← experiment config files
│   │   └── README.md                  ← full research claims + methodology
│   │
│   ├── 77M/                           ← 77M model training (venv lives here)
│   │   ├── venv/                      ← shared PyTorch venv (torch 2.12, CUDA 13.2)
│   │   ├── train_fast_77m.py          ← fast 77M training
│   │   ├── sft_77m.py / sft_77m_v2.py ← supervised fine-tuning
│   │   ├── chat_77m_sft.py            ← chat interface
│   │   ├── tokenizer/                 ← BPE tokenizer (32768 vocab)
│   │   └── original/                  ← original bf16 trained model
│   │
│   ├── 150M/                          ← 150M model training
│   │   ├── model.py                   ← GPT model (duplicated from lib/ for stability)
│   │   ├── train.py                   ← simple training script
│   │   ├── train_nanochat_style.py    ← nanochat-style training (Muon+AdamW, best-fit)
│   │   ├── data.py                    ← parquet data loader
│   │   └── chat.py                    ← chat interface
│   │
│   ├── bitnet/                        ← bitnet/ternary weight experiments
│   │   ├── train_bitnet.py
│   │   ├── train_bitnet_ternary.py
│   │   ├── train_ternary_fast.py
│   │   └── outputs_ternary_fast/
│   │
│   └── fp8 → archive/fp8             ← fp8 training (broken on Blackwell, archived)
│
├── refs/                              ← reference implementations & papers
│   ├── nanochat/                      ← Karpathy's nanochat (github.com/karpathy/nanochat)
│   ├── bitnet_refs/                   ← bitnet reference implementations
│   │   ├── bitnet_reversed_1/
│   │   ├── bitnet_reversed_2/
│   │   └── BitNet_official/
│   └── papers/                        ← research paper PDFs
│
├── models/                            ← trained models (cleaned)
│   └── bf16_trained/                  ← BF16 150M model
│       ├── final_model_bf16.pt        ← final model (164MB)
│       ├── loss_history.json
│       └── loss_curve.png
│
├── data/                              ← datasets
│   └── raw_data/                      ← ClimbMix parquet shards + train_tokens.npy
│       ├── cache/
│       ├── processed/
│       ├── raw/
│       └── scripts/
│
├── docs/                              ← documentation
│   ├── INDEX.md, README.md
│   ├── ARCHITECTURE_DIAGRAMS.md
│   ├── QUICK_REFERENCE.md
│   └── papers/                        ← paper PDFs
│
└── archive/                           ← old/deprecated code (for reference only)
    └── fp8/                           ← FP8 training (torch._scaled_mm NaN on RTX 5080)
```

## GPUs

| GPU | VRAM | Where |
|-----|------|-------|
| RTX 5080 | 16 GB | Desktop (local) |
| RTX PRO 6000 (Blackwell) | 96 GB | School |

All training scripts auto-detect GPU VRAM and scale batch sizes accordingly.

## Quick Start

```bash
# Activate environment
source experiments/77M/venv/bin/activate

# Run ICL research experiment
cd experiments/icl
./run.sh test           # quick smoke test
./run.sh single 100M 0.3 my_exp    # single experiment
./run.sh full           # full 12-run experiment matrix
```

## Research Hypothesis

**Data engineering (episode-format training with Zipfian bursty distributions) lowers the ICL emergence threshold from ~10B to ~100M parameters — a 100x reduction.**

See `experiments/icl/README.md` for full methodology.
