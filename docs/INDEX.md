# Documentation Index

Complete guide to all documentation in this project.

## Main Documentation

### 📚 [TERNARY_LLM_TUTORIAL.md](TERNARY_LLM_TUTORIAL.md) ⭐
**Complete guide to ternary LLMs (23,000 words)**

- 10 comprehensive chapters
- From fundamentals to implementation
- Hands-on exercises
- Perfect for learning

### 📋 [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
**One-page cheat sheet**

- Core concepts at a glance
- Code snippets
- Common issues & solutions
- Quick debugging commands

### 📊 [PROJECT_STATUS.md](PROJECT_STATUS.md)
**Current project status**

- Completed experiments
- Training results
- Hardware configuration
- Next steps

## Folder-Specific Documentation

### [01_fp8_training/README.md](../01_fp8_training/README.md)
FP8 training experiments with Transformer Engine

- Setup instructions
- Training results
- Troubleshooting
- Performance tips

### [02_bitnet_ternary/README.md](../02_bitnet_ternary/README.md)
BitNet b1.58 implementation details

- Architecture deep dive
- Quantization math
- Implementation guide
- Comparison with FP8

### [../README.md](../README.md)
Main project overview

- Project structure
- Quick start guide
- Training results
- Key findings

## New Findings (May 18)

### SFT (Supervised Fine-Tuning)
SFT transforms a rambling pretrained model into a conversational assistant by training on structured chat data (SmolTalk, MMLU, GSM8K). The model learns the conversation *format* (user→assistant→end), not new knowledge. **BPB drops dramatically** because the format is predictable.

**Key insight**: A 286M model after SFT answers questions coherently. Without SFT, it just completes text.

### Nanochat Architecture
Nanochat uses Muon optimizer (orthogonalization → faster convergence), rotary embeddings, QK normalization, ReLU² activation, no biases, and GQA. Single `--depth` dial auto-calculates all hyperparameters. A d12 (286M) trains in ~4 hours on RTX 5080.

### EfficientLLM-134M
Custom Llama architecture with hidden_size=757 (not divisible by standard heads). Requires transformers 4.42.0 + trust_remote_code=True. Good perplexity but needs SFT for chat.

### ICL Emergence Research Plan
Goal: lower emergence threshold for in-context learning to 100M parameters. Key insight from Chan et al. (2022): data properties (Zipfian, bursty, multi-task) > model scale. Full plan in `01_research_plan/`.

### Speed Tricks
- `torch.compile(model, dynamic=False)` → 1.5-2× speedup, free
- Smaller vocab (32768 vs 50257) → ~36% less compute on logits
- Reduce batch + grad accum → same effective batch, less VRAM
- BF16 is better than NF4 for fine-tuning (no quantization loss)

## Learning Path

### For Beginners

1. Start with: **QUICK_REFERENCE.md** (5 min)
2. Read: **TERNARY_LLM_TUTORIAL.md** Chapters 1-3 (30 min)
3. Try: Exercise 1 in Tutorial (10 min)
4. Read: **02_bitnet_ternary/README.md** (15 min)
5. Run: `train_bitnet_ternary.py`

### For Practitioners

1. Skim: **QUICK_REFERENCE.md** (2 min)
2. Read: **TERNARY_LLM_TUTORIAL.md** Chapters 4-6 (20 min)
3. Study: `02_bitnet_ternary/src/bitnet_pure_ternary.py` (15 min)
4. Read: **01_fp8_training/README.md** for comparison (10 min)
5. Compare: FP8 vs Ternary results

### For Researchers

1. Read: **PROJECT_STATUS.md** (5 min)
2. Study: **TERNARY_LLM_TUTORIAL.md** Chapters 7-9 (30 min)
3. Analyze: `03_reference_implementations/` repos
4. Read: Papers in `04_papers/`
5. Implement: Custom CUDA kernels (Chapter 9.3)

## Code Locations

### Implementations

```
01_fp8_training/
├── train_fp8_optimized.py     # Best FP8 training
├── train_bf16.py              # Baseline
└── src/
    ├── model_te.py            # Transformer Engine model
    └── model_bf16.py          # BF16 model

02_bitnet_ternary/
├── train_bitnet_ternary.py    # Pure ternary training
├── train_bitnet.py            # W2A8 training
└── src/
    ├── bitnet_pure_ternary.py # True {-1,0,+1}
    ├── bitnet_training.py     # W2A8 version
    └── model.py               # Original implementation
```

### Reference Code

```
03_reference_implementations/
├── BitNet_official/           # Microsoft's repo
├── bitnet_reversed_1/         # Clean implementation
└── bitnet_reversed_2/         # Alternative implementation
```

## Papers

```
04_papers/
├── 2402.17764v1.pdf          # BitNet b1.58 paper
└── 2504.12285v2.pdf          # BitNet 2B4T paper
```

## Training Data

```
07_data/
└── train_tokens.npy           # 2.5B tokens (GPT-2 tokenizer)
```

## Trained Models

```
06_models/
└── bf16_trained/              # BF16 checkpoint (loss: 3.1354)
```

## Quick Commands

### View Documentation
```bash
# Main tutorial
cat 05_docs/TERNARY_LLM_TUTORIAL.md

# Quick reference
cat 05_docs/QUICK_REFERENCE.md

# Project status
cat 05_docs/PROJECT_STATUS.md
```

### Start Training
```bash
# FP8 (already complete)
cd 01_fp8_training
python train_fp8_optimized.py

# BitNet ternary (ready to train)
cd 02_bitnet_ternary
python train_bitnet_ternary.py
```

### Monitor Training
```bash
# GPU usage
watch -n 1 nvidia-smi

# Loss curve
ls outputs_*/loss_curve_live.png

# Checkpoints
ls outputs_*/checkpoint_step_*.pt
```

## Key Concepts Summary

| Concept | Description | Location |
|---------|-------------|----------|
| Ternary Quantization | Weights ∈ {-1, 0, +1} | Tutorial Ch. 3 |
| STE | Gradient flow through quantization | Tutorial Ch. 4 |
| BitLinear | Ternary linear layer | Tutorial Ch. 6.2 |
| ReLU² | Squared ReLU activation | Tutorial Ch. 5.5 |
| SubLayerNorm | Mean subtraction normalization | Tutorial Ch. 5.4 |
| GQA | Grouped Query Attention | Tutorial Ch. 9.1 |
| RoPE | Rotary Position Embeddings | Tutorial Ch. 9.2 |

## Troubleshooting

### Common Issues

| Issue | Solution | Doc |
|-------|----------|-----|
| Loss not decreasing | Increase LR to 3e-4 | Quick Ref |
| Exploding gradients | Use grad clipping | Tutorial Ch. 8.3 |
| Weights not ternary | Train longer | Tutorial Ch. 7.2 |
| TE not working | Rebuild for sm_120a | FP8 README |
| CUDA OOM | Reduce batch size | FP8 README |

## Support

- **Questions**: Check TERNARY_LLM_TUTORIAL.md
- **Quick lookup**: Use QUICK_REFERENCE.md
- **Status**: See PROJECT_STATUS.md
- **Code**: Check relevant README in each folder

---

**Start here**: [TERNARY_LLM_TUTORIAL.md](TERNARY_LLM_TUTORIAL.md) for complete learning
