# 50M Parameter LLM Training Plan - SmolLM-Corpus

## Overview
Train a 50M parameter language model from scratch using RTX 5080 (16GB VRAM) with NF4 quantization on SmolLM-Corpus (Fineweb-Edu + Cosmopedia v2).

## Dataset: SmolLM-Corpus

### Why SmolLM-Corpus?
- **Fineweb-Edu**: High-quality educational web pages
- **Cosmopedia v2**: Synthetic textbook-style content
- **Perfect for 50M model**: Educational data builds strong logic and reasoning
- **Proven quality**: Used to train SmolLM models successfully

### Data Specifications
- **Source**: HuggingFace `HuggingFaceTB/SmolLM-Corpus`
- **Target tokens**: 2-3B tokens (40-60x model size)
- **Quality**: Educational, structured, reasoning-focused
- **Advantage**: Faster convergence than web scrapes

## Hardware Specifications
- GPU: RTX 5080 (16GB VRAM)
- Optimization: NF4 (4-bit NormalFloat) quantization
- Expected training speed: ~3-4x faster than FP16

## Phase 1: Model Architecture

### 1.1 Architecture Specs (50M Parameters)
```
Type: GPT-2 style decoder-only transformer
Layers: 12
Hidden size: 768
Attention heads: 12
Intermediate size: 3072 (4x hidden)
Max sequence length: 2048 (longer for educational content)
Vocabulary: 50,257 (GPT-2 tokenizer)

Parameter breakdown:
- Embedding: 50,257 × 768 = 38.6M
- Transformer layers: 12 × ~0.9M = 10.8M
- Total: ~50M parameters
```

### 1.2 Why This Architecture?
- Proven GPT-2 design
- Optimal for educational content
- 2048 context length captures full textbook sections
- Efficient with NF4 quantization

## Phase 2: Training Configuration

### 2.1 NF4 Quantization Setup
- Use bitsandbytes 4-bit quantization
- Keep embeddings in FP16
- Quantize linear layers to NF4
- Double quantization enabled

### 2.2 Training Hyperparameters
```
Batch size: 16 per GPU
Gradient accumulation: 8 steps
Effective batch size: 128

Learning rate: 6e-4 (higher for educational data)
Warmup steps: 1000 (shorter, data is cleaner)
Max steps: 50,000 (faster convergence with quality data)
Weight decay: 0.1
Adam beta1: 0.9, beta2: 0.95

Sequence length: 2048 (longer for textbooks)
```

### 2.3 Learning Rate Schedule
- Cosine annealing with warmup
- Min LR: 6e-5 (10% of max)
- Warmup: 2% of total steps

### 2.4 Memory Optimization
- Gradient checkpointing: Enabled
- Mixed precision: BF16 (RTX 5080 native)
- NF4 quantization: All linear layers
- Expected VRAM: ~8-10GB

## Phase 3: Data Pipeline

### 3.1 SmolLM-Corpus Structure
```
HuggingFaceTB/SmolLM-Corpus contains:
├── fineweb-edu-dedup/     # Educational web pages
├── cosmopedia-v2/         # Synthetic textbooks
└── python-edu/            # Educational Python code (optional)
```

### 3.2 Data Strategy
- Use first 2-3B tokens from combined corpus
- Mix: 50% Fineweb-Edu + 50% Cosmopedia v2
- Tokenize with GPT-2 tokenizer
- No deduplication needed (already done)

### 3.3 Data Loading
- Streaming mode (no full download)
- On-the-fly tokenization
- Memory-efficient processing

## Phase 4: Implementation Stack

### 4.1 Core Libraries
```
torch>=2.1.0
bitsandbytes>=0.41.0
transformers>=4.36.0
datasets>=2.16.0
accelerate>=0.25.0
wandb>=0.16.0
tiktoken>=0.5.0
```

### 4.2 Training Framework
- Custom training loop for NF4 control
- HuggingFace Datasets for streaming
- Weights & Biases for tracking

## Phase 5: Training Pipeline

### 5.1 Project Structure
```
50M_parameter_LLM_training/
├── data/
│   └── cache/              # HuggingFace cache
├── src/
│   ├── model.py            # Model with NF4
│   ├── tokenizer.py        # GPT-2 tokenizer
│   ├── dataset.py          # SmolLM-Corpus loader
│   ├── trainer.py          # Training loop
│   └── config.py           # Hyperparameters
├── checkpoints/            # Model saves
├── logs/                   # Training logs
├── requirements.txt
└── train.py                # Main entry
```

### 5.2 Training Steps
1. Stream SmolLM-Corpus from HuggingFace
2. Tokenize on-the-fly
3. Initialize model with NF4
4. Train with gradient accumulation
5. Evaluate on held-out educational text
6. Save checkpoints every 2500 steps

## Phase 6: Evaluation

### 6.1 Metrics
- Perplexity on educational validation set
- Loss curves (training/validation)
- Downstream task evaluation (optional)

### 6.2 Checkpoints
- Save every 2500 steps
- Keep best 3 by validation loss
- Final model at 50k steps

## Phase 7: Timeline Estimate

With NF4 on RTX 5080 + SmolLM-Corpus:
- **Data preparation**: 30 min (streaming, no download)
- **Training time**: ~8-12 hours (faster convergence with quality data)
- **Total**: <1 day

## Phase 8: Expected Results

### Why SmolLM-Corpus is Better
- **Faster convergence**: Educational data is cleaner
- **Better logic**: Textbook-style reasoning
- **Lower perplexity**: Quality over quantity
- **Smaller dataset needed**: 2-3B tokens sufficient

### Expected Performance
- Model size: ~200MB (NF4 quantized)
- Perplexity: ~20-30 (better than web scrapes)
- Quality: Strong reasoning and logic
- Inference: ~50-100 tokens/sec on RTX 5080

## Phase 9: Advantages of This Approach

### vs. Web Scrapes (SlimPajama/OpenWebText)
✅ Higher quality educational content
✅ Faster convergence (cleaner data)
✅ Better reasoning capabilities
✅ Smaller dataset needed (2-3B vs 10B+)
✅ Proven success (SmolLM models)

### vs. Mixed Datasets
✅ Focused on education
✅ Consistent quality
✅ No noise filtering needed
✅ Better for small models (50M)

## Next Steps

1. Install dependencies
2. Stream SmolLM-Corpus from HuggingFace
3. Train model with NF4 quantization
4. Evaluate on educational benchmarks
5. Deploy for inference

---

**Key Insight**: Educational data from SmolLM-Corpus will help the 50M model build strong logic and reasoning much faster than noisy web scrapes. This is the optimal dataset for small model training.