# 50M Parameter LLM Training - SmolLM-Corpus

Train a 50M parameter language model from scratch on **SmolLM-Corpus** (Fineweb-Edu + Cosmopedia v2) using RTX 5080 with NF4 quantization.

## Why SmolLM-Corpus?

**High-Quality Educational Data:**
- **Fineweb-Edu**: Curated educational web pages
- **Cosmopedia v2**: Synthetic textbook-style content
- **Perfect for 50M models**: Builds strong logic and reasoning
- **Proven success**: Used to train SmolLM models

**Advantages over web scrapes:**
- ✅ Faster convergence (cleaner data)
- ✅ Better reasoning capabilities
- ✅ Smaller dataset needed (2-3B tokens)
- ✅ No noise filtering required

## Architecture (50M Parameters)

```
Type: GPT-2 style decoder-only transformer
Layers: 12
Hidden size: 768
Attention heads: 12
Intermediate size: 3072
Max sequence: 2048 tokens (longer for textbooks)
Vocabulary: 50,257 (GPT-2 tokenizer)
```

## Quick Start

### 1. Install Dependencies

```bash
pip3 install -r requirements.txt
```

### 2. Prepare SmolLM-Corpus Data

```bash
python3 prepare_data.py
```

This will:
- Stream SmolLM-Corpus from HuggingFace
- Tokenize 2.5B tokens (50% Fineweb-Edu + 50% Cosmopedia)
- Save to `data/train_tokens.npy`

**Time**: ~30 minutes (streaming, no full download)

### 3. Train Model

```bash
python3 train.py
```

**Training config:**
- Batch size: 16 (128 effective with accumulation)
- Learning rate: 6e-4 (higher for clean data)
- Steps: 50,000
- Time: ~8-12 hours on RTX 5080

### 4. Test Generation

```bash
python3 test_model.py
```

Interactive text generation with your trained model.

## Project Structure

```
50M_parameter_LLM_training/
├── data/
│   ├── cache/              # HuggingFace cache
│   └── train_tokens.npy    # Tokenized data
├── src/
│   ├── model.py            # GPT-2 + NF4
│   ├── tokenizer.py        # GPT-2 tokenizer
│   ├── dataset.py          # SmolLM-Corpus loader
│   ├── trainer.py          # Training loop
│   └── config.py           # Hyperparameters
├── checkpoints/            # Saved models
├── logs/                   # Training logs
├── prepare_data.py         # Data prep
├── train.py                # Train model
├── test_model.py           # Test generation
└── README.md               # This file
```

## Training Details

### NF4 Quantization

- All linear layers in 4-bit NormalFloat
- Embeddings in FP16 for stability
- Double quantization enabled
- ~8-10GB VRAM usage

### Memory Optimization

- Gradient checkpointing: Enabled
- Mixed precision: BF16 (RTX 5080 native)
- Gradient accumulation: 8 steps
- Streaming data loading

### Learning Rate Schedule

```
Warmup: 0 → 6e-4 (1000 steps)
Cosine annealing: 6e-4 → 6e-5 (50k steps)
```

## Dataset Details

### SmolLM-Corpus Composition

**Fineweb-Edu (50%):**
- Educational web pages
- High-quality, curated content
- Deduplicated

**Cosmopedia v2 (50%):**
- Synthetic textbooks
- Structured educational content
- Reasoning-focused

### Why This Mix Works

1. **Diversity**: Web + synthetic content
2. **Quality**: Both sources are curated
3. **Reasoning**: Textbook-style builds logic
4. **Efficiency**: 2-3B tokens sufficient for 50M model

## Monitoring

Training logs saved to `logs/` and Weights & Biases.

Enable wandb:
```python
# src/config.py
use_wandb = True
wandb_project = "50m-llm-smolm-corpus"
```

## Checkpoints

- Saved every 2500 steps to `checkpoints/`
- Best validation loss model saved
- Final model at 50k steps

## Expected Results

After training on 2.5B tokens of educational data:

**Performance:**
- Perplexity: ~20-30 (better than web scrapes)
- Quality: Strong reasoning and logic
- Speed: ~50-100 tokens/sec inference

**Why Better:**
- Educational data → cleaner gradients
- Textbook style → better reasoning
- Smaller dataset → faster training

## Customization

### Change Data Mix

Edit `src/config.py`:
```python
# Use only Fineweb-Edu
use_mixed_data = False

# Or adjust ratios
fineweb_ratio = 0.7  # 70% Fineweb, 30% Cosmopedia
```

### Adjust Model Size

```python
n_layer = 12     # Number of layers
n_embd = 768     # Hidden size
n_head = 12      # Attention heads
```

### Training Hyperparameters

```python
learning_rate = 6e-4
batch_size = 16
max_steps = 50000
```

## Comparison: SmolLM-Corpus vs Web Scrapes

| Metric | SmolLM-Corpus | SlimPajama/OpenWebText |
|--------|---------------|------------------------|
| Quality | Educational | Mixed |
| Tokens needed | 2-3B | 10B+ |
| Convergence | Fast | Slow |
| Reasoning | Strong | Weaker |
| Training time | 8-12h | 12-24h |
| Perplexity | ~20-30 | ~30-50 |

## Troubleshooting

### Out of Memory

Reduce batch size:
```python
batch_size = 8
gradient_checkpointing = True
```

### Slow Data Loading

- Check internet connection (streaming from HuggingFace)
- Use smaller token count for testing:
```python
max_tokens = 100_000_000  # 100M for testing
```

### Dataset Loading Issues

- Ensure `trust_remote_code=True` in dataset loader
- Check HuggingFace access (some datasets require login)

## References

- **SmolLM-Corpus**: https://huggingface.co/datasets/HuggingFaceTB/SmolLM-Corpus
- **Fineweb-Edu**: Educational web pages
- **Cosmopedia v2**: Synthetic textbooks
- **bitsandbytes**: https://github.com/TimDettmers/bitsandbytes

## License

MIT

---

**Key Insight**: Educational data from SmolLM-Corpus enables faster training and better reasoning in small models (50M parameters). Quality over quantity!