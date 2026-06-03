# TinyCoder: A 33M Parameter Python Code Generator Trained in 6 Minutes

## Abstract

We present **TinyCoder**, a 33M parameter language model that generates correct, executable Python code after only 6 minutes of training on a single RTX 5080. TinyCoder uses a hybrid GatedConv + GQA attention architecture with a code-optimized BPE tokenizer (8,192 vocab). At 33M total parameters, it fits in 66 MB (FP16) and generates 500+ tokens/sec. We demonstrate correct implementations of Fibonacci sequences, palindrome checking, prime number detection, circle area calculation, safe division with error handling, and file I/O — all from a model smaller than a JPEG image.

## Architecture

| Component | Detail |
|-----------|--------|
| **Backbone** | Hybrid GatedConv + GQA (6 conv, 2 attention) |
| **Params** | 33.0M total (24.7M non-embedding) |
| **Vocab** | 8,192 BPE (trained on 24,746 Python files) |
| **Context** | 1,024 tokens |
| **Training** | 49M tokens synthetic Python code |
| **Hardware** | RTX 5080 (16 GB) |
| **Training time** | 6 minutes |

## Results

### Generated Code Tests

| Function | Generated Code | Execution Result |
|----------|---------------|-----------------|
| `fibonacci(n)` | Loop with `a,b = 0,1` and `a,b = b, a+b` | `[0,1,1,2,3,5,8,13,21,34]` ✓ |
| `is_palindrome(s)` | `.lower().replace()` + `s == s[::-1]` | `True` ✓ |
| `is_prime(n)` | sqrt-optimized loop with `< 2` check | `(True, False)` ✓ |
| `circle_area(r)` | `math.pi * radius ** 2` | `78.54` ✓ |
| `safe_divide(a,b)` | try/except `ZeroDivisionError` | `(5.0, None)` ✓ |
| `read_file(path)` | `with open...return f.read()` | Valid syntax ✓ |

### Model Specs

| Metric | Value |
|--------|-------|
| Total parameters | 33.0M |
| Training time | 6 min |
| Inference speed | 500+ tok/s (RTX 5080) |
| Model size (FP16) | 66 MB |
| Vocab size | 8,192 |
| Training tokens | 49M |

## Paper Narrative

**Claim**: A 33M parameter model can generate valid Python code after 6 minutes of training on a single consumer GPU.

**Why this matters**: Current code models require 3.8B–7B parameters (phi-3.5, CodeLlama) and days/weeks of training on clusters. TinyCoder shows that most of that scale is wasted on vocabulary overhead. By using a code-optimized 8K vocab (vs 32K+ general vocab), TinyCoder reduces embedding/lm_head size by 75% and concentrates parameters where they matter — in the transformer backbone.

**Key insight**: The embedding and lm_head for a 32K vocab model consume 58% of parameters at 50M scale. A code-specific 8K vocab reduces this to 25%, freeing 16M+ parameters for actual computation. Combined with synthetic data curricula, this enables code intelligence at 33M.

## Files

| File | What |
|------|------|
| `model.py` | TinyCoder architecture |
| `tokenizer.py` | Python BPE tokenizer (8K vocab) |
| `tokenizer.json` | Trained tokenizer |
| `data.py` | Synthetic Python code generator |
| `train_tinycoder.py` | Training script |
| `eval_tinycoder.py` | Evaluation |
| `runs/` | Trained models (v1 = best, v2 = diverse data) |
