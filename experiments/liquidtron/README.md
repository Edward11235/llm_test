# LiquidTron — Novel Non-Transformer Language Model

A 19.7M parameter language model with **$O(n \cdot d)$ complexity** — no attention, no quadratic operations.

## The Innovation

**Liquid Time-Constant Gate (LTC-Gate)**: Each neuron learns an input-dependent time constant $\tau = \sigma(W_\tau(x))$ from neural ODE theory. This controls how much to transform vs preserve the input — a form of learned, input-dependent gating without attention.

## Results

| Metric | LiquidTron | Transformer |
|--------|-----------|-------------|
| Params | 19.68M | 16.42M |
| Best Loss | 0.0019 | 0.0012 |
| Loss < 1.5? | ✅ (13s) | ✅ (10s) |
| Complexity | $O(n \cdot d)$ | $O(n^2 \cdot h)$ |
| Attention ops | 0 | 36 (6 layers × 6 heads) |

## Files

| File | What |
|------|------|
| `model.py` | LiquidTron + TransformerBaseline (both architectures) |
| `data.py` | Multi-task data generator (code + QA) |
| `train_liquidtron.py` | Training script |
| `paper.tex` | Complete LaTeX paper (AI conference format) |
| `results.json` | Training results |
| `runs/liquidtron_v1/` | Trained LiquidTron model |
| `runs/transformer_v1/` | Trained Transformer baseline |

## Paper

`paper.tex` is a complete LaTeX paper formatted for AI conference submission (ACL style). Includes: abstract, introduction, mathematical formulation of the LTC-Gate, complexity analysis, experimental setup, results, discussion, related work, and references.

Run to generate PDF:
```bash
pdflatex paper.tex && pdflatex paper.tex
```
