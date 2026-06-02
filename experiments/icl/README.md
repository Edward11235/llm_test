# ICL Emergence Research: Lowering the Threshold to 100M Parameters

## Research Claims

### Primary Claim (Publishable)

> **Data engineering (episode-structured training with Zipfian bursty distributions) lowers the in-context learning emergence threshold from ~10B parameters to ~100M parameters — a 100x reduction.**

Supporting evidence from Chan et al. (2022, NeurIPS) demonstrated in synthetic settings that data distributional properties — Zipfian task frequency, bursty temporal clustering, and multi-task episode formatting — are the mechanistic drivers of ICL emergence. We extend this finding to realistic language model pretraining by constructing a training mixture where 20-40% of tokens come from structured few-shot episodes.

### Secondary Claims

1. **ICL ability scales with episode ratio in training data.** Models trained with 0% episode data show near-chance ICL; at 20% episodes, weak ICL emerges; at 40%, strong ICL appears. Diminishing returns set in above 40%.

2. **The ICL emergence curve shifts left with structured data.** When measuring ICL accuracy vs. model size, the curve for episode-trained models is shifted left by ~10x compared to standard training — meaning a 100M episode-trained model matches a 1B+ standard-trained model.

3. **Large-batch training (enabled by 96GB VRAM) accelerates ICL saturation.** The higher token throughput from larger batches allows the model to see more ICL-inductive patterns per step, reducing the number of steps needed for ICL to emerge.

4. **ICL in small models is not just "task recognition" but involves genuine "task learning."** By testing on held-out tasks that share no surface form with training episodes, we distinguish between memorization of patterns and genuine in-context generalization.

---

## Experimental Design

### Independent Variables

| Variable | Levels | Description |
|----------|--------|-------------|
| Model scale | 50M, 100M, 200M, 400M params | 4 sizes spanning the sub-1B regime |
| Episode ratio | 0%, 20%, 40% | Fraction of training tokens from synthetic episodes |
| Batch size | Auto-scaled to GPU (16GB vs 96GB) | Larger batches = more tokens per step |

### Dependent Variables

| Metric | Description |
|--------|-------------|
| ICL Mean Accuracy | Average across 5 synthetic ICL tasks |
| Per-task Accuracy | Pattern copy, linear regression, few-shot classification, analogy, string reversal |
| Training loss | Cross-entropy loss trajectory |
| Token throughput | Tokens/second (benchmark for PRO6000 vs 5080) |

### Experimental Conditions

**12 primary conditions** (4 scales × 3 episode ratios) + replication runs = 15-20 total training runs.

| # | Condition | Scale | Episode Ratio | Expected ICL |
|---|-----------|-------|---------------|-------------|
| 1 | 50M baseline | 50M | 0% | Chance (~12.5%) |
| 2 | 50M + 20% episodes | 50M | 20% | 20-30% |
| 3 | 50M + 40% episodes | 50M | 40% | 30-45% |
| 4 | 100M baseline | 100M | 0% | Chance (~12.5%) |
| 5 | 100M + 20% episodes | 100M | 20% | 30-40% |
| 6 | 100M + 40% episodes | 100M | 40% | 45-60% |
| 7 | 200M baseline | 200M | 0% | 15-20% |
| 8 | 200M + 20% episodes | 200M | 20% | 40-55% |
| 9 | 200M + 40% episodes | 200M | 40% | 55-70% |
| 10 | 400M baseline | 400M | 0% | 20-30% |
| 11 | 400M + 20% episodes | 400M | 20% | 50-65% |
| 12 | 400M + 40% episodes | 400M | 40% | 65-80% |

### Predictions

**If data engineering drives ICL (our hypothesis):**
- Conditions 3, 6, 9, 12 show ICL significantly above chance
- Clear monotonic trend: more episodes → better ICL
- 100M + 40% episodes (condition 6) beats 400M baseline (condition 10)

**If scale alone drives ICL (null hypothesis):**
- ICL correlates only with model size, not episode ratio
- Conditions 1, 4, 7, 10 are indistinguishable from 2, 5, 8, 11 at same scale

**If it's an interaction (most likely):**
- Both scale AND episode ratio matter, with diminishing returns
- The interaction is multiplicative: data engineering is worth ~10x scale

---

## Model Architecture

We use a modern GPT-style decoder with:
- **RoPE** rotary position embeddings (no learned position embeddings)
- **Grouped-Query Attention** (GQA) with 4:1 Q:K/V ratio
- **ReLU²** activation (ReLU then square — smoother than GELU)
- **QK RMSNorm** for improved attention stability
- **Pre-LayerNorm** with RMSNorm (no layer norm bias)
- **Untied embeddings** (embedding and lm_head are separate matrices)
- **Muon + AdamW optimizer** (Muon for 2D weight matrices, AdamW for the rest)

Training uses:
- BF16 mixed precision throughout
- Gradient clipping at 1.0
- Cosine LR schedule with 40-step linear warmup
- Power Lines scaling law for batch size and learning rate
- Best-fit batching (zero padding waste, ~35% throughput gain)

---

## File Structure

```
08_icl_research/
├── README.md              ← This file — research claims + experimental design
├── train_icl.py           ← Main training script (auto-scales to GPU)
├── icl_data.py            ← Episode generator + ICL-inductive data pipeline
├── icl_eval.py            ← ICL evaluation benchmark suite
├── run.sh                 ← Batch experiment runner
├── configs/
│   ├── 50M_baseline.json  ← Example config: 50M standard baseline
│   ├── 50M_episode.json   ← Example config: 50M + 30% episodes
│   └── scaling_curve.json ← Multi-run config for scaling curve
├── models/                ← Trained models (one subdir per run)
│   └── <run_name>/
│       ├── model_final.pt ← Final model weights
│       └── metrics.json   ← Full training metrics + ICL eval results
├── checkpoints/           ← Intermediate checkpoints (if save_every > 0)
└── results/               ← Combined experiment results (from --run-experiments)
```

---

## Quick Start

### 1. Quick test (2 min, verifies everything works)

```bash
cd /path/to/08_icl_research
./run.sh test
```

### 2. Single experiment

```bash
# 100M model, 30% episode data
./run.sh single 100M 0.3 my_first_exp

# 50M baseline (no episodes)
./run.sh single 50M 0.0 baseline_50M
```

### 3. Episode ratio ablation

```bash
# Train 100M at all episode ratios
./run.sh ablation 100M
```

### 4. Full experiment matrix

```bash
# All 12 conditions (4 scales × 3 episode ratios)
./run.sh full
```

### 5. Evaluate a trained model

```bash
python3 icl_eval.py --model models/my_exp/model_final.pt --preset 100M --trials 100
```

### 6. Compare all models

```bash
./run.sh compare models/
# or
python3 icl_eval.py --model-dir models/ --compare
```

### 7. Generate report

```bash
./run.sh report
```

---

## GPU Scaling

The training script auto-detects GPU VRAM using `torch.cuda.get_device_properties()` and scales batch sizes accordingly:

| GPU | VRAM | Device Batch (100M) | Grad Accum | Eff Batch Tokens |
|-----|------|--------------------|------------|-----------------|
| RTX 5080 | 16 GB | ~16 | ~8 | ~262K |
| RTX PRO 6000 | 96 GB | ~96 | ~2 | ~524K |

On the PRO6000 (96GB), you can also:
- Train with **seq_len 4096** (longer context = more episodes per sequence)
- Train **2-3 models simultaneously** in parallel
- Disable gradient checkpointing (faster, uses more VRAM)
- Use **batch size 256+** for 50M models

To force a specific batch size (e.g., on PRO6000):

```bash
# Override auto-detection by editing compute_batch_params in train_icl.py
# Or just let it auto-detect — the 96GB will be used optimally
```

---

## Interpreting Results

### ICL Accuracy Bands

| ICL Mean Accuracy | Interpretation |
|------------------|----------------|
| < 15% | Near chance — no ICL |
| 15-30% | Weak ICL emerging |
| 30-50% | Moderate ICL |
| 50-70% | Strong ICL |
| 70%+ | Very strong ICL — publishable |

### What Counts as a Win

**Primary result**: 100M model with 40% episode data achieves ICL mean accuracy > 50%.
This beats GPT-2 (124M, standard training) and approaches GPT-3 (175B) levels on simple synthetic ICL tasks.

**Strong result**: 200M model with 40% episodes achieves ICL mean > 65%.
This matches or exceeds much larger models on synthetic benchmarks.

**Publishable framing**:
> "We demonstrate that deliberate data engineering — specifically, training on episode-structured data with Zipfian bursty properties — induces in-context learning at 100M parameters, a scale 100x smaller than previously thought necessary. This suggests that data distributional properties, not raw scale, are the primary driver of ICL emergence."

---

## References

1. Chan et al. (2022) "Data Distributional Properties Drive Emergent In-Context Learning in Transformers" — NeurIPS 2022
2. Wei et al. (2022) "Emergent Abilities of Large Language Models" — arXiv:2206.07682
3. Schaeffer et al. (2023) "Are Emergent Abilities of Large Language Models a Mirage?" — arXiv:2304.15004
4. Min et al. (2023) "What In-Context Learning 'Learns' In-Context" — arXiv:2302.14071

---

## Next Steps After Results

If results are positive (ICL mean > 50% at 100M):

1. **Scaling laws paper**: Train 50M→1B models with fixed episode ratio, measure ICL scaling exponent
2. **Ablation**: Which property (Zipfian, bursty, episode format) matters most?
3. **Natural tasks**: Evaluate on real NLP few-shot benchmarks (SST-2, AG News, etc.)
4. **Comparison**: Train same architecture on standard data at 1B+ to match ICL performance
5. **Theoretical analysis**: Why does episode data induce ICL? Computational-mechanistic analysis of attention patterns

If results are negative (no ICL improvement):

1. Check if synthetic episodes are too simple (model memorizes them, doesn't generalize)
2. Try harder episodes with more diverse patterns
3. Increase episode ratio to 60-80%
4. Use curriculum: start with simple 1-shot, progress to 5-shot with distractors
