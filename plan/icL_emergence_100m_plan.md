# Lowering the Emergence Threshold for In-Context Learning to 100M Parameters
## A Research Plan

### The Problem

Current evidence suggests that in-context learning (ICL) — the ability to learn tasks from examples in the prompt — only emerges at 10B+ parameters (GPT-3 scale). Your goal: **make a 100M model capable of ICL**.

### Key Papers to Study

**On Emergence Itself:**
1. **"Emergent Abilities of Large Language Models"** (Wei et al. 2022) — arXiv:2206.07682
   - The original paper that defined emergence. Claims certain abilities only appear at scale.
   
2. **"Are Emergent Abilities of Large Language Models a Mirage?"** (Schaeffer et al. 2023) — arXiv:2304.15004
   - **Critical paper**: Argues emergence is a measurement artifact of **discontinuous metrics**. 
   - Claims that with continuous metrics (like cross-entropy loss), performance improves smoothly with scale.
   - **Implication**: Your 100M model might already have nascent ICL ability — you just need the right training setup to amplify it.

3. **"What In-Context Learning 'Learns' In-Context: Disentangling Task Recognition and Task Learning"** (Min et al. 2023)
   - Shows ICL combines **task recognition** (matching prompt format to training data patterns) and **task learning** (novel computation).
   - Small models struggle with **task learning**, not task recognition.

**Data-Centric Approaches (Most Promising):**
4. **"Data Distributional Properties Drive Emergent In-Context Learning in Transformers"** (Chan et al. 2022) — NeurIPS
   - **Key finding**: ICL emerges when training data has:
     - **Zipfian distribution** (power-law, not uniform)
     - **High burstiness** (same concept appears in clusters)
     - **Multiple related tasks** intermixed
   - Synthetic experiments showed these properties enable ICL in smaller models.

5. **"In-Context Learning in Small Transformers: Towards Inducing Emergent Abilities"** — various recent works
   - **Finding**: Training on **structured multi-task data** where examples come in "episodes" (few-shot patterns) induces ICL even in models as small as 125M.

6. **"What Makes Good In-Context Examples for GPT-3?"** (Liu et al. 2022)
   - Relevance, diversity, and ordering of examples matters enormously.

**Training Strategy Approaches:**
7. **"Meta-Training with In-Context Learning Objectives"**
   - Explicitly train the model on few-shot episodes during pretraining.
   - Format: `[example 1, label 1, example 2, label 2, ..., query, ?]`
   - **Result**: Models as small as 350M show measurable ICL.

8. **"Unsupervised In-Context Learning by Asking Questions"**
   - Uses self-supervised objectives that mimic the ICL format.

**Architecture Approaches:**
9. **"Linear Transformers with Fast Weight Memories"**
   - Explicit memory mechanisms reduce need for scale.

10. **"Retentive Networks" (RetNet)** — Microsoft 2023
    - Alternative to attention that's better at long-range pattern matching.

11. **"Gated State Spaces" (Mamba, Griffin)** — Structured state space models
    - May have different scaling properties for ICL.

**Efficient Training:**
12. **"BitNet: Scaling 1-bit Transformers for Large Language Models"**
    - Your NVFP4/ternary approach fits here — more efficient training = more params within same budget.

13. **"EfficientLLM"** (xrxing) — The model you just tested
    - Uses inverse square root scaling + pruning-aware pretraining.
    - Achieves strong perplexity at 134M but DOES NOT show ICL.
    - **Contrast point**: good perplexity ≠ emergence.

---

### Hypotheses to Test

**H1: Data Composition Drives ICL More Than Scale**
Most of the compute in GPT-3 went to internet text, not ICL-inductive patterns. By deliberately constructing training data with the properties Chan et al. identified (Zipfian, bursty, multi-task episodes), we can induce ICL at 1/100th the scale.

**H2: Explicit Meta-Learning Objectives Boost ICL**
Add an auxiliary loss during pretraining that rewards correct few-shot prediction. This directly teaches the model the "pattern of patterns."

**H3: Different Architectures Have Different Emergence Thresholds**
State-space models (Mamba) or our own ternary model may have different (lower) thresholds for emergence due to their different representational geometry.

**H4: The Mirage is Real — We Just Need Better Metrics**
If Schaeffer et al. are right, ICL exists at 100M as continuous improvement, not a sharp phase change. We just need to measure with continuous metrics and train longer.

---

### Proposed Experiments (Priority Order)

#### Phase 1: Establish Baselines (Weeks 1-2)

| Experiment | Model | Data | Expected Time |
|-----------|-------|------|---------------|
| 1.1 | Nanochat d12 (286M) | Standard pretrain (baseline) | Already done |
| 1.2 | Nanochat d12 | Same data, test ICL on 5 tasks | Run eval |
| 1.3 | TinyStories + ICL test | 100M model | 1 day |

**ICL Test Suite** (implement first):
- **Synthetic**: Linear regression, pattern copying, sentiment reversal
- **Language**: Translation pairs, antonyms, analogies
- **Reasoning**: Simple math operations from examples

#### Phase 2: Data Engineering (Weeks 3-6)

**2.1: Construct ICL-Inductive Pretraining Data**
- Sample 500M tokens from ClimbMix (already have it)
- Reformulate into **episode format**: 20% of data is structured as few-shot examples
- Each episode: [ex1, lbl1, ex2, lbl2, ..., query, target]
- Tasks: synthetic patterns, word transformations, simple reasoning

**2.2: Zipfian Resampling**
- Over-sample rare patterns, under-sample common ones
- Add burstiness: cluster same-concept examples together

**2.3: Multi-Task Mixture**
- Mix 50% standard text + 30% episode data + 20% code/math

#### Phase 3: Training Modifications (Weeks 7-10)

**3.1: Multi-Task Pretraining with ICL Loss**
Modify the training objective:
```python
# Standard next-token prediction (80% weight)
standard_loss = ce(model(input), target)

# ICL auxiliary loss (20% weight)
# After each episode, predict the label token
icl_loss = ce(model(episode_prefix), label)
total_loss = 0.8 * standard_loss + 0.2 * icl_loss
```

**3.2: Curriculum Learning**
- Phase 1: Train on simple 1-shot episodes
- Phase 2: Train on 3-shot episodes  
- Phase 3: Train on 5-shot with distractors
- Phase 4: Mix with natural text

**3.3: Temperature Scheduling**
- Train with high temperature first (diverse patterns)
- Anneal to low temperature (sharpen attention to ICL patterns)

#### Phase 4: Architecture Exploration (Weeks 11-14)

**4.1: NVFP4/Ternary Architecture**
- Build 100M ternary model (your original goal)
- Train with ICL-inductive data from Phase 2
- Compare ICL emergence vs BF16 baseline

**4.2: Explicit Memory Layer**
- Add a small cross-attention layer that can represent "current task" state
- Like a learned in-context vector that persists across examples

**4.3: Mamba SSM Baseline**
- Train a 100M Mamba model with same data
- Compare emergence curves

#### Phase 5: Scaling Laws Study (Weeks 15-16)

Train models at 50M, 100M, 200M, 500M on the ICL-inductive data:
- Measure ICL performance as function of scale
- **Key question**: Does the "emergence curve" shift left compared to standard training?
- If yes: you've empirically demonstrated that **data matters more than scale**

---

### Concrete Next Steps (This Week)

**Step 1:** Run ICL evaluation on your existing d12 checkpoint to get a baseline:
```bash
# Use nanochat's eval suite with ICL-style tasks
python -m scripts.base_eval --model-tag d12 --eval core
```
Your d12 scored CORE=0.1340 — this is your baseline.

**Step 2:** Implement the ICL test suite:
- Download the eval_bundle (already in `~/.cache/nanochat/eval_bundle/`)
- Study the format in `core.yaml` — it's already an ICL benchmark!
- Add synthetic tasks (linear regression, pattern matching)

**Step 3:** Build the ICL-inductive data pipeline:
- Modify `nanochat/dataloader.py` to support episode-style data mixing
- Start with 10% episode data, evaluate weekly

**Step 4:** Train a 100M model on mixed data:
```bash
python -m scripts.base_train \
    --depth=6 \  # ~74M params
    --device-batch-size=32 \
    --window-pattern=L \
    --num-iterations=10000
```

**Step 5:** Compare ICL scores weekly.

---

### What Success Looks Like

Success is **not** making a 100M model that chats like ChatGPT. That won't happen. Success is:

| Metric | Baseline (d12, 286M) | Target (100M with ICL training) |
|--------|----------------------|----------------------------------|
| CORE score | 0.134 | **>0.20** |
| Synthetic ICL (linear regression) | chance | **>70%** |
| Few-shot translation (Fr→En) | 0% | **>30%** |
| Pattern completion (ABCD→E) | chance | **>60%** |

If you can beat GPT-2's CORE score (0.256) at **1/16th the parameter count** — that's a publishable result.

---

### Budget (RTX 5080, 16GB VRAM)

| Phase | Compute | Wall Time |
|-------|---------|-----------|
| Phase 1 (baselines) | 5 runs × 2 hr | 2 days |
| Phase 2 (data) | CPU only | 3 days |
| Phase 3 (training) | 15 runs × 4 hr | 1 week |
| Phase 4 (arch) | 10 runs × 6 hr | 1 week |
| Phase 5 (scaling) | 8 runs × 8 hr | 1 week |

**Total**: ~3-4 weeks of training on RTX 5080

---

### Key Insight

The field has been scaling up because it's easier than data engineering. Your research question is: **can we put the "intelligence" back in the data instead of the model size?** 

The Wei et al. (2022) emergence paper looked at models up to 540B. The Schaeffer et al. (2023) rebuttal showed emergence disappears with continuous metrics. Your experiment bridges these: **can deliberate data design shift the emergence curve left by 50x?**

This is a legitimate, publishable research direction.
