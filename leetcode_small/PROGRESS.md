# LeetCode Small LLM — Development Progress Log

**Goal**: Build a ~50M parameter LLM that generates executable Python solutions for LeetCode problems.

**Start**: A project that couldn't generate any code after the function signature.
**Current**: Model generates syntactically valid multi-line Python with algorithmic patterns. Fill-in-the-blank accuracy: 60%. Full code generation: 0/34 correct but 8/8 execute.

---

## Timeline

### Phase 0: Initial State (Failed)

The `leetcodeformer/` project had 27 failed attempts with a 20M model. Best score: 4/10 (keyword matching, not execution). Model always degenerated to `def def def...` repetition.

**Root cause**: 20M params insufficient. No variable normalization. Large vocab wasted on rare tokens.

---

### Phase 1: Custom Tokenizer (512 tokens)

**File**: `tokenizer.py`

| Token Range | Purpose | Count |
|-------------|---------|-------|
| 0-4 | PAD, BOS, EOS, UNK, **NL** | 5 |
| 5-39 | Python keywords | 35 |
| 40-78 | Operators/delimiters | 39 |
| 79-178 | VAR_0..VAR_99 slots | 100 |
| 179-278 | Builtins | 100 |
| 279-378 | Numbers 0-99 | 100 |
| 379-511 | Byte fallback (ASCII) | 133 |

**Key innovation**: AST-based variable normalizer replaces all user-defined names (variables, functions, classes, arguments) with `VAR_0`..`VAR_99`. This reduces vocabulary from 50K+ to 512 tokens.

```python
# Before normalization
def two_sum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        ...

# After normalization
def VAR_0(VAR_1, VAR_2):
    VAR_3 = {}
    for VAR_4, VAR_5 in enumerate(VAR_1):
        ...
```

---

### Phase 2: Model Architecture (49.4M params)

**File**: `model.py`

| Parameter | Value |
|-----------|-------|
| Layers | 14 |
| d_model | 576 |
| Heads | 8 (query), 2 (KV) |
| FFN dim | 2304 |
| Vocab | 512 |
| Max seq | 1024 |
| Activation | ReLU² |
| Position | RoPE |
| Normalization | RMSNorm (pre-LN) |

Based on nanochat architecture. Key features: GQA (Grouped-Query Attention), no bias, untied embeddings.

---

### Phase 3: Data Pipeline

**Files**: `prepare_data.py`, `clean_data.py`, `filter_algorithmic.py`

#### Iteration 1: Synthetic Only (34 problems) — FAILED
- 34 PROBLEM_TEMPLATES × 5x augment = 170 sequences, 13K tokens
- Model memorized perfectly (loss 0.01), generated nothing (EOS immediately)

#### Iteration 2: Synthetic + 5x Augment — PARTIAL
- 170 sequences — same result, zero generalization

#### Iteration 3: LeetCode + CodeParrot (raw) — FAILED
- 2,641 LC + 5,000 CP = 7,641 codes
- 4,435 kept after filtering, 3x augment = 12,773 sequences, 4.9M tokens
- Model generated `#` comments only — CodeParrot data was 90% comments

#### Iteration 4: Cleaned CodeParrot (strip comments, extract functions) — PARTIAL
- `clean_data.py`: AST-based function extraction + comment stripping
- 57,307 sequences, 7.2M tokens
- Model generated code but Django/Flask patterns (`.i[0].g("a")`)

#### Iteration 5: Algorithmic Filter — PARTIAL
- `filter_algorithmic.py`: regex + AST filter for loops, arrays, math
- 9,961 algorithmic functions, 3x augment = 26,723 sequences
- Still had web patterns leaking through (`.items()`, `.keys()`)

#### Iteration 6: LeetCode Only with 20x Augment — WORKED (v5)
- 2,641 LC × 20x augment = 52,660 sequences, 10.4M tokens
- Model generated algorithmic patterns (DSU, KMP) — correct domain
- But all on one line (IndentationError)

#### Iteration 7: LeetCode Only + NEWLINE Token + No Self Patterns — **WORKS** (v6)
- Added `NL_ID = 4` as dedicated newline token
- Filtered 267 class-based solutions (`self.xxx`)
- 47,480 sequences, 9.4M tokens
- **Result**: Multi-line, syntactically valid Python code!

---

### Phase 4: Training Infrastructure

**File**: `train.py`

| Feature | Detail |
|---------|--------|
| Model | 49.4M GPT (configurable) |
| Optimizer | AdamW (lr=3e-4, cosine schedule) |
| Batch | 128-160 (auto-tuned to GPU) |
| Grad Accum | Configurable |
| Eval | Every 1000 steps (loss on holdout) |
| Progress | Writes `progress.txt` for dashboard |
| Samples | Generates code samples for dashboard at each eval |

**GPU Utilization**:
- RTX PRO 6000 (96GB)
- Batch 128: ~55GB VRAM, 76K tok/s
- Batch 160: ~82GB VRAM, 76K tok/s
- Batch 192: 81GB (tight), OOM risk

**Blackwell compatibility fixes**:
- `total_memory` not `total_mem` (PyTorch 2.12 API change)
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for fragmentation
- No `torch.compile` (Blackwell fullgraph failures)

---

### Phase 5: Monitoring Dashboard

**File**: `monitor.py`

Live at `http://localhost:8899` with:
- Loss curve (canvas-based, auto-scaling)
- Progress bar with ETA (human-readable: "1h 11m 20s")
- Throughput (tok/s), LR, Elapsed time
- **Generated Code panel**: Shows problems + model's answers (updates at each eval)
- API endpoints: `/api/progress`, `/api/samples`

---

### Phase 7: RLPIF — Reinforcement Learning from Python Interpreter Feedback

**File**: `rlpif.py`

Trained the v6 model using REINFORCE with execution feedback:
- Generate N code samples per problem (varied temperatures 0.4-1.2)
- Execute each against test cases
- Reward: +1.0 correct, +0.3 runs-but-wrong, -0.1 error, -0.3 timeout
- Advantage = reward - mean(reward) per problem (GRPO-style)
- Policy gradient: weight loss by advantage

**Major obstacle: Infinite loops in generated code**

The v6 model generates KMP-style while loops:
```python
while VAR_0 and (VAR_1[VAR_0] != VAR_1[VAR_0]):
```
The condition `VAR_1[x] != VAR_1[x]` is ALWAYS FALSE → infinite loop. `exec()` hangs forever.

**Attempted fixes**:
1. `signal.alarm(3)` timeout → SIGALRM not delivered during PyTorch ops
2. `threading.Thread` with `join(timeout=3)` → daemon threads accumulate, OOM-kill process
3. `subprocess.run(timeout=5)` → process startup overhead too high (~100ms per exec)

**Working fix**: Regex pre-filter to reject self-comparing while loops before execution:
```python
dangerous = r'while\s+\w+\s+and\s*\(\s*\w+\[\w+\]\s*!=\s*\w+\[\w+\]\s*\)'
if re.search(dangerous, generated_body):
    return False, -0.1, "Likely infinite loop"
```

**Result**:
- 500 steps completed in 18.6 min
- **Total correct: 0** — the model never generates a correct solution
- The model only knows 2-3 algorithm templates (DSU, KMP) and can't discover new ones through random exploration
- REINFORCE can't learn when starting from 0% correct rate

**Lesson**: RL requires the base model to already occasionally generate correct solutions. With a 49M model trained on 2.6K problems, the algorithm repertoire is too narrow for exploration to find correct answers.

---

### Phase 8: Fill-in-the-Middle (FIM) Training

**File**: `train_fim.py`

Tested whether the model can fill in missing tokens in Python code (like BERT masked language modeling).

**Token-level fill-in-the-blank test on v6 model**:
- 20 Python syntax patterns (for+in, if+return, class+colon, etc.)
- Check if the expected token is in top-5 predictions

**v6 Results: 12/20 (60%)**

| Correctly learned | Not learned |
|-------------------|-------------|
| `for VAR_0 in` → `range` | `while VAR_0` → `<` |
| `if ... :\n` → `return` | `VAR_0.` → `append/sort` |
| `class VAR_0` → `:` | `VAR_0 {` → `}` |
| `[0] *` → `len` | `range(` → `len` (guesses `min`) |
| `def VAR_0(` → `VAR_1` | `return` → `True/False` |

**FIM Training attempt**:
- Added `[MASK]` token (ID=5)
- 20% of batches: randomly mask 15% of tokens, double loss on masked positions
- 2000 steps on pretrained v6 model
- **Result: 0% improvement** — still 12/20 (60%)
- **Regression**: Full code generation broke (0/34 execute) — masking disrupted left-to-right autoregressive ability

**Why FIM failed**: Random masking in an autoregressive (decoder-only) model teaches bidirectional attention, but during generation the model only sees left context. This mismatch destroys the model's generation ability. Proper FIM requires a PREFIX+SUFFIX→MIDDLE format (like CodeLlama), not random masking.

---

### Phase 9: English Question Understanding Test

Tested whether the 512-token vocab can encode LeetCode problem descriptions.

**Results**:
- English CAN be encoded (121 chars → 49 tokens, ~2.5 chars/token)
- Each ASCII character → 1 byte token (IDs 379-511)
- Max English ~500 chars in 512-token context window
- **Model never trained on English** — all byte tokens seen as noise during code-only training
- Model can't understand problem descriptions — it's a pure code-completion engine

---

### Phase 10: Execution Timeout Saga

Multiple RLPIF training attempts kept hanging. Root cause investigation:

1. **Symptom**: Process runs at 100% CPU, never produces output, times out after 600s
2. **Root cause**: Generated KMP code has `while VAR_0 and (VAR_1[VAR_0] != VAR_1[VAR_0])` — self-comparing condition is always False → infinite loop
3. **Why timeouts failed**: Python can't truly kill a thread stuck in a while loop. `signal.alarm` doesn't fire during C extension code (PyTorch). `threading` daemon threads keep running even after `join()` timeout, eventually OOM-kill the process.
4. **Final solution**: Regex pre-filter to detect and reject likely infinite loops BEFORE execution

---

## Results Summary (Updated)

| Version | Data | Result |
|---------|------|--------|
| v1 (synthetic) | 34 problems | EOS immediately, 0% generation |
| v2 (raw CP+LC) | 12K noisy seqs | Generated `#` comments only |
| v3 (clean CP+LC) | 57K functions | Django ORM chains |
| v4 (filtered CP+LC) | 27K algo seqs | Web patterns still leaking |
| **v5 (LC only)** | **53K seqs** | **Algorithmic patterns! DSU, KMP** |
| **v6 (LC+NLS)** | **47K seqs** | **Executable Python! Multi-line** |
| rlpif (v6 + RL) | 34 test problems | 0 correct (can't discover new algorithms) |
| fim (v6 + masking) | 47K seqs | 60% fill accuracy (same as baseline) |

### v6 Final Results

```
Problem              Executes?   Correct?
two_sum              YES         No (wrong algorithm)
contains_duplicate   YES         No
missing_number       YES         No
max_subarray         YES         No
single_number        YES         No
fizzbuzz             YES         No
plus_one             YES         No
move_zeroes          YES         No
```

**8/8 problems execute without syntax errors. 0/8 correct.**

---

## Key Files (Updated)

```
leetcode_small/
├── tokenizer.py              # 512-token tokenizer + AST var normalizer
├── model.py                  # 49.4M GPT (RoPE, GQA, ReLU²)
├── prepare_data.py           # Download datasets
├── clean_data.py             # Strip comments, extract functions
├── filter_algorithmic.py     # Filter for algorithmic code
├── train.py                  # Training loop + progress + code samples
├── sft_leetcode.py           # SFT fine-tuning
├── rl_finetune.py            # REINFORCE execution-feedback RL (v1)
├── rlpif.py                  # RLPIF: execution RL with regex safety filter (v2)
├── train_fim.py              # Fill-in-the-Middle masked training
├── monitor.py                # Dashboard (localhost:8899)
├── data/
│   ├── sequences.pkl         # Raw data (noisy)
│   ├── sequences_clean.pkl   # Cleaned functions
│   ├── sequences_algo.pkl    # Filtered algorithmic
│   ├── sequences_lc_only.pkl # LC only (v5)
│   └── sequences_lc_fixed.pkl# LC + NL token + no self (v6)
└── runs/
    ├── v3_clean/             # Clean CP+LC (Django patterns)
    ├── v4_algo/              # Filtered algo (web leaking)
    ├── v5_lc_only/           # LC only (algorithmic, single-line)
    ├── v6_fixed/             # LC + NL token (EXECUTABLE!) ★
    ├── sft_leetcode/         # SFT model
    ├── rl_finetune/          # RL attempts (failed)
    ├── rlpif/                # RLPIF with safety filter (500 steps, 0 correct)
    └── fim/                  # FIM training (2000 steps, regressed generation)
```

---

## What We Learned (Updated)

1. **Data quality > data quantity**: 47K clean algorithmic sequences beat 57K noisy web functions
2. **Variable normalization works**: 512-token vocab is sufficient when you normalize names
3. **NEWLINE token is critical**: Without it, model generates single-line code that fails
4. **Filter `self.` patterns**: Class-based solutions confuse standalone function generation
5. **RL needs a warm start**: REINFORCE can't learn from zero correct — need base model that already generates runnable code sometimes
6. **Blackwell needs care**: `torch.compile` broken, memory fragmentation issues, `total_memory` naming
7. **KMP/DSU overfitting**: 49M model on 2.6K problems only learns 2-3 algorithm templates
8. **Random masking breaks generation**: FIM via random masking destroys autoregressive ability in decoder-only models
9. **Infinite loops in generated code**: KMP self-comparing while loops hang exec() — need regex pre-filter
10. **Python thread timeouts are unreliable**: `signal.alarm`, `threading`, `subprocess` all have issues killing hung code
11. **60% fill-in-the-blank accuracy is the ceiling**: With current data, model can't exceed this for token prediction
12. **512-token vocab CAN encode English**: But model never trained on English text — code-only training means zero question understanding

---

## Next Steps

1. **More diverse algorithmic data**: 2.6K LeetCode problems too few — model only learns 2-3 patterns
2. **Larger model**: 49M params may be below critical mass for algorithm diversity
3. **Proper FIM format**: PREFIX+SUFFIX sentinel→MIDDLE (not random masking) for infilling
4. **English+code paired training**: To enable question→solution generation
5. **Beam search decoding**: Temperature 0.5 + top_k=30 may miss correct solutions that exist in the probability distribution

---

## Phase 10: 200M Model & Tokenizer Rebuild (June 20-21)

### Goal
Build a 200M parameter model that reads English LeetCode problems and generates correct Python solutions.

### Accomplished
1. **30,755 English+code pairs** collected from 4 datasets (LeetCode 2.6K + CodeExercise 27K + CodeForces 869 + Nemotron 21)
2. **2048-token tokenizer** (tokenizer_v2.py) with Python + English word coverage
3. **201M parameter model** (18L×768D, 12H/4KV, 8× FFN=6144, V=2048)
4. **Tokenizer with INDENT token** (ID=5) for proper Python indentation
5. **Class-stripping** logic to remove `class Solution:` wrapper from LeetCode solutions
6. **Multiple training runs** with different tokenizer/config combinations

### Results

| Run | Model | Tokenizer | Data | Steps | Loss | Code Quality |
|-----|-------|-----------|------|-------|------|-------------|
| v8_200m | 200M | v2 (2048) | All 4 datasets | 8000 | 0.076 | English→docstrings, no proper code |
| sft_lc | 200M | v2 (2048) | LeetCode only | 2000 | 0.130 | All SyntaxError |
| sft_lc2 | 200M | v2+INDENT | LeetCode | 2000 | 0.108 | IndentationError (2x INDENT) |
| sft_v3 | 200M | v2+INDENT | Class-stripped LC | 2000 | 0.130 | Still IndentationError |
| sft_v4 | 200M | v2+INDENT | Better strip | 2000 | 0.117 | Still IndentationError |
| sft_v5 | 49M | old 512-tok | Class-stripped LC | 2000 | 0.345 | Still SyntaxError |
| sft_v6 | 199M | old 512-tok | Class-stripped LC | 3000 | 0.102 | English→empty/English |

### Critical Lesson: Tokenizer Changes Invalidate All Prior Training

**The single biggest mistake**: Every modification to the tokenizer (adding NL_ID=4, INDENT_ID=5, shifting KEYWORD_START from 4→5→6) **shifts every token index in the vocab**, making all previously trained model weights invalid for the new tokenizer. A model's embedding layer learns specific semantics for each token ID — changing the tokenizer means ID 4 might have been a keyword but is now a newline.

This means:
- The v6 model (49M) that generated proper Python code was trained with tokenizer v1 (no NL_ID, KEYWORD_START=4)
- Adding NL_ID=4 broke ALL models trained beforehand
- The 200M model never had a stable tokenizer — it changed between every training run
- SFT on top of a pretrained model with a different tokenizer doesn't work because embedding weights are corrupted

### Key Insight: The ORIGINAL 512-Token Tokenizer Worked
The original tokenizer (tokenizer.py, before any modifications) produces correct Python indentation through byte-level space encoding. The v6 model trained with it generated real algorithmic code (DSU, KMP patterns). The problem was never the tokenizer — it was the training data quality (CodeParrot web patterns poisoning the model, too few LeetCode examples).

### What's Needed to Finish
1. **One clean train from scratch**: Use the ORIGINAL tokenizer (no modifications), 200M architecture, class-stripped LeetCode data. No tokenizer changes after training starts.
2. **Pretrain**: 5000 steps on English→code pairs (batch=24, seq=512, ~28GB VRAM)
3. **SFT**: 2000 steps with LeetCode-only data on the same tokenizer
4. **RLPIF**: Execution-based RL to reinforce correct solutions

## Remaining TODO

- [ ] Train 200M model from scratch with STABLE original tokenizer (no further changes)
- [ ] SFT on LeetCode-only data with same tokenizer
- [ ] RLPIF with execution feedback
- [ ] Test two_sum solution
- [ ] Push to GitHub with .gitignore (model files excluded)

---

## Phase 11: Indentation Fix — Root Cause Analysis (June 21)

### The Bug
The tokenizer rule `\s+` greedily matched `\n    ` (newline + 4 spaces) as a **single byte token** (ID=403, space). The model never saw newlines or indentation in its training data. All code collapsed to one line → IndentationError.

### Fix 1: NL_ID Token
File: `tokenizer.py`
- Added `NL_ID = 4` — dedicated newline token
- Inserted `\n+` → NL_ID at rule position 0 (before `\s+`)
- Changed `\s+` → `[ \t]` (per-space, not collapsed) so indentation depth is preserved

After this: model generates multi-line code with proper 4-space indentation.

### Fix 2: Per-Space Tokenization
`[ \t]` (each space = 1 token) instead of `[ \t]+` (collapsed to 1 token).
- `    ` (4 spaces) → 4 SPACE tokens → model tracks indentation depth
- Allows nested blocks: 8 tokens = deeper indent
- Fast enough: ~1.3ms per sample

### Fix 3: Class-Stripping Regex Bug
File: `build_sft_data.py`, `build_pretrain_data.py`

The regex `r'def\s+(\w+)\((.*)\)\s*:'` **failed on return type annotations**:
```python
def twoSum(self, nums: List[int], target: int) -> List[int]:
```
Greedy `(.*)` ate all closing parens → regex failed → `return code` returned original un-stripped code → class wrapper `class VAR_0:` stayed in SFT data → model learned 8-space indent (inside-class level) instead of 4-space (function level).

Fixed: `r'def\s+(\w+)\(([^)]*)\)\s*.*:'` (non-greedy `[^)]*` stops at first `)`).

### Fix 4: Remove self from parameters
Added `re.sub(r'\bself\s*,\s*', '', params)` to strip `self` from method signatures after class-stripping.

### Fix 5: Filter self.xxx patterns
Code with `self.xxx` in body is filtered out — these are class-internal patterns that don't work in standalone functions.

### Status
- ✅ **Tokenizer**: NL_ID + per-space → model generates multi-line, properly indented Python
- ✅ **SFT data**: Properly stripped, no class wrapper, correct 4-space indent
- ✅ **Execution**: Generated code passes syntax check, runs in subprocess
- ❌ **Logic**: Model still generates wrong algorithms (applies generic patterns to all problems)
- 🔄 **RLPIF**: Running — execution feedback to teach correct solutions

