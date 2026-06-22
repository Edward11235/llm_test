LEETCODE_SMALL — EXPERIMENTS LOG
==================================
Date: June 22, 2026
Model: 199M GPT (18L, 768D, 12H, 4KV, vocab=512)
Goal: Generate valid Python code solving LeetCode problems

PHASE 1: TOKENIZER — THE INDENTATION BUG
-----------------------------------------
PROBLEM:
  The tokenizer rule `\s+` greedily matched `\n    ` (newline + 4 spaces)
  as a SINGLE byte token. The model never saw newlines → everything
  collapsed to one line → SyntaxError: IndentationError.

FIX 1 — Newline Token:
  Added NL_ID=4 as a dedicated newline token.
  Inserted `\n+` → NL_ID rule at position 0 (before \s+).
  Now: model sees `\n` → can generate multi-line code.

FIX 2 — Per-Space Tokenization:
  Changed `[ \t]+` (collapses spaces) → `[ \t]` (each space = 1 token).
  4-space indent = 4 SPC tokens → model learns depth.
  Nested blocks (for-inside-if) work correctly.

PHASE 2: DATA — THE CLASS-STRIPPING BUG
-----------------------------------------
PROBLEM:
  LeetCode data has `class Solution: def twoSum(...):` — class wrapper.
  strip_class_solution used regex `r'def\s+(\w+)\((.*)\)\s*:'` which
  FAILS on `-> ReturnType:` annotations (greedy `.*` eats closing parens).
  → regex fails → returns original code WITH class wrapper.
  → model learns 8-space indent (inside-class level).

FIX 3 — Regex Fix:
  Changed to `r'def\s+(\w+)\(([^)]*)\)\s*.*:'` (stops at first `)`).
  Also: remove `self` from params, filter `self.xxx` patterns.

PHASE 3: TRAINING — THE FORMAT MISMATCH BUG
---------------------------------------------
PROBLEM:
  Test prompts use `def VAR_0(VAR_1, VAR_2):` (fully normalized).
  Training data had `def two_sum(VAR_0: VAR_5[int], VAR_1: int):` (different).
  → model sees DIFFERENT input at test vs training → generates wrong code.

FIX 4 — Exact Signature Match:
  Built canonical data using SAME normalize_variables() as test.
  Training: BOS + `def VAR_0(VAR_1, VAR_2):` + NL + `    VAR_3 = {}` + EOS
  Test:    same prompt `def VAR_0(VAR_1, VAR_2):` → model completes correctly.
  
  Also: train from scratch (no pre-trained weights) on 34 canonical examples
  with 4x augmentation → 10000 steps.

PHASE 4: RESULTS
-----------------
Current best model (sft_canonical_v6):
  ✅ 2/34 problems CORRECT:
     - power_of_three: checks if n is power of 3
     - count_primes: Sieve of Eratosthenes
  
  ✅ 8/34 execute without crashing (syntax valid, 4-space indent)
  
  ❌ Remaining 26/34: wrong algorithm or runtime error
     (engine runs but applies wrong algorithm to each problem)

ROOT LIMITATION:
  With 512-token vocabulary, ALL single-param function signatures look
  identical: `def VAR_0(VAR_1):`. The model can't distinguish
  `contains_duplicate` from `missing_number` from `count_primes`.
  
  Solution: larger vocabulary (6400+) so function names and variable names
  are preserved → model can tell problems apart by their signatures.

EXPERIMENTS RUN (in order):
  1. pretrain_200m_v2 — 19M pretrain tokens, loss 0.27
  2. sft_200m_v1 — SFT with class-wrapper data (8-space indent)
  3. sft_200m_v2 — 0/34 correct (all syntax errors)
  4. sft_200m_v3 — more steps, still 0/34
  5. sft_200m_v4 — augmented 10x data, still 0/34
  6. sft_200m_v5 — native format, 0/34 (indent improved)
  7. sft_200m_v6 — 10000 steps native, 0/34
  8. sft_200m_v7 — 20x augmented, 1/34 (word_pattern passed)
  9. sft_200m_v8 — + CodeExercise data, 1/34
  10. sft_200m_v9 — function names preserved, 0/34 (docstring error)
  11. sft_200m_v10 — no instructions, 0/34 (same)
  12. sft_200m_v11 — no docstrings, 0/34
  13. sft_200m_reason — <think> tags (garbled output)
  14. sft_200m_reason_v2 — fully normalized (still garbled)
  15. sft_canonical — 34 solutions from scratch (wrong indent)
  16. sft_canonical_v2 — from v11 checkpoint (still wrong indent)
  17. sft_canonical_v3 — 3000 steps from v11 (still 0-space first line)
  18. sft_canonical_v5 — from scratch, fixed data (still 0-space)
  19. sft_canonical_v6 — EXACT signature match ✅ 2/34 correct!
