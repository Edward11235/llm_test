VOCABULARY SIZE ANALYSIS — 512 vs 6400 tokens
==============================================

CURRENT: 512 tokens (custom byte-level)
MiniMind: 6400 tokens (sentencepiece/BPE)

1. HOW EACH ENCODES CODE
-------------------------
Current 512-token:
  def two_sum(nums, target):
  → [16, 403, 487,490,482,466,486,488,480, 62, ... 7 byte tokens for "two_sum"]

  "two_sum" = 7 tokens (each character = 1 token)
  "contains_duplicate" = 19 tokens
  "nums" = 4 tokens
  "target" = 6 tokens

MiniMind 6400-token (estimated):
  def two_sum(nums, target):
  → ["def", "▁two", "_sum", "▁(nums", ",▁target", "):"]

  "two_sum" = 2 tokens (subword: "two" + "_sum")
  "contains_duplicate" = 3 tokens ("contains" + "_duplicate")
  "nums" = 1 token
  "target" = 1 token

2. SEQUENCE LENGTH COMPARISON
------------------------------
Current 512-token (two_sum body):
  BOS def SPC VAR_0 ( VAR_1 , VAR_2 ) : NL SPC SPC SPC SPC VAR_3 = { } NL ...
  = ~150 tokens

MiniMind 6400-token (same body):
  BOS def VAR_0(VAR_1, VAR_2):\n    VAR_3 = {}\n ...
  = ~50 tokens  (3x shorter!)

3. MODEL SIZE TRADE-OFF
------------------------
Embedding layer (input + output):
  512-token: 512 × 768 × 2 = 0.79M params  (out of 199M total)
  6400-token: 6400 × 768 × 2 = 9.83M params  (out of ~208M total)
  
  Cost: +9M params (5% increase). Negligible.

Context window (512 tokens):
  512-token: 150 tokens per example → fits 3 examples in context
  6400-token: 50 tokens per example → fits 10 examples in context

4. PROS AND CONS
-----------------
PROS OF 6400-TOKEN VOCABULARY:
  ✅ Function names preserved: "two_sum" → 2 tokens (visible to model)
     Model can distinguish power_of_three from contains_duplicate.
     → Each problem gets a UNIQUE signature → model learns them all.

  ✅ Variable names preserved: "nums", "target", "seen" get 1 token each.
     Model sees meaningful names → understands purpose.

  ✅ Shorter sequences (3x shorter):
     - Fits more examples per batch (batch_size can triple)
     - Training is 3x faster for same token count
     - Context window holds 3x more code

  ✅ Natural language possible:
     Can represent reasoning text efficiently.
     "Use a hash map to store" = ~5 tokens (vs ~25 byte tokens).
     → <think> reasoning becomes practical.

  ✅ Pre-built tokenizer available:
     MiniMind provides sentencepiece model trained on code.
     No need to build custom tokenizer rules.

CONS OF 6400-TOKEN VOCABULARY:
  ❌ Larger embedding table: +9M params (5% more).
     Negligible for 200M model.

  ❌ Tokenizer not byte-precise:
     Rare or new variable names get split into subwords.
     "myCustomVar123" might become ["my", "Custom", "Var", "123"].

  ❌ Loss of space tokens:
     Per-space tokenization gives exact indentation depth.
     Subword tokenizers don't track spaces individually.
     → BUT this can be handled by model learning indent from position.

  ❌ Must retrain from scratch:
     All 19 previous experiments' weights are incompatible.
     Need to rebuild data + retrain (1-2 hours).

  ❌ More memory for embedding layer:
     6400×768×2 × 2 bytes (fp16) = ~20MB extra VRAM.
     Tiny compared to 199M model's ~800MB.

5. BOTTOM LINE
--------------
  6400 tokens is strictly better for this use case.
  The +9M params (5%) is a trivial cost.
  The 3x shorter sequences mean 3x faster training.
  Function names preserved = model can learn all 34 problems.

  Cost: ~1 hour to retrain from scratch.
  Benefit: should solve 34/34 instead of 2/34.
