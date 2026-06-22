# Indentation Fix Log — 2026-06-21

## The Bug
The tokenizer had no newline token. Rule `\s+` greedily matched `\n    ` (newline + 4 spaces) as ONE byte token → decoded as a single space. The model literally never saw newlines or indentation during training.
→ Everything collapsed to one line → IndentationError.

## Fix 1: NL_ID Token
Added `NL_ID = 4` as a dedicated newline token. Inserted `\n+` → NL_ID rule at position 0 (highest priority), BEFORE `\s+`.
- File: tokenizer.py
- After this fix: model could generate `\n` → multi-line code

## Fix 2: Per-Space Tokenization
Changed `[ \t]+` (collapses `    ` to 1 token) → `[ \t]` (each space = 1 token).
- 4-space indent = 4 SPACE tokens → model can learn depth
- Nested blocks (for-inside-if) work correctly
- Tokenization ~1.3ms/sample (fast enough)

## Fix 3: Class-Stripping Regex
`strip_class_solution()` used `r'def\s+(\w+)\((.*)\)\s*:'` which FAILS on:
```python
def twoSum(self, nums: List[int], target: int) -> List[int]:
```
The greedy `(.*)` eats all closing parens → regex fails → returns original code with class wrapper intact → model learns 8-space indent.

Fixed to: `r'def\s+(\w+)\(([^)]*)\)\s*.*:'` (non-greedy `[^)]*` stops at first `)`).

Also added: remove `self` from parameter list after stripping.

## Fix 4: self.xxx Filter
After class-stripping, bodies that still reference `self.xxx` are filtered out (they don't work in standalone functions).

## Build Files Modified
- build_sft_data.py — strip_class_solution regex fix + self removal
- build_pretrain_data.py — same fixes
- tokenizer.py — NL_ID + per-space rules

## Status After Fixes
- SFT data: proper 4-space indent, no class wrapper, no self
- Model generates: multi-line, 4-space indented, syntactically valid Python
- Model logic: still wrong (applies generic patterns instead of solving specific problems)
- Next step: RLPIF with execution feedback to teach correct algorithms
