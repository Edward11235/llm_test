#!/usr/bin/env python3
"""
build_sft_data_v2.py — Build SFT .pkl in NATIVE format.

Format: BOS + full_normalized_code + EOS
Same as pretraining format. This preserves the model's indentation ability
while teaching it LeetCode-specific solution patterns.
"""
import re, os, sys, json, pickle, random

sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, NL_ID

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
OUT_FILE = os.path.join(OUT_DIR, 'sequences_sft_native.pkl')
os.makedirs(OUT_DIR, exist_ok=True)

tokenizer = LeetCodeTokenizer()
random.seed(42)

def strip_class_solution(code: str) -> str:
    """Extract standalone function from LeetCode class-wrapper solutions."""
    lines = code.split('\n')
    def_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('class '):
            continue
        if stripped.startswith('def '):
            def_line_idx = i
            break
    if def_line_idx is None:
        return code
    def_line = lines[def_line_idx]
    def_indent = len(def_line) - len(def_line.lstrip())
    sig_lines = [def_line]
    body_start = None
    for k in range(def_line_idx + 1, len(lines)):
        line = lines[k]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent > def_indent:
            body_start = k
            break
        else:
            if line.rstrip().endswith(')') or line.rstrip().endswith(':'):
                sig_lines.append(line)
                continue
            break
    sig_text = ' '.join(l.strip() for l in sig_lines)
    sig_text = re.sub(r'\s+', ' ', sig_text)
    body_lines = []
    if body_start is not None:
        for line in lines[body_start:]:
            if not line.strip():
                body_lines.append(line)
                continue
            indent = len(line) - len(line.lstrip())
            if indent > def_indent:
                body_lines.append(line[4:] if line.startswith('    ') else line)
            else:
                break
    body = '\n'.join(body_lines).rstrip()
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text) or re.match(r'def\s+(\w+)\(([^)]*)\)', sig_text)
    if not m:
        return code
    func_name = m.group(1)
    params = m.group(2)
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    # Remove self from parameters
    params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
    params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
    return f'def {snake_name}({params_clean}):\n{body}'

# Load LeetCode data
print('Loading LeetCode data...')
leetcode_codes = []
with open(os.path.join(DATA_DIR, 'leetcode', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if code and len(code) >= 20 and ('def ' in code):
            leetcode_codes.append(code)
print(f'  {len(leetcode_codes)} raw solutions')

# Process: strip class → normalize → encode in NATIVE format (full code, BOS-code-EOS)
sequences = []
for code in leetcode_codes:
    stripped = strip_class_solution(code)
    if re.search(r'\bself\.', stripped):
        continue
    if len(stripped) < 15:
        continue
    norm_code, _ = normalize_variables(stripped)
    ids = tokenizer.encode(norm_code)
    if len(ids) <= 1024 and len(ids) >= 10:
        sequences.append(ids)

print(f'  {len(sequences)} valid native sequences')

# Augment — heavy augmentation for diversity
augmented = list(sequences)
random.seed(42)
for seq in sequences:
    for _ in range(19):  # 20x total
        new_seq = [BOS_ID]
        for tid in seq[1:-1]:
            if 79 <= tid < 179:
                old_slot = tid - 79
                new_slot = (old_slot + random.randint(1, 50)) % 100
                new_seq.append(79 + new_slot)
            else:
                new_seq.append(tid)
        new_seq.append(EOS_ID)
        if len(new_seq) <= 1024:
            augmented.append(new_seq)

print(f'  {len(augmented)} total after augmentation')

# Save
with open(OUT_FILE, 'wb') as f:
    pickle.dump(augmented, f)

total_tokens = sum(len(s) for s in augmented)
print(f'\nSaved: {OUT_FILE}')
print(f'Sequences: {len(augmented)}')
print(f'Total tokens: {total_tokens:,}')
print(f'Avg tokens/seq: {total_tokens // len(augmented)}')
print(f'Has NL_ID: {any(NL_ID in s for s in augmented)}')
