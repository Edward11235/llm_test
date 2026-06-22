#!/usr/bin/env python3
"""
build_sft_data.py — Build SFT .pkl for leetcode_small.

SFT data: LeetCode-only, signature → body format.
Uses the same tokenizer with NL_ID=4 as the pretraining data.
"""
import re, os, sys, json, pickle, random

sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, NL_ID

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
OUT_FILE = os.path.join(OUT_DIR, 'sequences_sft_leecode.pkl')
os.makedirs(OUT_DIR, exist_ok=True)

tokenizer = LeetCodeTokenizer()
random.seed(42)

def strip_class_solution(code: str) -> str:
    """Extract standalone function from LeetCode class-wrapper solutions."""
    import re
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
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text)
    if not m:
        # Try without return type annotation
        m = re.match(r'def\s+(\w+)\(([^)]*)\)', sig_text)
    if not m:
        return code
    func_name = m.group(1)
    params = m.group(2)
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    # Remove self from parameters (class method → standalone function)
    params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
    params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
    return f'def {snake_name}({params_clean}):\n{body}'

def make_sft_pair(code: str) -> list:
    """
    Create SFT format: BOS + sig_tokens + EOS + body_tokens + EOS
    Teaches the model: given signature, generate body.
    Filters out code with 'self.' patterns that confuse standalone functions.
    """
    code = strip_class_solution(code)
    
    # Skip code with self.xxx patterns — these are class-internal references
    # that don't work in standalone functions
    if re.search(r'\bself\.', code):
        return None
    
    # Skip code that's too short after stripping
    if len(code) < 15:
        return None
    
    norm_code, _ = normalize_variables(code)
    lines = norm_code.strip().split('\n')
    if len(lines) < 2:
        return None
    sig = lines[0]
    body = '\n'.join(lines[1:])
    
    sig_ids = tokenizer.encode_ordinary(sig)
    body_ids = tokenizer.encode_ordinary(body)
    
    # Format: BOS sig NL body EOS
    sequence = [BOS_ID] + sig_ids + [NL_ID] + body_ids + [EOS_ID]
    
    if len(sequence) <= 1024 and len(sequence) >= 10:
        return sequence
    return None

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

# Create SFT pairs
sequences = []
for code in leetcode_codes:
    seq = make_sft_pair(code)
    if seq:
        sequences.append(seq)

print(f'  {len(sequences)} valid SFT sequences')

# Add augmented variants (shuffle VAR slots for robustness)
augmented = list(sequences)
for seq in sequences:
    for _ in range(9):  # 10x total (1 original + 9 aug)
        # Random VAR slot shift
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

print(f'  {len(augmented)} total after 3x augmentation')

# Save
with open(OUT_FILE, 'wb') as f:
    pickle.dump(augmented, f)

# Stats
total_tokens = sum(len(s) for s in augmented)
print(f'\nSaved: {OUT_FILE}')
print(f'Sequences: {len(augmented)}')
print(f'Total tokens: {total_tokens:,}')
print(f'Avg tokens/seq: {total_tokens // len(augmented)}')
print(f'Has NL_ID: {any(NL_ID in s for s in augmented)}')
