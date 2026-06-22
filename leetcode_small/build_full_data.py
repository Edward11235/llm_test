#!/usr/bin/env python3
"""Build SFT data from all LeetCode solutions + templates, with custom vocab."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id
from leetcode_data import PROBLEM_TEMPLATES

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_FILE = '/home/edward/桌面/llm_test/leetcode_small/data/sequences_full.pkl'
t = LeetCodeTokenizer()
random.seed(42)

def strip_class(code):
    """Strip class wrapper, return standalone function."""
    lines = code.split('\n')
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('class '): continue
        if stripped.startswith('def '):
            def_indent = len(line) - len(line.lstrip())
            sig_lines = [line]
            body_start = None
            for k in range(i+1, len(lines)):
                l = lines[k]
                if not l.strip(): continue
                indent = len(l) - len(l.lstrip())
                if indent > def_indent: body_start = k; break
                else:
                    if l.rstrip().endswith(')') or l.rstrip().endswith(':'):
                        sig_lines.append(l); continue
                    break
            sig_text = ' '.join(l.strip() for l in sig_lines)
            sig_text = re.sub(r'\s+', ' ', sig_text)
            body_lines = []
            if body_start is not None:
                for l in lines[body_start:]:
                    if not l.strip(): body_lines.append(l); continue
                    indent = len(l) - len(l.lstrip())
                    if indent > def_indent:
                        body_lines.append(l[4:] if l.startswith('    ') else l)
                    else: break
            body = '\n'.join(body_lines).rstrip()
            m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text)
            if not m: return code
            fn_name, params = m.group(1), m.group(2)
            snake = re.sub(r'([A-Z])', r'_\1', fn_name).lower().lstrip('_')
            params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
            params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
            return f'def {snake}({params_clean}):\n{body}'
    return code

print('Building full SFT dataset...')

# 1. From problem templates (34 canonical)
sequences = []
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    sol = prob['solution']
    norm, _ = normalize_variables(sol)
    lines = norm.strip().split('\n')
    sig = lines[0]
    body = '\n'.join(lines[1:])
    full = sig + '\n' + body
    tokens = tokenize(full)
    ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
    if len(ids) <= 2048:
        sequences.append(ids)
print(f'  Templates: {len(sequences)}')

# 2. From full leetcode data.jsonl
data_path = os.path.join(DATA_DIR, 'leetcode', 'data.jsonl')
added = 0
with open(data_path) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if not code or 'def ' not in code: continue
        stripped = strip_class(code)
        if re.search(r'\bself\.', stripped): continue
        try:
            norm, _ = normalize_variables(stripped)
            lines = norm.strip().split('\n')
            sig = lines[0]
            body = '\n'.join(lines[1:])
            if not body.strip(): continue
            full = sig + '\n' + body
            tokens = tokenize(full)
            ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
            if len(ids) <= 2048:
                sequences.append(ids)
                added += 1
        except:
            pass
print(f'  + Data.jsonl: {added} = {len(sequences)} total')

# 3. Augment 5x
aug = list(sequences)
for seq in sequences:
    for _ in range(4):
        ns = [BOS_ID]
        for tid in seq[1:-1]:
            ns.append(tid)
        ns.append(2)
        if len(ns) <= 2048:
            aug.append(ns)

with open(OUT_FILE, 'wb') as f:
    pickle.dump(aug, f)
print(f'\nSaved: {len(aug)} sequences ({len(sequences)} unique)')
total_tokens = sum(len(s) for s in aug)
print(f'Total tokens: {total_tokens:,}')
print(f'Avg tokens/seq: {total_tokens // len(aug)}')
