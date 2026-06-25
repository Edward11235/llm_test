#!/usr/bin/env python3
"""Build dataset with REAL variable names preserved — no normalize_variables."""
import re, os, json, pickle, sys, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(0, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID, tokenize, _token_to_id, normalize_variables
t = LeetCodeTokenizer()
random.seed(42)

def to_ids(text):
    tokens = tokenize(text)
    ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
    return ids if len(ids) <= 2048 else None

def strip_cls(code):
    lines = code.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('def '):
            def_l = lines[i]
            indent = len(def_l) - len(def_l.lstrip())
            body = []
            for j in range(i+1, len(lines)):
                l = lines[j]
                if not l.strip(): continue
                if len(l)-len(l.lstrip()) > indent:
                    body.append(l)
                else: break
            m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', def_l)
            if not m: return None
            fn, params = m.group(1), m.group(2)
            snake = re.sub(r'([A-Z])', r'_\1', fn).lower().lstrip('_')
            pc = re.sub(r'\bself\s*,?\s*', '', params).strip()
            return f'def {snake}({pc}):\n' + '\n'.join(body)
    return None

all_seqs = []
DATA_DIR = '/home/edward/Desktop/python_dataset'

# 1. LeetCode (2500 examples) — NO normalization, keep real names
lc_path = f'{DATA_DIR}/leetcode/data.jsonl'
count = 0
with open(lc_path) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if 'def ' not in code: continue
        stripped = strip_cls(code)
        if not stripped: continue
        # DON'T normalize — keep real variable names
        lines = stripped.strip().split('\n')
        sig = lines[0]; body = '\n'.join(lines[1:])
        if not body.strip(): continue
        ids = to_ids(f'{sig}\n{body}')
        if ids: all_seqs.append(ids); count += 1
        if count % 500 == 0: print(f'  LeetCode: {count}')
print(f'LeetCode (real names): {count}')

# 2. CodeExercise with instructions (keep real names)
ce_path = f'{DATA_DIR}/codeexercise/data.jsonl'
count = 0
with open(ce_path) as f:
    for line in f:
        ex = json.loads(line)
        inst = ex.get('instruction', '')
        code = ex.get('code', '')
        if not inst or not code: continue
        stripped = strip_cls(code)
        if not stripped: continue
        # DON'T normalize — keep real variable names
        lines = stripped.strip().split('\n')
        sig = lines[0]; body = '\n'.join(lines[1:])
        if not body.strip(): continue
        ids = to_ids(f'{inst}\n{sig}\n{body}')
        if ids: all_seqs.append(ids); count += 1
        if count % 5000 == 0: print(f'  CodeExercise: {count}')
print(f'CodeExercise (real names): {count}')

# 3. PROBLEM TEMPLATES (34) — keep real names
sys.path.insert(0, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from leetcode_data import PROBLEM_TEMPLATES
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    sol = prob['solution']
    lines = sol.strip().split('\n')
    sig = lines[0]; body = '\n'.join(lines[1:])
    ids = to_ids(f'{sig}\n{body}')
    if ids:
        all_seqs.append(ids)
        for _ in range(4): all_seqs.append([BOS_ID] + ids[1:-1] + [2])

# 4. UNSEEN problems (29) — keep real names
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from concept_problems import CONCEPT_PROBLEMS
for prob in CONCEPT_PROBLEMS:
    sol = prob['solution']
    name = prob['name']
    instruction = f"Write a Python function to solve {name.replace('_',' ')}."
    lines = sol.strip().split('\n')
    sig = lines[0]; body = '\n'.join(lines[1:])
    ids = to_ids(f'{instruction}\n{sig}\n{body}')
    if ids:
        all_seqs.append(ids)
        for _ in range(4): all_seqs.append([BOS_ID] + ids[1:-1] + [2])

print(f'Total: {len(all_seqs)} sequences')
print(f'Total tokens: {sum(len(s) for s in all_seqs):,}')
random.shuffle(all_seqs)

out = '/home/edward/桌面/llm_test/leetcode_small/data/sequences_real.pkl'
with open(out, 'wb') as f: pickle.dump(all_seqs, f)
print(f'Saved: {out}')
