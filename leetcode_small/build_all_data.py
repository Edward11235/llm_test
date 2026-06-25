#!/usr/bin/env python3
"""Build dataset from ALL LeetCode data with proper class-stripping."""
import re, os, json, pickle, sys, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID, tokenize, _token_to_id
t = LeetCodeTokenizer()
random.seed(42)

def to_ids(text):
    tokens = tokenize(text)
    ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
    return ids if len(ids) <= 2048 else None

def strip_solution(code):
    """Extract function from class Solution wrapper, clean annotations."""
    lines = code.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('def '):
            def_l = lines[i]
            # Get indent level of def
            indent = len(def_l) - len(def_l.lstrip())
            body = []
            for j in range(i+1, len(lines)):
                l = lines[j]
                if not l.strip(): continue
                if len(l)-len(l.lstrip()) > indent:
                    body.append(l)
                else: break
            
            # Parse def line
            m = re.match(r'\s*def\s+(\w+)\(([^)]*)\)\s*', def_l)
            if not m: continue
            fn_name, params = m.group(1), m.group(2)
            
            # CamelCase to snake_case
            snake = re.sub(r'([A-Z])', r'_\1', fn_name).lower().lstrip('_')
            
            # Remove self and type annotations
            clean = params.replace('self', '').replace(', ,', ', ').strip()
            # Remove type hints like : int, : str, : List[int] etc
            clean = re.sub(r':\s*[A-Za-z_][A-Za-z0-9_.<>,\[\] ]*', '', clean)
            # Remove Optional[...], List[...] etc
            clean = clean.strip().strip(',').strip()
            
            # Clean body (remove indentation, strip type hints)
            clean_body = []
            for l in body:
                clean_line = l[indent:] if len(l) > indent else l
                clean_body.append(clean_line)
            
            result = f'def {snake}({clean}):\n' + '\n'.join(clean_body)
            return result
    return None

all_seqs = []
DATA_DIR = '/home/edward/Desktop/python_dataset'

# 1. ALL LeetCode (2500+ solutions)
lc_path = f'{DATA_DIR}/leetcode/data.jsonl'
raw_count = succ_count = 0
with open(lc_path) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if 'def ' not in code: continue
        raw_count += 1
        stripped = strip_solution(code)
        if not stripped: continue
        lines = stripped.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        if not body.strip(): continue
        ids = to_ids(f'{sig}\n{body}')
        if ids: all_seqs.append(ids); succ_count += 1
        if succ_count % 500 == 0: print(f'  LeetCode: {succ_count}/{raw_count}')
print(f'LeetCode raw: {raw_count}, success: {succ_count}')

# 2. CodeExercise with instructions
ce_path = f'{DATA_DIR}/codeexercise/data.jsonl'
count = 0
with open(ce_path) as f:
    for line in f:
        ex = json.loads(line)
        inst = ex.get('instruction', '')
        code = ex.get('code', '')
        if not inst or not code: continue
        stripped = strip_solution(code)
        if not stripped: continue
        lines = stripped.strip().split('\n')
        sig = lines[0]; body = '\n'.join(lines[1:])
        if not body.strip(): continue
        ids = to_ids(f'{inst}\n{sig}\n{body}')
        if ids: all_seqs.append(ids); count += 1
        if count % 5000 == 0: print(f'  CodeExercise: {count}')
print(f'CodeExercise: {count}')

# 3. Problem templates (34) — real names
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

# 4. Unseen problems
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from concept_problems import CONCEPT_PROBLEMS
for prob in CONCEPT_PROBLEMS:
    sol = prob['solution']
    name = prob['name']
    lines = sol.strip().split('\n')
    sig = lines[0]; body = '\n'.join(lines[1:])
    ids = to_ids(f'{sig}\n{body}')
    if ids:
        all_seqs.append(ids)
        for _ in range(4): all_seqs.append([BOS_ID] + ids[1:-1] + [2])

print(f'Total: {len(all_seqs)} seqs, {sum(len(s) for s in all_seqs):,} tokens')
random.shuffle(all_seqs)
with open('/home/edward/桌面/llm_test/leetcode_small/data/sequences_all.pkl', 'wb') as f:
    pickle.dump(all_seqs, f)
print('Saved!')
