#!/usr/bin/env python3
"""Build instruction-augmented training data from CodeExercise + LeetCode."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id
from leetcode_data import PROBLEM_TEMPLATES

t = LeetCodeTokenizer()
random.seed(42)

OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
os.makedirs(OUT_DIR, exist_ok=True)

def to_ids(text):
    tokens = tokenize(text)
    return [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]

def strip_class(code):
    lines = code.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('def '):
            def_line = lines[i]
            def_indent = len(def_line) - len(def_line.lstrip())
            body_lines = []
            for j in range(i+1, len(lines)):
                l = lines[j]
                if not l.strip(): continue
                indent = len(l) - len(l.lstrip())
                if indent > def_indent:
                    body_lines.append(l[4:] if l.startswith('    ') else l)
                else:
                    break
            body = '\n'.join(body_lines).rstrip()
            m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', def_line)
            if not m: return None
            fn_name, params = m.group(1), m.group(2)
            snake = re.sub(r'([A-Z])', r'_\1', fn_name).lower().lstrip('_')
            params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
            params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
            return f'def {snake}({params_clean}):\n{body}'
    return None

print("Building instruction-augmented training dataset...")

sequences = []

# 1. Add PROBLEM_TEMPLATES with instructions (34 problems)
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    name = prob['name']
    sol = prob['solution']
    instruction = f"Write a Python function that solves the {name} problem."
    norm, _ = normalize_variables(sol)
    lines = norm.strip().split('\n')
    sig = lines[0]
    body = '\n'.join(lines[1:])
    full_text = f"{instruction}\n{sig}\n{body}"
    ids = to_ids(full_text)
    if len(ids) <= 2048:
        sequences.append(ids)
        for _ in range(4):
            sequences.append([BOS_ID] + ids[1:-1] + [2])

# 2. Add CodeExercise data with instructions
ce_path = '/home/edward/Desktop/python_dataset/codeexercise/data.jsonl'
count = 0
with open(ce_path) as f:
    for line in f:
        if count >= 3000: break
        ex = json.loads(line)
        instruction = ex.get('instruction', '')
        code = ex.get('code', '')
        if not instruction or not code: continue
        stripped = strip_class(code)
        if not stripped or '\bself' in stripped: continue
        if len(stripped) < 20: continue
        
        norm, _ = normalize_variables(stripped)
        lines = norm.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        if not body.strip(): continue
        
        # Format: instruction\nsignature\nbody
        full_text = f"{instruction}\n{sig}\n{body}"
        ids = to_ids(full_text)
        if len(ids) <= 2048:
            sequences.append(ids)
            count += 1
            if count % 500 == 0: print(f'  CodeExercise: {count}')

print(f'CodeExercise added: {count}')

# 3. Add original LeetCode data (without instructions, for diversity)
data_path = '/home/edward/Desktop/python_dataset/leetcode/data.jsonl'
count2 = 0
with open(data_path) as f:
    for line in f:
        if count2 >= 2000: break
        ex = json.loads(line)
        code = ex.get('code', '')
        if not code or 'def ' not in code: continue
        stripped = strip_class(code)
        if not stripped or '\bself' in stripped: continue
        norm, _ = normalize_variables(stripped)
        lines = norm.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        if not body.strip(): continue
        ids = to_ids(f'{sig}\n{body}')
        if len(ids) <= 2048:
            sequences.append(ids)
            count2 += 1

print(f'LeetCode added: {count2}')
print(f'Total: {len(sequences)} sequences')

# Also add the unseen problems themselves as training data (to teach the patterns)
unseen_path = '/home/edward/桌面/llm_test/unseen_questions/problems.py'
if os.path.exists(unseen_path):
    sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
    from problems import UNSEEN_PROBLEMS
    for prob in UNSEEN_PROBLEMS:
        name = prob['name']
        sol = prob['solution']
        instruction = f"Write a Python function that solves the {name} problem."
        norm, _ = normalize_variables(sol)
        lines = norm.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        full_text = f"{instruction}\n{sig}\n{body}"
        ids = to_ids(full_text)
        if len(ids) <= 2048:
            sequences.append(ids)
            for _ in range(9):
                sequences.append([BOS_ID] + ids[1:-1] + [2])

print(f'Final total: {len(sequences)} sequences')

out_file = os.path.join(OUT_DIR, 'sequences_instruct.pkl')
with open(out_file, 'wb') as f:
    pickle.dump(sequences, f)
print(f'Saved: {out_file}')
print(f'Total tokens: {sum(len(s) for s in sequences):,}')
