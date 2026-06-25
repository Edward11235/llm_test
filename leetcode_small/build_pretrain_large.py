#!/usr/bin/env python3
"""Build pretraining data from ALL Python sources."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID, tokenize, _token_to_id

t = LeetCodeTokenizer()
random.seed(42)
DATA_DIR = '/home/edward/Desktop/python_dataset'

def to_ids(text):
    tokens = tokenize(text)
    ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
    if len(ids) <= 2048: return ids
    return None

all_seqs = []
MAX_PER_SOURCE = 15000

# 1. CodeExercise (instruction + code)
ce_path = f'{DATA_DIR}/codeexercise/data.jsonl'
count = 0
with open(ce_path) as f:
    for line in f:
        if count >= MAX_PER_SOURCE: break
        ex = json.loads(line)
        text = ex.get('code', '')
        if len(text) < 30: continue
        ids = to_ids(text)
        if ids: all_seqs.append(ids); count += 1
print(f'CodeExercise: {count}')

# 2. Codeparrot
cp_path = f'{DATA_DIR}/codeparrot/data.jsonl'
count = 0
with open(cp_path) as f:
    for line in f:
        if count >= MAX_PER_SOURCE: break
        ex = json.loads(line)
        text = ex.get('code', '')
        if len(text) < 30: continue
        ids = to_ids(text)
        if ids: all_seqs.append(ids); count += 1
print(f'CodeParrot: {count}')

# 3. Nemotron
nm_path = f'{DATA_DIR}/nemotron/data.jsonl'
count = 0
with open(nm_path) as f:
    for line in f:
        if count >= MAX_PER_SOURCE: break
        ex = json.loads(line)
        text = ex.get('code', '')
        if len(text) < 30: continue
        ids = to_ids(text)
        if ids: all_seqs.append(ids); count += 1
print(f'Nemotron: {count}')

# 4. LeetCode
lc_path = f'{DATA_DIR}/leetcode/data.jsonl'
count = 0
with open(lc_path) as f:
    for line in f:
        if count >= MAX_PER_SOURCE: break
        ex = json.loads(line)
        text = ex.get('code', '')
        if len(text) < 30: continue
        ids = to_ids(text)
        if ids: all_seqs.append(ids); count += 1
print(f'LeetCode: {count}')

# 5. Problem templates + unseen (as instruction format)
sys.path.insert(0, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from leetcode_data import PROBLEM_TEMPLATES
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    sol = prob['solution']
    text = f"Write a function that {prob['name']}.\n{sol}"
    ids = to_ids(text)
    if ids: all_seqs.append(ids)

sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from problems import UNSEEN_PROBLEMS
for prob in UNSEEN_PROBLEMS:
    sol = prob['solution']
    text = f"Write a function that {prob['name']}.\n{sol}"
    ids = to_ids(text)
    if ids: all_seqs.append(ids)

print(f'Total: {len(all_seqs)} sequences')
print(f'Total tokens: {sum(len(s) for s in all_seqs):,}')

random.shuffle(all_seqs)
out_file = '/home/edward/桌面/llm_test/leetcode_small/data/sequences_pretrain.pkl'
with open(out_file, 'wb') as f:
    pickle.dump(all_seqs, f)
print(f'Saved: {out_file}')
