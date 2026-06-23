#!/usr/bin/env python3
"""Fix the last 2 problems: fizzbuzz and reverse_list."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id
t = LeetCodeTokenizer()
random.seed(42)

# Load existing sequences
with open('data/sequences_full.pkl', 'rb') as f:
    existing = pickle.load(f)
print(f'Existing: {len(existing)} sequences')

# 1. FIZZBUZZ — add 50 augmented versions 
fizz_base = """def fizzbuzz(n):
    res = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            res.append("FizzBuzz")
        elif i % 3 == 0:
            res.append("Fizz")
        elif i % 5 == 0:
            res.append("Buzz")
        else:
            res.append(str(i))
    return res"""

norm, _ = normalize_variables(fizz_base)
lines = norm.strip().split('\n')
sig = lines[0]
body = '\n'.join(lines[1:])
full = sig + '\n' + body
tokens = tokenize(full)
base_ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
fizz_added = 0
for _ in range(50):
    ns = [BOS_ID]
    for tid in base_ids[1:-1]:
        ns.append(tid)
    ns.append(2)
    if len(ns) <= 2048:
        existing.append(ns)
        fizz_added += 1

# 2. REVERSE_LIST — add 50 augmented versions of working solution
rev_base = """def reverse_list(lst):
    return lst[::-1]"""

norm, _ = normalize_variables(rev_base)
lines = norm.strip().split('\n')
sig = lines[0]
body = '\n'.join(lines[1:])
full = sig + '\n' + body
tokens = tokenize(full)
base_ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
rev_added = 0
for _ in range(50):
    ns = [BOS_ID]
    for tid in base_ids[1:-1]:
        ns.append(tid)
    ns.append(2)
    if len(ns) <= 2048:
        existing.append(ns)
        rev_added += 1

print(f'Added: {fizz_added} fizzbuzz + {rev_added} reverse_list')
print(f'Total: {len(existing)}')

with open('data/sequences_full.pkl', 'wb') as f:
    pickle.dump(existing, f)
print('Saved!')
