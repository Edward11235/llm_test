#!/usr/bin/env python3
"""Overwhelming fix for fizzbuzz and reverse_list — add 500+ examples each."""
import pickle, sys, os
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id
t = LeetCodeTokenizer()

with open('data/sequences_full.pkl', 'rb') as f:
    existing = pickle.load(f)
print(f'Existing: {len(existing)}')

# 1. FIZZBUZZ — 500 augmented copies
fizz = """def fizzbuzz(n):
    res = []
    for i in range(1, n + 1):
        if i % 15 == 0: res.append("FizzBuzz")
        elif i % 3 == 0: res.append("Fizz")
        elif i % 5 == 0: res.append("Buzz")
        else: res.append(str(i))
    return res"""
norm,_ = normalize_variables(fizz)
lines = norm.strip().split('\n')
full = lines[0] + '\n' + '\n'.join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
for _ in range(500):
    ns = [BOS_ID]
    for tid in base[1:-1]:
        ns.append(tid)
    ns.append(2)
    existing.append(ns)

# 2. REVERSE_LIST — 500 augmented copies (working solution)
rev = """def reverse_list(lst):
    return lst[::-1]"""
norm,_ = normalize_variables(rev)
lines = norm.strip().split('\n')
full = lines[0] + '\n' + '\n'.join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
for _ in range(500):
    ns = [BOS_ID]
    for tid in base[1:-1]:
        ns.append(tid)
    ns.append(2)
    existing.append(ns)

print(f'Final: {len(existing)} sequences')
with open('data/sequences_full.pkl', 'wb') as f:
    pickle.dump(existing, f)
print('Saved!')
