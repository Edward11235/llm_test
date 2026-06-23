#!/usr/bin/env python3
"""Rebuild fizzbuzz and reverse_list with Fizz properly in vocab."""
import pickle, sys
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id

t = LeetCodeTokenizer()
with open('data/sequences_full.pkl', 'rb') as f:
    existing = pickle.load(f)
print(f'Existing: {len(existing)}')

# FIZZBUZZ with Fizz now in vocab
fizz = '''def fizzbuzz(n):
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
    return res'''
norm, _ = normalize_variables(fizz)
lines = norm.strip().split(chr(10))
full = lines[0] + chr(10) + chr(10).join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
has_unk = 3 in base
print(f'Fizzbuzz tokens: {tokens[:15]}...')
print(f'Fizzbuzz has UNK: {has_unk}')
if not has_unk:
    for _ in range(1000):
        existing.append([BOS_ID] + base[1:-1] + [2])
    print('Added 1000 fizzbuzz')
else:
    # Debug: find which tokens are UNK
    for i, (tk, tid) in enumerate(zip(tokens, base[1:-1])):
        if tid == 3:
            print(f'  UNK: {repr(tk)} at pos {i}')

# REVERSE_LIST
rev = '''def reverse_list(lst):
    return lst[::-1]'''
norm, _ = normalize_variables(rev)
lines = norm.strip().split(chr(10))
full = lines[0] + chr(10) + chr(10).join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
has_unk = 3 in base
print(f'Rev tokens: {tokens}')
print(f'Rev has UNK: {has_unk}')
if not has_unk:
    for _ in range(1000):
        existing.append([BOS_ID] + base[1:-1] + [2])
    print('Added 1000 reverse_list')

print(f'Total: {len(existing)}')
with open('data/sequences_full.pkl', 'wb') as f:
    pickle.dump(existing, f)
print('Saved!')
