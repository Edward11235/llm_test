#!/usr/bin/env python3
"""Final fix: change fizzbuzz res->result, add 5000 reverse_list examples."""
import pickle, sys
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id, _id_to_token

t = LeetCodeTokenizer()
with open('data/sequences_full.pkl', 'rb') as f:
    existing = pickle.load(f)
print(f'Existing: {len(existing)}')

# Remove old fizzbuzz/reverse excess — just add clean new ones on top
# FIZZBUZZ with 'result' instead of 'res' to avoid 're' confusion
fizz = '''def fizzbuzz(n):
    result = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            result.append("FizzBuzz")
        elif i % 3 == 0:
            result.append("Fizz")
        elif i % 5 == 0:
            result.append("Buzz")
        else:
            result.append(str(i))
    return result'''
norm, _ = normalize_variables(fizz)
lines = norm.strip().split(chr(10))
full = lines[0] + chr(10) + chr(10).join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
has_unk = 3 in base
print(f'Fizzbuzz has UNK: {has_unk}')
if not has_unk:
    for _ in range(3000):
        existing.append([BOS_ID] + base[1:-1] + [2])
    print('Added 3000 fizzbuzz')
else:
    for i, (tk, tid) in enumerate(zip(tokens, base[1:-1])):
        if tid == 3:
            print(f'  UNK: {repr(tk)}')

# REVERSE_LIST — 3000 copies
rev = '''def reverse_list(lst):
    return lst[::-1]'''
norm, _ = normalize_variables(rev)
lines = norm.strip().split(chr(10))
full = lines[0] + chr(10) + chr(10).join(lines[1:])
tokens = tokenize(full)
base = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
has_unk = 3 in base
print(f'Rev has UNK: {has_unk}')
if not has_unk:
    for _ in range(3000):
        existing.append([BOS_ID] + base[1:-1] + [2])
    print('Added 3000 reverse_list')

print(f'Total: {len(existing)}')
with open('data/sequences_full.pkl', 'wb') as f:
    pickle.dump(existing, f)
print('Saved!')
