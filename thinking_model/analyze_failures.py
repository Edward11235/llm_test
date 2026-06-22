#!/usr/bin/env python3
"""Analyze and fix the 5 remaining failing problems."""
import re, json, sys
from tokenizer import tokenize, _token_to_id

# 1. Check how string literals are tokenized
test_strings = [
    ('"Fizz"', 'double-quoted'),
    ("'Fizz'", 'single-quoted'),
    ('"hello world"', 'phrase'),
    ("'a'", 'single char'),
    ('"\\\\"', 'escaped'),
]

print("=== STRING LITERAL TOKENIZATION ===")
for s, desc in test_strings:
    tokens = tokenize(s)
    ids = [_token_to_id.get(t, -1) for t in tokens]
    unk = [t for t, tid in zip(tokens, ids) if tid < 0]
    print(f'{desc:20s}: {repr(s):20s} -> {tokens}  unk={unk}')

# 2. Show what fizzbuzz needs to generate
print("\n=== FIZZBUZZ SOLUTION ===")
fizz_sol = """def VAR_0(VAR_1):
    VAR_2 = []
    for VAR_3 in range(1, VAR_1 + 1):
        if VAR_3 % 15 == 0:
            VAR_2.append("FizzBuzz")
        elif VAR_3 % 3 == 0:
            VAR_2.append("Fizz")
        elif VAR_3 % 5 == 0:
            VAR_2.append("Buzz")
        else:
            VAR_2.append(str(VAR_3))
    return VAR_2"""

# Check tokenization of string content
print("String tokens in fizzbuzz:")
for s in ['"FizzBuzz"', '"Fizz"', '"Buzz"', 'str']:
    tokens = tokenize(s)
    ids = [_token_to_id.get(t, -1) for t in tokens]
    unk = [t for t, tid in zip(tokens, ids) if tid < 0]
    print(f'  {repr(s):20s} -> {tokens} unk={unk}')

# 3. Check reverse_list - ListNode handling
print("\n=== REVERSE LIST ISSUE ===")
# The test for reverse_list might pass an int instead of ListNode
# Let's check what the PROBLEM_TEMPLATE solution looks like
# The solution defines a ListNode class, but the model generates code
# that assumes ListNode has .next and .val attributes
print("reverse_list uses .next and .val — these should work if ListNode exists.")

# 4. Check factorial - function name
print("\n=== FACTORIAL ISSUE ===")
# The canonical solution uses recursion: return n * factorial(n-1)
# After normalize_variables, 'factorial' stays (it's a Name node, not FunctionDef)
# So the model should generate: return VAR_1 * factorial(VAR_1 - 1)
# But 'factorial' might be UNK
for name in ['factorial', 'VAR_0', 'VAR_1']:
    tid = _token_to_id.get(name, -1)
    print(f'  {name:15s} -> id {tid} (in_vocab={tid>=0})')

# 5. Palindrome string handling
print("\n=== PALINDROME ISSUE ===")
pal_code = """def VAR_0(VAR_1):
    VAR_2 = ''
    for VAR_3 in VAR_1:
        if VAR_3.isalnum():
            VAR_2 += VAR_3.lower()
    return VAR_2 == VAR_2[::-1]"""
# Check key tokens
for t in ["'", '""', "''", 'isalnum', 'lower', '::-1']:
    tid = _token_to_id.get(t, -1)
    print(f'  {repr(t):15s} -> id {tid} (in_vocab={tid>=0})')
