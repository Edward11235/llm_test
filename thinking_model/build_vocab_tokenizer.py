#!/usr/bin/env python3
"""Build word-level tokenizer from Python data frequency."""
import re, os, json, sys, pickle
from collections import Counter
from transformers import PreTrainedTokenizerFast

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
VOCAB_SIZE = 2048
os.makedirs(OUT_DIR, exist_ok=True)

print(f'Counting Python tokens from all data sources (vocab={VOCAB_SIZE})...')

# Use a simple tokenizer: split on non-word characters
def tokenize(text):
    # Split Python code into tokens: identifiers, numbers, operators, punctuation
    tokens = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+(?:\.[0-9]+)?|[^\s]', text)
    return tokens

counter = Counter()
file_count = 0

for source_name in ['leetcode', 'codeexercise', 'codeparrot', 'nemotron']:
    path = os.path.join(DATA_DIR, source_name, 'data.jsonl')
    if not os.path.exists(path):
        print(f'  Skipping {source_name} (not found)')
        continue
    with open(path) as f:
        for line in f:
            try:
                ex = json.loads(line)
                code = ex.get('code') or ex.get('instruction') or ''
                if code:
                    tokens = tokenize(code)
                    counter.update(tokens)
                    file_count += 1
            except:
                pass
    print(f'  {source_name}: processed')

print(f'\nProcessed {file_count} files, {len(counter)} unique tokens')

# Filter tokens that appear at least 2 times
freq_tokens = [(tok, cnt) for tok, cnt in counter.most_common(VOCAB_SIZE * 2) if cnt >= 2]
print(f'Tokens with freq>=2: {len(freq_tokens)}')

# Build vocabulary: special tokens + most frequent word tokens
special_tokens = ['<|pad|>', '<|s|>', '</s|>', '<|unk|>', '<|think|>', '</think|>']
# Add common Python tokens even if low frequency
add_always = ['enumerate', 'len', 'range', 'append', 'pop', 'set', 'dict', 'list',
              'max', 'min', 'sum', 'zip', 'map', 'filter', 'sorted', 'reversed',
              'items', 'keys', 'values', 'get', 'update', 'split', 'join',
              'strip', 'replace', 'find', 'count', 'index', 'insert', 'remove',
              'reverse', 'copy', 'clear', 'extend', 'True', 'False', 'None',
              'in', 'not', 'is', 'if', 'elif', 'else', 'for', 'while', 'break',
              'continue', 'return', 'def', 'class', 'try', 'except', 'finally',
              'raise', 'with', 'as', 'import', 'from', 'pass', 'del', 'global',
              'lambda', 'yield', 'and', 'or', 'self', 'VAR_0', 'VAR_1', 'VAR_2',
              'VAR_3', 'VAR_4', 'VAR_5', 'VAR_6', 'VAR_7', 'VAR_8', 'VAR_9',
              'comp', 'res', 'ans', 'cur', 'prev', 'temp', 'idx', 'cnt',
              'think', 'INPUT_ANALYSIS', 'LOGIC_UNITS', 'DRY_RUN', 'Unit',
              # Multi-char operators
              '==', '!=', '<=', '>=', '->', '//', '**', '<<', '>>',
              '+=', '-=', '*=', '/=', '%=', '|=', '^=', '&=', '::', '..',
              '//=', '**=', '<<=', '>>=',
              # Method call dot
              '.', '..',
              'two_sum', 'contains_duplicate', 'missing_number', 'max_subarray',
              'merge_sorted', 'remove_duplicates', 'plus_one', 'single_number',
              'move_zeroes', 'reverse_string', 'valid_palindrome', 'first_unique_char',
              'valid_anagram', 'str_str', 'length_of_last_word', 'longest_common_prefix',
              'majority_element', 'intersection_of_two_arrays', 'word_pattern',
              'two_sum_sorted', 'is_subsequence', 'fizzbuzz', 'power_of_three',
              'sqrt', 'count_primes', 'roman_to_int', 'climb_stairs', 'hamming_weight',
              'reverse_list', 'fibonacci', 'factorial', 'is_prime_fn', 'gcd_fn',
              'is_palindrome_number']

# Merge frequent tokens + always-add tokens
token_set = set()
for tok, _ in freq_tokens[:VOCAB_SIZE - len(special_tokens) - len(add_always)]:
    token_set.add(tok)
for tok in add_always:
    token_set.add(tok)

# Also add single chars that appear in Python
all_chars = list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_(){}[].,:;=+-*/%<>!&|^~@#\'\"\\') + ['\n', '\t', ' ']
for c in all_chars:
    token_set.add(c)

vocab_list = special_tokens + [t for t in sorted(token_set) if t not in special_tokens]
print(f'Final vocab size: {len(vocab_list)}')

# Build token-level mapping
token_to_id = {t: i for i, t in enumerate(vocab_list)}
id_to_token = {i: t for i, t in enumerate(vocab_list)}

# Create tokenizer class
import sys
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')

# Write the tokenizer to a pickled format
with open(os.path.join(OUT_DIR, 'vocab.pkl'), 'wb') as f:
    pickle.dump(vocab_list, f)

print(f'Saved vocab.pkl ({len(vocab_list)} tokens)')

# Test
test_code = 'def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        comp = target - num\n        if comp in seen:\n            return [seen[comp], i]\n        seen[num] = i\n    return []'
tokens = tokenize(test_code)
ids = [token_to_id.get(t, 3) for t in tokens]  # 3 = UNK
print(f'\nTest encode:')
print(f'  Code length: {len(test_code)} chars')
print(f'  Tokens: {len(tokens)}')
print(f'  unique tokens in code: {len(set(tokens))}')
unk = [t for t in tokens if t not in token_to_id]
print(f'  UNK tokens: {unk[:10]}...' if unk else '  All tokens in vocab!')

# Check important tokens
for word in ['enumerate', 'len', 'range', 'append', 'two_sum', 'nums', 'target', 'set']:
    print(f'  {word:15s} -> id {token_to_id.get(word, -1)} (in_vocab={word in token_to_id})')
