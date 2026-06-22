#!/usr/bin/env python3
"""Build a custom BPE tokenizer from our Python data sources."""
import re, os, json, sys, pickle
from collections import Counter
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
VOCAB_SIZE = 2048  # User's suggestion: 1024 or 2048
os.makedirs(OUT_DIR, exist_ok=True)

print(f'Building Python-specific vocab (size={VOCAB_SIZE})...')

# 1. Collect all text from all data sources
all_text = []
sources = []

# LeetCode
with open(os.path.join(DATA_DIR, 'leetcode', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if code: sources.append(('leetcode', code))
print(f'LeetCode: {len(sources)} samples')

# CodeExercise
with open(os.path.join(DATA_DIR, 'codeexercise', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        inst = ex.get('instruction', '')
        if code: sources.append(('codeexercise', code))
        if inst: sources.append(('codeexercise', inst))
print(f'+CodeExercise: {len(sources)} total')

# CodeParrot
with open(os.path.join(DATA_DIR, 'codeparrot', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if code: sources.append(('codeparrot', code))
print(f'+CodeParrot: {len(sources)} total')

# Nemotron
with open(os.path.join(DATA_DIR, 'nemotron', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if code: sources.append(('nemotron', code))
print(f'+Nemotron: {len(sources)} total')

# 2. Extract word-level tokens using regex
print('\nCounting word frequencies...')
counter = Counter()
# Regex for Python identifiers, keywords, operators, numbers, strings
token_pattern = re.compile(r"""
    [a-zA-Z_][a-zA-Z0-9_]*  |  # identifiers/keywords
    \d+(?:\.\d+)?(?:[eE][+-]?\d+)? |  # numbers
    [+\-*/%=<>!&|^~@]       |  # operators
    [(){}\[\].,:;]           |  # delimiters
    '[^']*'                  |  # single-quoted strings
    "[^"]*"                  |  # double-quoted strings
    """
)
for source, code in sources:
    tokens = token_pattern.findall(code)
    counter.update(tokens)

# 3. Filter: remove frequency-1 tokens
freq_tokens = [(tok, cnt) for tok, cnt in counter.most_common(VOCAB_SIZE * 2) if cnt > 1]
print(f'Tokens with freq>1: {len(freq_tokens)}')

# 4. Build vocabulary: special tokens + most frequent words
special_tokens = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', 
                  '<|pad|>', '<|unk|>', '<|think|>', '</think|>']
word_tokens = [tok for tok, _ in freq_tokens[:VOCAB_SIZE - len(special_tokens)]]
vocab = special_tokens + word_tokens
print(f'Final vocab size: {len(vocab)}')

# 5. Build tokenizer
tokenizer = Tokenizer(models.BPE(unk_token='<|unk|>'))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=len(vocab),
    special_tokens=special_tokens,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True,
)

# Train from iterator on our actual code
def text_iterator():
    for _, code in sources:
        yield code
        yield ' '  # separator

tokenizer.train_from_iterator(text_iterator(), trainer=trainer)

# Save
tok_path = os.path.join(OUT_DIR, 'tokenizer_custom.json')
tokenizer.save(tok_path)
print(f'\nSaved tokenizer to {tok_path}')

# 6. Test it
test_code = 'def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        comp = target - num\n        if comp in seen:\n            return [seen[comp], i]\n        seen[num] = i\n    return []'
ids = tokenizer.encode(test_code).ids
print(f'\nTest encode:')
print(f'  Code length: {len(test_code)} chars')
print(f'  Tokens: {len(ids)}')
print(f'  two_sum tokens: {tokenizer.encode("two_sum").tokens}')
print(f'  enumerate tokens: {tokenizer.encode("enumerate").tokens}')
print(f'  len tokens: {tokenizer.encode("len").tokens}')
print(f'  set tokens: {tokenizer.encode("set").tokens}')
print(f'  append tokens: {tokenizer.encode("append").tokens}')

# Show frequency of top Python builtins
builtins_check = ['enumerate', 'len', 'range', 'append', 'pop', 'set', 'dict', 
                  'list', 'max', 'min', 'sum', 'zip', 'map', 'filter', 'sorted',
                  'reversed', 'enumerate', 'items', 'keys', 'values']
print('\nPython builtin frequencies:')
for b in builtins_check:
    cnt = counter.get(b, 0)
    in_vocab = b in tokenizer.get_vocab()
    print(f'  {b:15s}: freq={cnt:6d}, in_vocab={in_vocab}')

# Also save the counter for reference
with open(os.path.join(OUT_DIR, 'word_freq.pkl'), 'wb') as f:
    pickle.dump(counter, f)
print(f'\nWord frequencies saved.')
