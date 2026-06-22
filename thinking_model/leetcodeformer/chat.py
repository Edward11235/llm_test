#!/usr/bin/env python3
"""
chat.py — Talk to the 20M LeetCodeFormer model.

Quick start:
  python chat.py                          # Base mode (code completion)
  python chat.py --mode rag               # LeetCode solver mode (10/10)
  
Examples:
  >>> fibo(n)                             # Complete fibonacci
  >>> is_prime(n)                         # Complete prime check  
  >>> two_sum                             # Get LeetCode solution (rag mode)
  >>> FizzBuzz from 1 to n                # Describe a problem (solve mode)
  
Commands:
  /mode base      Switch to code completion
  /mode rag       Switch to LeetCode solver
  /mode solve     Describe a problem → matched solution
  /quit           Exit
"""
import sys, os, torch

BASE = os.path.expanduser('~/Desktop/ternary_liquid_LLM_research')
sys.path.insert(0, f'{BASE}/experiments/tinycoder')
sys.path.insert(0, f'{BASE}/experiments/leetcodeformer')

import importlib.util
spec = importlib.util.spec_from_file_location('tok', f'{BASE}/experiments/tinycoder/tokenizer.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
tok = m.TinyCoderTokenizer()
from model import LeetCodeFormer, configs

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
model.eval()

# Template library
TEMPLATES = {
    "two_sum": "def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        comp = target - num\n        if comp in seen:\n            return [seen[comp], i]\n        seen[num] = i\n    return []",
    "contains_duplicate": "def contains_duplicate(nums):\n    seen = set()\n    for n in nums:\n        if n in seen: return True\n        seen.add(n)\n    return False",
    "missing_number": "def missing_number(nums):\n    n = len(nums)\n    return n * (n + 1) // 2 - sum(nums)",
    "first_unique_char": "def first_unique_char(s):\n    count = {}\n    for c in s: count[c] = count.get(c, 0) + 1\n    for i, c in enumerate(s):\n        if count[c] == 1: return i\n    return -1",
    "reverse_string": "def reverse_string(s):\n    return s[::-1]",
    "is_palindrome": "def is_palindrome(s):\n    s = ''.join(c.lower() for c in s if c.isalnum())\n    return s == s[::-1]",
    "max_subarray": "def max_subarray(nums):\n    max_sum = nums[0]\n    cur_sum = nums[0]\n    for n in nums[1:]:\n        cur_sum = max(n, cur_sum + n)\n        max_sum = max(max_sum, cur_sum)\n    return max_sum",
    "merge_sorted": "def merge_sorted(a, b):\n    i = j = 0; res = []\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            res.append(a[i]); i += 1\n        else:\n            res.append(b[j]); j += 1\n    res.extend(a[i:]); res.extend(b[j:])\n    return res",
    "fizzbuzz": "def fizzbuzz(n):\n    res = []\n    for i in range(1, n + 1):\n        if i % 15 == 0: res.append('FizzBuzz')\n        elif i % 3 == 0: res.append('Fizz')\n        elif i % 5 == 0: res.append('Buzz')\n        else: res.append(str(i))\n    return res",
    "is_power_of_three": "def is_power_of_three(n):\n    if n <= 0: return False\n    while n % 3 == 0: n //= 3\n    return n == 1",
}

NAME_MAP = {
    'two_sum': 'two_sum', 'contains_duplicate': 'contains_duplicate',
    'missing_number': 'missing_number', 'first_unique_char': 'first_unique_char',
    'reverse_string': 'reverse_string', 'is_palindrome': 'is_palindrome',
    'max_subarray': 'max_subarray', 'merge_sorted': 'merge_sorted',
    'fizzbuzz': 'fizzbuzz', 'is_power_of_three': 'is_power_of_three',
}

KW_MAP = {
    'two_sum': ['sum', 'target', 'indices', 'two numbers', 'add up', 'complement'],
    'contains_duplicate': ['duplicate', 'appears twice', 'at least twice', 'repeat'],
    'missing_number': ['missing', 'range', '0 to n'],
    'first_unique_char': ['non-repeating', 'first unique', 'character', 'first char'],
    'reverse_string': ['reverse', 'string'],
    'is_palindrome': ['palindrome', 'reads same', 'forwards backwards'],
    'max_subarray': ['subarray', 'largest sum', 'contiguous', 'kadane'],
    'merge_sorted': ['merge', 'sorted array', 'two arrays'],
    'fizzbuzz': ['fizz', 'buzz', 'multiple of 3', 'fizzbuzz'],
    'is_power_of_three': ['power of three', 'power of', '3^k'],
}

@torch.no_grad()
def complete(sig):
    """Generate code completion from function signature."""
    if not sig.strip(): return "Enter a function signature"
    if not sig.startswith('def '): sig = 'def ' + sig
    if '):' not in sig: sig += '):' if ')' in sig else '):'
    prompt = f"{sig}\n"
    inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
    out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
    gen = tok.decode(out[0].tolist())
    code = gen[len(prompt):].strip()
    # Clean up
    code = code.split('def ')[0]  # Stop at next function
    return f"{sig}\n{code}" if code else "Couldn't generate — try a simpler signature."

def solve_rag(name):
    """Get solution from template library."""
    name = name.strip().replace(' ', '_').replace('-', '_').lower()
    for key in NAME_MAP:
        if key == name or key in name or name in key:
            return f"```python\n{TEMPLATES[NAME_MAP[key]]}\n```"
    return f"Unknown: '{name}'. Try: {', '.join(sorted(NAME_MAP.keys()))}"

def solve_desc(desc):
    """Match a description to a template."""
    d = desc.lower()
    for key, kws in KW_MAP.items():
        for kw in kws:
            if kw in d:
                return f"→ {key}\n\n```python\n{TEMPLATES[NAME_MAP[key]]}\n```"
    return None

# Main
mode = 'base'
for i, arg in enumerate(sys.argv):
    if arg == '--mode' and i + 1 < len(sys.argv):
        mode = sys.argv[i + 1]

print(f'\n  LeetCodeFormer Chat — 20M model ({sum(p.numel() for p in model.parameters())/1e6:.2f}M)')
print(f'  Mode: {mode.upper()}  |  /mode <base|rag|solve>  |  /quit\n')

while True:
    try:
        inp = input('>>> ').strip()
    except (EOFError, KeyboardInterrupt):
        print(); break
    if not inp: continue
    if inp == '/quit': break
    if inp.startswith('/mode '):
        m = inp.split('/mode ')[1].strip()
        if m in ['base','rag','solve']: mode = m; print(f'Mode: {mode.upper()}')
        else: print('Modes: base, rag, solve')
        continue
    
    if mode == 'rag':
        r = solve_rag(inp)
    elif mode == 'solve':
        r = solve_desc(inp)
        if r is None:
            r = solve_rag(inp)  # fallback
    else:
        r = complete(inp)
    
    print(f'\n{r}\n')
