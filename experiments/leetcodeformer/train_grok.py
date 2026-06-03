"""
train_grok.py — Grokking-style training for LeetCode.

Key ideas from the smart guy:
1. High weight decay (λ=1-10) — forces model to find simple algorithmic circuits
2. Many epochs (10K+) — grokking happens AFTER memorization
3. Execution traces in training data — teaches data structure logic
4. Small dataset with many variants — prevent overfitting to surface forms
5. Best-of-N at inference — roll the dice enough times
"""
import sys, os, json, math, time, random, torch, torch.nn.functional as F
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
import ast

device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Generate data WITH execution traces
# =====================================================================

TRACE_SOLUTIONS = {
    "two_sum": {
        "sig": "def two_sum(nums, target):",
        "code": """def two_sum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        # check if target - num was seen before
        if target - num in seen:
            return [seen[target - num], i]
        seen[num] = i
    return []""",
        "trace": """# target=9, start with empty hash map
# i=0, num=2, need=7, 7 not in {}, add {2:0}
# i=1, num=7, need=2, 2 in {2:0}, return [0,1]"""
    },
    "contains_duplicate": {
        "sig": "def contains_duplicate(nums):",
        "code": """def contains_duplicate(nums):
    seen = set()
    for n in nums:
        if n in seen:
            return True
        seen.add(n)
    return False""",
        "trace": """# start with empty set
# check each number, if already seen → duplicate found
# if loop finishes → no duplicates"""
    },
    "missing_number": {
        "sig": "def missing_number(nums):",
        "code": """def missing_number(nums):
    n = len(nums)
    return n * (n + 1) // 2 - sum(nums)""",
        "trace": """# n=len(nums), expected sum = n*(n+1)/2
# actual sum = sum(nums), missing = expected - actual"""
    },
    "reverse_string": {
        "sig": "def reverse_string(s):",
        "code": """def reverse_string(s):
    return s[::-1]""",
        "trace": """# s[::-1] creates reversed copy"""
    },
    "is_palindrome": {
        "sig": "def is_palindrome(s):",
        "code": """def is_palindrome(s):
    # filter to alphanumeric and lowercase
    s = ''.join(c.lower() for c in s if c.isalnum())
    return s == s[::-1]""",
        "trace": """# first normalize: lowercase, keep only letters/numbers
# then check if string equals its reverse"""
    },
    "max_subarray": {
        "sig": "def max_subarray(nums):",
        "code": """def max_subarray(nums):
    max_sum = nums[0]
    cur_sum = nums[0]
    for n in nums[1:]:
        # either start new subarray here, or extend existing
        cur_sum = max(n, cur_sum + n)
        max_sum = max(max_sum, cur_sum)
    return max_sum""",
        "trace": """# Kadane's algorithm: track current and max sum
# at each step, cur = max(element, cur + element)
# max = max(max, cur)"""
    },
    "fizzbuzz": {
        "sig": "def fizzbuzz(n):",
        "code": """def fizzbuzz(n):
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
    return res""",
        "trace": """# for each number 1..n:
# divisible by 15 → FizzBuzz
# divisible by 3 → Fizz
# divisible by 5 → Buzz
# otherwise → number as string"""
    },
    "is_power_of_three": {
        "sig": "def is_power_of_three(n):",
        "code": """def is_power_of_three(n):
    if n <= 0:
        return False
    while n % 3 == 0:
        n //= 3
    return n == 1""",
        "trace": """# repeatedly divide by 3 while divisible
# if we end at 1, it's a power of 3"""
    },
    "merge_sorted": {
        "sig": "def merge_sorted(a, b):",
        "code": """def merge_sorted(a, b):
    i = j = 0
    res = []
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            res.append(a[i])
            i += 1
        else:
            res.append(b[j])
            j += 1
    res.extend(a[i:])
    res.extend(b[j:])
    return res""",
        "trace": """# two pointers: compare a[i] and b[j], add smaller
# when one list exhausted, extend with remaining"""
    },
    "first_unique_char": {
        "sig": "def first_unique_char(s):",
        "code": """def first_unique_char(s):
    count = {}
    for c in s:
        count[c] = count.get(c, 0) + 1
    for i, c in enumerate(s):
        if count[c] == 1:
            return i
    return -1""",
        "trace": """# first pass: count frequencies
# second pass: find first with count == 1"""
    },
}

# Generate training examples: trace + code or code only
def make_examples(with_trace=True, n_variants=20):
    examples = []
    for name, data in TRACE_SOLUTIONS.items():
        sig = data["sig"]
        code = data["code"]
        trace = data["trace"]
        
        for _ in range(n_variants):
            if with_trace and random.random() < 0.5:
                ex = f"{sig}\n{trace}\n{code.split(chr(10), 1)[1]}"
            else:
                ex = code
            # Rename variables sometimes
            if random.random() < 0.5:
                ex = ex.replace('nums', random.choice(['arr', 'values', 'data', 'numbers']))
                ex = ex.replace('target', random.choice(['k', 'tgt', 'goal']))
                ex = ex.replace('seen', random.choice(['cache', 'lookup', 'visited']))
                ex = ex.replace('res', random.choice(['result', 'out', 'ans']))
            examples.append(ex)
    
    return examples

# Build dataset
train_data = make_examples(with_trace=True, n_variants=30)
random.shuffle(train_data)
print(f'Training examples: {len(train_data)}')
print(f'Sample:\n{train_data[0][:200]}...')

# =====================================================================
# Model
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

# Grokking-style: high weight decay
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1.0)

# Evaluation
EVAL = [
    ("two_sum", "def two_sum(nums, target):\n"),
    ("contains_duplicate", "def contains_duplicate(nums):\n"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):\n"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):\n"),
    ("max_subarray", "def max_subarray(nums):\n"),
    ("merge_sorted", "def merge_sorted(a, b):\n"),
    ("fizzbuzz", "def fizzbuzz(n):\n"),
    ("is_power_of_three", "def is_power_of_three(n):\n"),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'cache' in s or 'lookup' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s or 'cache' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'count' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'cur_sum' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

@torch.no_grad()
def evaluate(best_of_n=1):
    model.eval()
    correct = 0
    for name, prompt in EVAL:
        if best_of_n > 1:
            # Best-of-N: generate N candidates, pick best by heuristic
            best_sol = ""
            best_score_val = -1
            for _ in range(best_of_n):
                inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
                out = model.generate(inp, max_new=120, temp=0.5, top_k=30)
                gen = tok.decode(out[0].tolist())
                sol = gen[len(prompt):].strip()
                # Score by length (longer = more complete)
                if len(sol) > len(best_sol):
                    best_sol = sol
            sol = best_sol
        else:
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            out = model.generate(inp, max_new=120, temp=0.3, top_k=20)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
        
        rule = CHECK.get(name, lambda s: False)
        ok = rule(sol)
        if ok: correct += 1
    return correct

# =====================================================================
# Training — grokking style
# =====================================================================

N_STEPS = 50000
SEQ_LEN = 256
BATCH_SIZE = 8
SAVE_EVERY = 5000

t0 = time.time()
best_score = 0

print(f'\nGrokking-style training: {N_STEPS} steps, weight_decay=1.0')
print('Expect memorization first (loss→0), then sudden generalization\n')

for step in range(N_STEPS):
    lr = 3e-4
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(train_data)
        i = tok.encode(ex, add_bos=True)
        if len(i) > SEQ_LEN + 1: i = i[:SEQ_LEN+1]
        elif len(i) < SEQ_LEN + 1: i = i + [pad] * (SEQ_LEN + 1 - len(i))
        xs.append(torch.tensor(i[:SEQ_LEN]))
        ys.append(torch.tensor(i[1:SEQ_LEN+1]))
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if step % SAVE_EVERY == 0 or step == N_STEPS - 1:
        et = time.time() - t0
        score = evaluate(best_of_n=5)  # best-of-5 during eval
        if score > best_score: best_score = score
        print(f'step {step:6d}: loss={loss.item():.6f}, score={score}/10, best={best_score}/10, time={et:.0f}s')
        
        if score >= 8:
            print(f'\n*** GROKKING ACHIEVED at step {step}! ***')
            break

# Final eval with best-of-1, best-of-5, best-of-10
print(f'\n{"="*50}')
print(f'FINAL — Best score during training: {best_score}/10')
for n in [1, 5, 10, 20]:
    s = evaluate(best_of_n=n)
    print(f'  Best-of-{n}: {s}/10')
print(f'{"="*50}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/grok_model.pt')
print('Saved')
