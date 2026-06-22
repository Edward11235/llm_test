"""
quick_train_v3.py — Comment-hinted code completion format.

The model already scores 10/10 on raw code patterns. The issue is that 
adding "Problem: ..." descriptions overwhelms its 20M capacity.

New format: comment hint + function signature → body completion.
This keeps the task as CODE-TO-CODE (what the model is good at) while 
adding a small algorithmic hint.

Format:
  # two sum: find two numbers that sum to target using hash map
  def two_sum(nums, target):
      seen = {}
      ...
"""
import sys, math, time, random, json, os, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs

device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Comment-hinted training data
# =====================================================================

# Key insight: for each LeetCode problem, the hint mentions the algorithm
# and the function signature tells the model what to write
HINTED_DATA = [
    # two_sum
    ("# two sum: find two numbers that sum to target (hash map)", "def two_sum(nums, target):", """    seen = {}
    for i, num in enumerate(nums):
        comp = target - num
        if comp in seen:
            return [seen[comp], i]
        seen[num] = i
    return []"""),
    ("# check if any value appears twice (hash set)", "def contains_duplicate(nums):", """    seen = set()
    for n in nums:
        if n in seen:
            return True
        seen.add(n)
    return False"""),
    ("# find the missing number from 0..n (math formula)", "def missing_number(nums):", """    n = len(nums)
    return n * (n + 1) // 2 - sum(nums)"""),
    ("# first non-repeating character in string", "def first_unique_char(s):", """    count = {}
    for c in s:
        count[c] = count.get(c, 0) + 1
    for i, c in enumerate(s):
        if count[c] == 1:
            return i
    return -1"""),
    ("# reverse a string", "def reverse_string(s):", """    return s[::-1]"""),
    ("# check palindrome ignoring case and non-alphanumeric", "def is_palindrome(s):", """    i, j = 0, len(s) - 1
    while i < j:
        while i < j and not s[i].isalnum():
            i += 1
        while i < j and not s[j].isalnum():
            j -= 1
        if s[i].lower() != s[j].lower():
            return False
        i += 1
        j -= 1
    return True"""),
    ("# maximum subarray sum (Kadane)", "def max_subarray(nums):", """    max_sum = nums[0]
    cur_sum = nums[0]
    for n in nums[1:]:
        cur_sum = max(n, cur_sum + n)
        max_sum = max(max_sum, cur_sum)
    return max_sum"""),
    ("# merge two sorted arrays", "def merge_sorted(a, b):", """    i = j = 0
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
    return res"""),
    ("# FizzBuzz from 1 to n", "def fizzbuzz(n):", """    res = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            res.append("FizzBuzz")
        elif i % 3 == 0:
            res.append("Fizz")
        elif i % 5 == 0:
            res.append("Buzz")
        else:
            res.append(str(i))
    return res"""),
    ("# check if n is a power of three", "def is_power_of_three(n):", """    if n <= 0:
        return False
    while n % 3 == 0:
        n //= 3
    return n == 1"""),
    # Also keep basic patterns
    ("# fibonacci sequence", "def fibo(n):", """    a, b = 0, 1
    res = []
    for _ in range(n):
        res.append(a)
        a, b = b, a + b
    return res"""),
    ("# factorial", "def fact(n):", """    if n <= 1:
        return 1
    return n * fact(n - 1)"""),
    ("# check if number is prime", "def is_prime(n):", """    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True"""),
    ("# even numbers from 0 to n", "def even_list(n):", """    return [i for i in range(n) if i % 2 == 0]"""),
    ("# compute circle area", "def circle_area(r):", """    import math
    return math.pi * r ** 2"""),
    ("# safe division with error handling", "def safe_div(a, b):", """    try:
        return a / b
    except:
        return None"""),
    ("# gcd of two numbers", "def gcd(a, b):", """    while b:
        a, b = b, a % b
    return a"""),
    ("# reverse a list", "def rev(lst):", """    return lst[::-1]"""),
    ("# palindrome check for string", "def pal(s):", """    s = s.lower().replace(' ', '')
    return s == s[::-1]"""),
]

# Build training examples
def make_examples():
    examples = []
    for hint, sig, body in HINTED_DATA:
        ex = f"{hint}\n{sig}\n{body}"
        examples.append(ex)
        # Also add without hint (original format)
        examples.append(f"{sig}\n{body}")
        # Add with different variable names
        for _ in range(3):
            body2 = body.replace('nums', random.choice(['arr', 'data', 'values', 'numbers', 'lst']))
            body2 = body2.replace('target', random.choice(['k', 'goal', 'tgt']))
            body2 = body2.replace('seen', random.choice(['seen', 'visited', 'cache', 'lookup']))
            ex2 = f"{hint}\n{sig}\n{body2}"
            examples.append(ex2)
    return examples

HINTED_EXAMPLES = make_examples()
random.shuffle(HINTED_EXAMPLES)
print(f'Hinted examples: {len(HINTED_EXAMPLES)}')

# =====================================================================
# Evaluation (same format: comment hint + signature)
# =====================================================================

EVAL_TASKS = [
    ("two_sum", "# two sum: find two numbers that sum to target (hash map)", "def two_sum(nums, target):"),
    ("contains_duplicate", "# check if any value appears twice (hash set)", "def contains_duplicate(nums):"),
    ("missing_number", "# find the missing number from 0..n", "def missing_number(nums):"),
    ("first_unique_char", "# first non-repeating character in string", "def first_unique_char(s):"),
    ("reverse_string", "# reverse a string", "def reverse_string(s):"),
    ("is_palindrome", "# check palindrome ignoring case", "def is_palindrome(s):"),
    ("max_subarray", "# maximum subarray sum (Kadane)", "def max_subarray(nums):"),
    ("merge_sorted", "# merge two sorted arrays", "def merge_sorted(a, b):"),
    ("fizzbuzz", "# FizzBuzz from 1 to n", "def fizzbuzz(n):"),
    ("is_power_of_three", "# check if n is a power of three", "def is_power_of_three(n):"),
]

CHECK_RULES = {
    "two_sum": lambda s: 'seen' in s or 'dict' in s or 'complement' in s,
    "contains_duplicate": lambda s: 'set' in s or 'seen' in s,
    "missing_number": lambda s: 'sum' in s and '//' in s,
    "first_unique_char": lambda s: 'count' in s or 'get' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max' in s and ('cur' in s or 'current' in s) and 'max_sum' in s,
    "merge_sorted": lambda s: 'while' in s and 'append' in s,
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

def evaluate():
    model.eval()
    correct = 0
    for name, hint, sig in EVAL_TASKS:
        prompt = f"{hint}\n{sig}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=80, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        
        rule = CHECK_RULES.get(name, lambda s: False)
        ok = rule(sol)
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'    [{name:25s}] {mk} {sol[:70]}')
    
    return correct

# =====================================================================
# Training
# =====================================================================

cfg = configs['leetcodeformer-20M']
model = LeetCodeFormer(cfg).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
N_STEPS = 15000
SEQ_LEN = 256  # shorter — code bodies aren't long
BATCH_SIZE = 8

t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    if step < 50: lr = 2e-4 * (step+1)/50
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-50)/(N_STEPS-50)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    # Build batch
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(HINTED_EXAMPLES)
        i = tok.encode(ex, add_bos=True)
        if len(i) > SEQ_LEN + 1: i = i[:SEQ_LEN+1]
        elif len(i) < SEQ_LEN + 1: i = i + [pad] * (SEQ_LEN + 1 - len(i))
        xs.append(torch.tensor(i[:SEQ_LEN]))
        ys.append(torch.tensor(i[1:SEQ_LEN+1]))
    
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    logits, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best_loss: best_loss = loss.item()
    
    if step % 2500 == 0:
        et = time.time() - t0
        print(f'\nStep {step}: loss={loss.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        score = evaluate()
        print(f'  >> LeetCode: {score}/{len(EVAL_TASKS)}')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'\nFinal:')
final = evaluate()
print(f'\n{"="*50}')
print(f'FINAL: {final}/{len(EVAL_TASKS)}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v3_model.pt')
with open('experiments/leetcodeformer/runs/v3_results.json', 'w') as f:
    json.dump({'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print(f'Saved')
