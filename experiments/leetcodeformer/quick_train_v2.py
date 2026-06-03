"""
quick_train_v2.py — Fixed version.
Issues with v1:
1. The ```python ... ``` format wrapper is too foreign — model never learned what comes after it
2. Training data too small (1020 examples) → overfitting
3. Model memorizes descriptions but can't generate code after wrapper

Fix:
1. Simpler format: "Problem: {desc}\ndef {name}(...):"
   (no code fences — just description + function signature, like the model was trained on)
2. MORE data: generate 50 examples per template × 31 types = 1550 + add basic code patterns
3. Mixed training: interleave basic patterns (model already good at) with LeetCode format
"""
import sys, math, time, random, json, os, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
from leetcode_data import generate_dataset, PROBLEM_TEMPLATES

device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Generate training data in SIMPLER format (no code fences)
# =====================================================================

def make_simple_data(n_per=50):
    """Generate data in format: 'Problem: {desc}\ndef fn_name(args):\n    ...\n    return ...'"""
    examples = []
    for template in PROBLEM_TEMPLATES:
        for _ in range(n_per):
            params = template["test"]()
            desc = random.choice(template["desc_templates"])
            for k, v in params.items():
                desc = desc.replace("{" + k + "}", str(v))
            
            # Extract the function body (everything after the def line)
            solution = template["solution"]
            lines = solution.split('\n')
            fn_sig = lines[0]
            fn_body = '\n'.join(lines[1:])
            
            # Format: Problem: {desc}\n{fn_sig}\n{fn_body}
            example = f"Problem: {desc}\n{fn_sig}\n{fn_body}"
            examples.append((example, template["fn_name"]))
    
    random.shuffle(examples)
    return examples

# Also add the original basic code patterns
BASIC_PROMPTS = [
    "def add(a,b): return a+b",
    "def sub(a,b): return a-b",
    "def mul(a,b): return a*b",
    "def div(a,b): return None if b==0 else a/b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_even(n): return n%2==0",
    "def is_prime(n):\n    if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
    "def rev(s): return s[::-1]",
    "def avg(l): return sum(l)/len(l) if l else 0",
    "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
    "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b):\n    try: return a/b\n    except: return None",
    "def max_of_two(a,b): return a if a>b else b",
    "def abs_val(x): return x if x>=0 else -x",
    "def power(b,e): return b**e",
    "def double(n): return n*2",
    "def square(n): return n*n",
    "def sum_list(l): return sum(l)",
    "def max_list(l): return max(l) if l else None",
    "def range_sum(n): return n*(n+1)//2",
    "def to_upper(s): return s.upper()",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def reverse_list(l): return l[::-1]",
    "def unique(l): return list(set(l))",
    "def celsius_to_f(c): return c*9/5+32",
    "def digit_sum(n): return sum(int(d) for d in str(n))",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
    "def is_sq(n): return int(n**0.5)**2==n",
    "def is_pow2(n): return n>0 and (n&(n-1))==0",
    "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
]

# Generate simple-format LeetCode data
lc_simple = make_simple_data(n_per=50)
print(f'LeetCode simple data: {len(lc_simple)} examples')
print(f'Basic patterns: {len(BASIC_PROMPTS)}')

# =====================================================================
# Evaluation
# =====================================================================

LEETCODE_EVAL = [
    ("two_sum", "Given an array of integers nums and an integer target, return indices of the two numbers that add up to target.", "def two_sum(nums, target):"),
    ("reverse_string", "Write a function that reverses a string.", "def reverse_string(s):"),
    ("is_palindrome", "Given a string s, return true if it reads the same forwards and backwards (ignoring case and non-alphanumeric).", "def is_palindrome(s):"),
    ("fizzbuzz", "Return an array of strings from 1 to n where multiples of 3 are Fizz, 5 are Buzz, both are FizzBuzz.", "def fizzbuzz(n):"),
    ("contains_duplicate", "Given an array nums, return true if any value appears at least twice.", "def contains_duplicate(nums):"),
    ("is_power_of_three", "Given an integer n, return true if it is a power of three.", "def is_power_of_three(n):"),
    ("missing_number", "Given an array nums containing n distinct numbers from 0 to n, find the missing one.", "def missing_number(nums):"),
    ("first_unique_char", "Given a string s, find the first non-repeating character index.", "def first_unique_char(s):"),
    ("merge_sorted", "Merge two sorted arrays into one sorted array.", "def merge_sorted(a,b):"),
    ("max_subarray", "Find the contiguous subarray with the largest sum.", "def max_subarray(nums):"),
]

CHECK_RULES = {
    "two_sum": lambda s: 'seen' in s or 'dict' in s or '{}' in s or 'complement' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'lower' in s or 'alnum' in s,
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "contains_duplicate": lambda s: 'set' in s or 'seen' in s,
    "is_power_of_three": lambda s: '%' in s or '//' in s,
    "missing_number": lambda s: 'len' in s and ('sum' in s or '//' in s),
    "first_unique_char": lambda s: 'count' in s or 'get' in s,
    "merge_sorted": lambda s: 'while' in s and 'append' in s,
    "max_subarray": lambda s: 'max' in s and ('cur' in s or 'current' in s),
}

def evaluate():
    model.eval()
    correct = 0
    for name, desc, sig in LEETCODE_EVAL:
        prompt = f"Problem: {desc}\n{sig}\n"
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
# Batch makers
# =====================================================================

def make_batch(bs, sl, data_list):
    """Create batch from mixed data: interleave LeetCode and basic patterns."""
    xs, ys = [], []
    for _ in range(bs):
        # 70% LeetCode, 30% basic patterns
        if random.random() < 0.7:
            ex, _ = random.choice(data_list)
        else:
            ex = random.choice(BASIC_PROMPTS)
        
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

# =====================================================================
# Training
# =====================================================================

cfg = configs['leetcodeformer-20M']
model = LeetCodeFormer(cfg).to(device)
total_p = sum(p.numel() for p in model.parameters())
print(f'Model: {total_p:,} ({total_p/1e6:.2f}M)')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
N_STEPS = 15000
SEQ_LEN = 512
BATCH_SIZE = 4

t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    if step < 50: lr = 2e-4 * (step+1)/50
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-50)/(N_STEPS-50)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_batch(BATCH_SIZE, SEQ_LEN, lc_simple)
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
        print(f'  >> LeetCode: {score}/{len(LEETCODE_EVAL)}')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'\nFinal evaluation:')
final = evaluate()
print(f'\n{"="*50}')
print(f'FINAL: {final}/{len(LEETCODE_EVAL)}')

# Save
os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v2_model.pt')
with open('experiments/leetcodeformer/runs/v2_results.json', 'w') as f:
    json.dump({'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print(f'Saved to experiments/leetcodeformer/runs/v2_model.pt')
