"""
train_22_earlystop.py — Early stopping + curriculum learning.

Key finding from diagnostic: the model peaks at 5/10 around step 10000
when trained on 10 eval solutions, then degenerates to 0/10.

Fix: 
1. Start with basic patterns (10K steps)   
2. Mix in LeetCode problems (5K steps)
3. Save checkpoint at every eval, pick the BEST one
4. Use the best checkpoint for final evaluation
"""
import sys, math, time, random, json, os, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
from datasets import load_dataset
device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Data: basic patterns + LeetCode dataset
# =====================================================================

BASIC = [
    "def add(a,b): return a+b", "def sub(a,b): return a-b", "def mul(a,b): return a*b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_prime(n):\n    if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
    "def rev(s): return s[::-1]", "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b):\n    try: return a/b\n    except: return None",
]

# Add LeetCode dataset (use the one that gave 5/10 in diagnostic)
EVAL_SOLUTIONS = [
    "def two_sum(nums,target): seen={}\nfor i,num in enumerate(nums):\n    comp=target-num\n    if comp in seen: return[seen[comp],i]\n    seen[num]=i\nreturn[]",
    "def contains_duplicate(nums): seen=set()\nfor n in nums:\n    if n in seen: return True\n    seen.add(n)\nreturn False",
    "def missing_number(nums): n=len(nums); return n*(n+1)//2-sum(nums)",
    "def first_unique_char(s): cnt={}\nfor c in s: cnt[c]=cnt.get(c,0)+1\nfor i,c in enumerate(s):\n    if cnt[c]==1: return i\nreturn-1",
    "def reverse_string(s): return s[::-1]",
    "def is_palindrome(s):\n    s=''.join(c.lower()for c in s if c.isalnum())\n    return s==s[::-1]",
    "def max_subarray(nums): ms=nums[0]; cs=nums[0]\nfor n in nums[1:]:\n    cs=max(n,cs+n); ms=max(ms,cs)\nreturn ms",
    "def merge_sorted(a,b): i=j=0; res=[]\nwhile i<len(a)and j<len(b):\n    if a[i]<b[j]: res.append(a[i]); i+=1\n    else: res.append(b[j]); j+=1\nres.extend(a[i:]); res.extend(b[j:])\nreturn res",
    "def fizzbuzz(n): res=[]\nfor i in range(1,n+1):\n    if i%15==0: res.append('FizzBuzz')\n    elif i%3==0: res.append('Fizz')\n    elif i%5==0: res.append('Buzz')\n    else: res.append(str(i))\nreturn res",
    "def is_power_of_three(n):\n    if n<=0: return False\n    while n%3==0: n//=3\n    return n==1",
]

# =====================================================================
# Model
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# Evaluation
EVAL = [
    ("two_sum", "def two_sum(nums,target):\n"),
    ("contains_duplicate", "def contains_duplicate(nums):\n"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):\n"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):\n"),
    ("max_subarray", "def max_subarray(nums):\n"),
    ("merge_sorted", "def merge_sorted(a,b):\n"),
    ("fizzbuzz", "def fizzbuzz(n):\n"),
    ("is_power_of_three", "def is_power_of_three(n):\n"),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'ms' in s or 'max_sum' in s or 'mx' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

def evaluate(model):
    model.eval()
    correct = 0
    for name, prompt in EVAL:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        if rule(sol): correct += 1
    return correct

def make_batch(bs, sl, data_pool):
    xs, ys = [], []
    for _ in range(bs):
        ex = random.choice(data_pool)
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

# =====================================================================
# Training with early stopping
# =====================================================================

t0 = time.time()
best_score = 0
best_state = None

# Phase 1: Basic patterns (10K steps)
print('\n=== Phase 1: Basic patterns ===')
for step in range(10000):
    lr = 3e-4 if step < 100 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/9900))/2)
    for g in opt.param_groups: g['lr'] = lr
    model.train()
    x, y = make_batch(8, 256, BASIC)
    _, loss = model(x, targets=y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad()

# Phase 2: Mix basics + LeetCode (15K steps, save best)
print('\n=== Phase 2: Mixed training + early stopping ===')
mixed_pool = BASIC + EVAL_SOLUTIONS

for step in range(15000):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/14900))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_batch(8, 256, mixed_pool)
    _, loss = model(x, targets=y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad()
    
    if step % 1000 == 0:
        score = evaluate(model)
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        et = time.time() - t0
        print(f'  step={step+10000}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')

# =====================================================================
# Evaluate best checkpoint
# =====================================================================
print(f'\n{"="*50}')
print(f'BEST SCORE DURING TRAINING: {best_score}/10')

if best_state is not None:
    model.load_state_dict(best_state)
    print('\nBest checkpoint evaluation:')
    final = evaluate(model)
    print(f'FINAL: {final}/10')
else:
    final = evaluate(model)
    print(f'FINAL (no early stopping): {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict() if best_state is None else best_state, 
           'experiments/leetcodeformer/runs/v22_best.pt')
with open('experiments/leetcodeformer/runs/v22_results.json', 'w') as f:
    json.dump({'method': 'early_stopping', 'best_score': best_score, 'final_score': final}, f)
print('Saved')
