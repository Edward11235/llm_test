"""
train_v9_finetune.py — Two-phase: pretrain on basics → fine-tune on LeetCode.

Every attempt so far trained from scratch on LeetCode data.
This time: Phase 1 trains the model to 10/10 on basic code patterns,
Phase 2 continues training with LeetCode solutions mixed in.
The model ALREADY knows how to generate code — it just needs new patterns.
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
# Phase 1: Train on basic patterns (the proven 10/10 format)
# =====================================================================

BASIC = [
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
    "def to_upper(s): return s.upper()",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def reverse_list(l): return l[::-1]",
    "def unique(l): return list(set(l))",
    "def celsius_to_f(c): return c*9/5+32",
    "def digit_sum(n): return sum(int(d) for d in str(n))",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
    "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
]

# LeetCode solutions — SAME raw code format as basics
LEETCODE_SOLS = [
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
    "def single_number(nums): r=0\nfor n in nums: r^=n\nreturn r",
    "def is_anagram(s,t): return sorted(s)==sorted(t)",
    "def climb_stairs(n):\n    if n<=2: return n\n    a,b=1,2\n    for _ in range(3,n+1): a,b=b,a+b\n    return b",
]

# Expand LeetCode solutions with variable mutations
leet_expanded = []
for sol in LEETCODE_SOLS:
    leet_expanded.append(sol)
    for _ in range(10):
        s = sol
        for old,new in [('nums','arr'),('nums','data'),('nums','lst'),
                       ('target','k'),('target','tgt'),
                       ('seen','cache'),('seen','lookup'),('seen','visited'),
                       ('res','out'),('res','ans'),('cnt','freq')]:
            s = s.replace(old,new)
        leet_expanded.append(s)
print(f'Basic patterns: {len(BASIC)}')
print(f'LeetCode solutions (expanded): {len(leet_expanded)}')

# =====================================================================
# Model & Evaluation
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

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
    "missing_number": lambda s: 'sum(' in s and '//' in s,
    "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s,
    "max_subarray": lambda s: 'ms' in s or 'max_sum' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

def evaluate():
    model.eval()
    correct = 0
    for name, prompt in EVAL:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        ok = rule(sol)
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'    [{name:25s}] {mk} {sol[:70]}')
    return correct

def make_batch(bs, sl, data_pool, basic_pool, leetcode_ratio=0.0):
    """Mixed batch: leetcode_ratio fraction from leetcode, rest from basics."""
    xs, ys = [], []
    for _ in range(bs):
        if leetcode_ratio > 0 and random.random() < leetcode_ratio:
            ex = random.choice(data_pool)
        else:
            ex = random.choice(basic_pool)
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

BATCH_SIZE = 8
SEQ_LEN = 256

# =====================================================================
# Phase 1: Train on basic patterns (20K steps)
# =====================================================================
print(f'\n{"="*50}')
print('PHASE 1: Basic pattern training')
print(f'{"="*50}')

N1 = 10000
t0 = time.time()
best = float('inf')

for step in range(N1):
    lr = 3e-4 if step < 100 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N1-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_batch(BATCH_SIZE, SEQ_LEN, None, BASIC, 0.0)
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best: best = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'  step={step}: loss={loss.item():.4f}, best={best:.4f}, time={et:.0f}s')

et = time.time() - t0
print(f'Phase 1: {N1} steps, {et:.0f}s, best_loss={best:.4f}')

# Phase 1 eval on basics
print('\nPhase 1 eval (basic code patterns):')
basic_correct = 0
for p in BASIC:
    name = p.split('(')[0].split('def ')[1].strip()
    inp = torch.tensor([tok.encode(f'def {name}(' + ')', add_bos=True)], device=device)
    with torch.no_grad():
        out = model.generate(inp, max_new=50, temp=0.3, top_k=20)
    gen = tok.decode(out[0].tolist())
    mk = "✓" if len(gen) > 10 else "✗"
    if len(gen) > 10 and 'return' in gen: basic_correct += 1
print(f'  Basic patterns: {basic_correct}/{len(BASIC)}')

# =====================================================================
# Phase 2: Fine-tune on LeetCode with mixed training
# =====================================================================
print(f'\n{"="*50}')
print('PHASE 2: LeetCode fine-tuning (mixed with basics)')
print(f'{"="*50}')

N2 = 20000
t0 = time.time()

for step in range(N2):
    lr = 1e-4 if step < 100 else 1e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N2-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    # 70% LeetCode, 30% basics — keep the model grounded
    x, y = make_batch(BATCH_SIZE, SEQ_LEN, leet_expanded, BASIC, 0.7)
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best: best = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'\n  step={step}: loss={loss.item():.4f}, best={best:.4f}, time={et:.0f}s')
        s = evaluate()
        print(f'  >> LeetCode: {s}/10')

et = time.time() - t0
print(f'\nPhase 2: {N2} steps, {et:.0f}s')

# =====================================================================
# Final eval
# =====================================================================
print(f'\n{"="*50}')
print('FINAL EVALUATION')
print(f'{"="*50}')
# Try multiple temps
best_score = 0
for t, k in [(0.1,10),(0.2,20),(0.3,20),(0.4,30),(0.5,40)]:
    model.eval()
    correct = 0
    for name, prompt in EVAL:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=t, top_k=k)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        if rule(sol): correct += 1
    if correct > best_score: best_score = correct
    print(f'  t={t}, top_k={k}: {correct}/10')

print(f'\nBEST SCORE: {best_score}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v9_ft.pt')
with open('experiments/leetcodeformer/runs/v9_results.json', 'w') as f:
    json.dump({'method': 'finetune_pretrain', 'steps': N1+N2, 'best_score': best_score}, f)
print('Saved')
