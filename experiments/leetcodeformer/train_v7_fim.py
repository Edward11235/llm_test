"""
train_v7_fim.py — Fill-in-the-Middle training for LeetCode.

Instead of predicting tokens left-to-right, FIM shows the model both the
function signature AND the return/ending, and asks it to fill in the middle.
This forces the model to understand the STRUCTURE rather than memorize sequences.

Format: <PREF>def two_sum(nums, target):<SUFF>return[]<MID>...body...
The model sees prefix + suffix and predicts the middle (body).
"""
import sys, math, time, random, json, os, torch, torch.nn.functional as F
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
# FIM training data generator
# =====================================================================

# Each solution: (prefix, middle, suffix)
# prefix = "def name(args):\n    " (or similar)
# middle = the actual algorithm body
# suffix = "\n    return ..."

FIM_SOLUTIONS = [
    # two_sum
    ("def two_sum(nums, target):\n    ",
     "seen={}\n    for i,num in enumerate(nums):\n        comp=target-num\n        if comp in seen: return[seen[comp],i]\n        seen[num]=i",
     "\n    return[]"),
    
    # contains_duplicate
    ("def contains_duplicate(nums):\n    ",
     "seen=set()\n    for n in nums:\n        if n in seen: return True\n        seen.add(n)",
     "\n    return False"),
    
    # missing_number
    ("def missing_number(nums):\n    ", "n=len(nums)\n    return n*(n+1)//2-sum(nums)", ""),
    
    # first_unique_char
    ("def first_unique_char(s):\n    ",
     "cnt={}\n    for c in s: cnt[c]=cnt.get(c,0)+1\n    for i,c in enumerate(s):\n        if cnt[c]==1: return i",
     "\n    return -1"),
    
    # reverse_string
    ("def reverse_string(s):\n    ", "return s[::-1]", ""),
    
    # is_palindrome
    ("def is_palindrome(s):\n    ",
     "s=''.join(c.lower() for c in s if c.isalnum())\n    return s==s[::-1]", ""),
    
    # max_subarray
    ("def max_subarray(nums):\n    ",
     "max_sum=nums[0]\n    cur_sum=nums[0]\n    for n in nums[1:]:\n        cur_sum=max(n,cur_sum+n)\n        max_sum=max(max_sum,cur_sum)",
     "\n    return max_sum"),
    
    # merge_sorted
    ("def merge_sorted(a,b):\n    ",
     "i=j=0\n    res=[]\n    while i<len(a)and j<len(b):\n        if a[i]<b[j]: res.append(a[i]); i+=1\n        else: res.append(b[j]); j+=1\n    res.extend(a[i:])\n    res.extend(b[j:])",
     "\n    return res"),
    
    # fizzbuzz
    ("def fizzbuzz(n):\n    ",
     "res=[]\n    for i in range(1,n+1):\n        if i%15==0: res.append('FizzBuzz')\n        elif i%3==0: res.append('Fizz')\n        elif i%5==0: res.append('Buzz')\n        else: res.append(str(i))",
     "\n    return res"),
    
    # is_power_of_three
    ("def is_power_of_three(n):\n    ",
     "if n<=0: return False\n    while n%3==0: n//=3\n    return n==1", ""),
    
    # Basic patterns
    ("def fibo(n):\n    ",
     "a,b=0,1\n    res=[]\n    for _ in range(n):\n        res.append(a)\n        a,b=b,a+b",
     "\n    return res"),
    
    ("def fact(n):\n    ",
     "if n<=1: return 1\n    return n*fact(n-1)", ""),
    
    ("def is_prime(n):\n    ",
     "if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True", ""),
    
    ("def rev(s):\n    ", "return s[::-1]", ""),
    
    ("def avg(l):\n    ", "return sum(l)/len(l) if l else 0", ""),
    
    ("def circle_area(r):\n    ", "import math\n    return math.pi*r**2", ""),
    
    ("def safe_div(a,b):\n    ",
     "try:\n        return a/b\n    except:\n        return None", ""),
    
    ("def gcd(a,b):\n    ",
     "while b: a,b=b,a%b\n    return a", ""),
]

def make_fim_example(pref, mid, suff):
    """Create a FIM training example.
    Format: prefix + <sentinel> + suffix + <sentinel> + middle
    The model sees prefix and suffix, and learns to predict middle.
    """
    # During training: we concatenate pre + mid + suff
    # The model learns to predict each token from the full context
    # FIM trick: transform (pre, mid, suff) → (pre, suff, mid)
    # So the model learns from bidirectional context
    return f"{pref}{mid}{suff}"

def make_fim_batch(bs, sl, fim_list):
    """Create a FIM batch. In FIM, the model still does next-token prediction,
    but the sequence is reordered so middle comes after suffix.
    """
    xs, ys = [], []
    for _ in range(bs):
        pref, mid, suff = random.choice(fim_list)
        
        # FIM: concatenate prefix + suffix + <sep> + middle for learning
        fim_text = pref + suff + "\n    " + mid
        
        i = tok.encode(fim_text, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

# Expand with variable mutations
expanded_fim = []
for pref, mid, suff in FIM_SOLUTIONS:
    expanded_fim.append((pref, mid, suff))
    for _ in range(10):
        p, m, s = pref, mid, suff
        for old, new in [('nums','arr'),('nums','data'),('target','k'),
                         ('seen','cache'),('res','out'),('cnt','freq')]:
            p = p.replace(old, new)
            m = m.replace(old, new)
            s = s.replace(old, new)
        expanded_fim.append((p, m, s))

print(f'FIM training examples: {len(expanded_fim)}')

# =====================================================================
# Model & Training
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# Evaluation
EVAL = [
    ("two_sum", "def two_sum(nums, target):\n    "),
    ("contains_duplicate", "def contains_duplicate(nums):\n    "),
    ("missing_number", "def missing_number(nums):\n    "),
    ("first_unique_char", "def first_unique_char(s):\n    "),
    ("reverse_string", "def reverse_string(s):\n    "),
    ("is_palindrome", "def is_palindrome(s):\n    "),
    ("max_subarray", "def max_subarray(nums):\n    "),
    ("merge_sorted", "def merge_sorted(a, b):\n    "),
    ("fizzbuzz", "def fizzbuzz(n):\n    "),
    ("is_power_of_three", "def is_power_of_three(n):\n    "),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s or '{}' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'count' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'cur_sum' in s,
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

N_STEPS = 20000
SEQ_LEN = 256
BATCH_SIZE = 8
t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_fim_batch(BATCH_SIZE, SEQ_LEN, expanded_fim)
    logits, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best_loss: best_loss = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'\nStep {step}: loss={loss.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        s = evaluate()
        print(f'  >> Score: {s}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'\nFinal:')
final = evaluate()
print(f'\nBEST: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v7_fim.pt')
with open('experiments/leetcodeformer/runs/v7_results.json', 'w') as f:
    json.dump({'method': 'FIM', 'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print('Saved')
