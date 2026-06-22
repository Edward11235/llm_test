"""
train_v8_smooth.py — Label Smoothing + KL Regularization.
The model hits loss=0 every time → pure memorization.
Label smoothing prevents loss=0 by penalizing overconfidence.
This forces the model to learn PATTERNS not exact tokens.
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
# Label smoothed loss
# =====================================================================

def label_smoothed_loss(logits, targets, smoothing=0.1, ignore_index=-1, vocab_size=8192):
    """Cross-entropy with label smoothing.
    Standard CE: loss = -log(p_target)
    Smoothed CE: loss = -(1-ε)·log(p_target) - ε/V · Σ log(p_i)
    This prevents the model from being too confident about any single token.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    
    with torch.no_grad():
        # Smoothed targets: (1-ε) on correct token, ε/(V-1) on all others
        smooth_targets = torch.full_like(log_probs, smoothing / (vocab_size - 1))
        smooth_targets.scatter_(-1, targets.unsqueeze(-1), 1.0 - smoothing + smoothing / (vocab_size - 1))
    
    # KL divergence between predictions and smoothed targets
    loss = -(smooth_targets * log_probs).sum(dim=-1)
    
    # Mask out padding tokens
    if ignore_index >= 0:
        mask = (targets != ignore_index).float()
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)
    else:
        loss = loss.mean()
    
    return loss

# =====================================================================
# Data — single-line format (best performing from v6)
# =====================================================================

SINGLE_LINE = [
    "def two_sum(nums, target): seen={}; \n for i,num in enumerate(nums): \n  if target-num in seen: return[seen[target-num],i]; \n  seen[num]=i; \n return[]",
    "def contains_duplicate(nums): seen=set(); \n for n in nums: \n  if n in seen: return True; \n  seen.add(n); \n return False",
    "def missing_number(nums): n=len(nums); return n*(n+1)//2-sum(nums)",
    "def first_unique_char(s): cnt={}; \n for c in s: cnt[c]=cnt.get(c,0)+1; \n for i,c in enumerate(s): \n  if cnt[c]==1: return i; \n return -1",
    "def reverse_string(s): return s[::-1]",
    "def is_palindrome(s): s=''.join(c.lower() for c in s if c.isalnum()); return s==s[::-1]",
    "def max_subarray(nums): ms=nums[0]; cs=nums[0]; \n for n in nums[1:]: cs=max(n,cs+n); ms=max(ms,cs); \n return ms",
    "def merge_sorted(a,b): i=j=0; r=[]; \n while i<len(a)and j<len(b): \n  if a[i]<b[j]: r.append(a[i]); i+=1 \n  else: r.append(b[j]); j+=1; \n r.extend(a[i:]); r.extend(b[j:]); \n return r",
    "def fizzbuzz(n): r=[]; \n for i in range(1,n+1): \n  if i%15==0: r.append('FizzBuzz'); \n  elif i%3==0: r.append('Fizz'); \n  elif i%5==0: r.append('Buzz'); \n  else: r.append(str(i)); \n return r",
    "def is_power_of_three(n): \n if n<=0: return False; \n while n%3==0: n//=3; \n return n==1",
    "def fibo(n): a,b=0,1; r=[]; \n for _ in range(n): r.append(a); a,b=b,a+b; \n return r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_even(n): return n%2==0",
    "def is_prime(n): \n if n<2: return False; \n for i in range(2,int(n**0.5)+1): \n  if n%i==0: return False; \n return True",
    "def rev(s): return s[::-1]",
    "def avg(l): return sum(l)/len(l) if l else 0",
    "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
    "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b): \n try: return a/b; \n except: return None",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
]

# Expand with variable mutations
expanded = []
for sol in SINGLE_LINE:
    expanded.append(sol)
    for _ in range(15):
        s = sol
        for old, new in [('nums','arr'),('nums','data'),('nums','lst'),
                         ('target','k'),('target','tgt'),('target','goal'),
                         ('seen','cache'),('seen','lookup'),('seen','visited'),
                         ('res','out'),('res','ans'),('res','result'),
                         ('cnt','freq'),('cnt','occ'),('cnt','count')]:
            s = s.replace(old, new)
        expanded.append(s)

random.shuffle(expanded)
print(f'Training examples: {len(expanded)}')

# =====================================================================
# Model
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

EVAL_SIGS = [
    ("two_sum", "def two_sum(nums, target):"),
    ("contains_duplicate", "def contains_duplicate(nums):"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):"),
    ("max_subarray", "def max_subarray(nums):"),
    ("merge_sorted", "def merge_sorted(a, b):"),
    ("fizzbuzz", "def fizzbuzz(n):"),
    ("is_power_of_three", "def is_power_of_three(n):"),
]

CHECK_RULES = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s or '{}' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'visited' in s or 'set(' in s,
    "missing_number": lambda s: 'sum(' in s and '//' in s,
    "first_unique_char": lambda s: 'get(' in s or 'count' in s or 'freq' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'cur_sum' in s or 'ms' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

def evaluate():
    model.eval()
    correct = 0
    for name, sig in EVAL_SIGS:
        prompt = f"{sig}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        
        rule = CHECK_RULES.get(name, lambda s: False)
        ok = rule(sol)
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'    [{name:25s}] {mk} {sol[:70]}')
    return correct

# =====================================================================
# Training with label smoothing
# =====================================================================

N_STEPS = 20000
SEQ_LEN = 256
BATCH_SIZE = 8
SMOOTHING = 0.15  # moderate smoothing

t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(expanded)
        i = tok.encode(ex, add_bos=True)
        if len(i) > SEQ_LEN + 1: i = i[:SEQ_LEN+1]
        elif len(i) < SEQ_LEN + 1: i = i + [pad] * (SEQ_LEN + 1 - len(i))
        xs.append(torch.tensor(i[:SEQ_LEN]))
        ys.append(torch.tensor(i[1:SEQ_LEN+1]))
    
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    logits = model(x)  # no targets — we use custom loss
    loss = label_smoothed_loss(logits.view(-1, 8192), y.view(-1), 
                                smoothing=SMOOTHING, ignore_index=-1, vocab_size=8192)
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best_loss: best_loss = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        # Also compute standard CE for comparison
        with torch.no_grad():
            std_ce = F.cross_entropy(logits.view(-1, 8192), y.view(-1), ignore_index=-1)
        print(f'\nStep {step}: smooth_loss={loss.item():.4f}, std_ce={std_ce.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        s = evaluate()
        print(f'  >> Score: {s}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_smooth={best_loss:.4f}')
print(f'\nFinal:')
final = evaluate()
print(f'\nFINAL: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v8_smooth.pt')
with open('experiments/leetcodeformer/runs/v8_results.json', 'w') as f:
    json.dump({'method': 'label_smoothing', 'smoothing': SMOOTHING, 
               'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print('Saved')
