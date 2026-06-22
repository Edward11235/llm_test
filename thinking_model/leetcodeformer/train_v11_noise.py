"""
train_v11_noise.py — Adversarial input noise training.

The model hits loss=0 every time because it memorizes exact token sequences.
FIX: randomly corrupt 10% of input tokens during training.
The model CAN'T memorize exact sequences because the input changes every step.
This forces it to learn GENERAL patterns from context.

Inspired by: Masked language modeling (BERT), Denoising autoencoders,
Electra (replace-token detection), and data augmentation.
"""
import sys, math, time, random, json, os, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id
VOCAB_SIZE = tok.vocab_size

from model import LeetCodeFormer, configs
device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Data — mix of basic patterns and LeetCode solutions
# =====================================================================

BASIC = [
    "def add(a,b): return a+b", "def sub(a,b): return a-b", "def mul(a,b): return a*b",
    "def div(a,b): return None if b==0 else a/b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)", "def is_even(n): return n%2==0",
    "def is_prime(n):\n    if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
    "def rev(s): return s[::-1]", "def avg(l): return sum(l)/len(l) if l else 0",
    "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
    "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b):\n    try: return a/b\n    except: return None",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def max_of_two(a,b): return a if a>b else b",
    "def single_number(nums): r=0\nfor n in nums: r^=n\nreturn r",
]

LEETCODE = [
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
    "def climb_stairs(n):\n    if n<=2: return n\n    a,b=1,2\n    for _ in range(3,n+1): a,b=b,a+b\n    return b",
    "def is_anagram(s,t): return sorted(s)==sorted(t)",
]

# Expand LeetCode with variants
leet_pool = LEETCODE.copy()
for sol in LEETCODE:
    for _ in range(8):
        s = sol
        for old,new in [('nums','arr'),('nums','data'),('target','k'),
                       ('seen','cache'),('res','out'),('cnt','freq')]:
            s = s.replace(old,new)
        leet_pool.append(s)

all_data = BASIC + leet_pool
print(f'Total training examples: {len(all_data)}')

# =====================================================================
# Noised batch maker
# =====================================================================

def make_noised_batch(bs, sl, noise_rate=0.1):
    """Create batch with random input corruption.
    
    1. Pick a random training example
    2. Encode it
    3. Randomly replace `noise_rate` fraction of INPUT tokens with random tokens
    4. The TARGET tokens stay uncorrupted (model must predict correct next token
       despite corrupted input)
    
    This prevents memorization because the input is different every step.
    """
    xs, ys = [], []
    for _ in range(bs):
        ex = random.choice(all_data)
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        
        x = torch.tensor(i[:sl])
        y = torch.tensor(i[1:sl+1])
        
        # Corrupt input tokens (but NOT the targets)
        if noise_rate > 0:
            noise_mask = torch.rand_like(x.float()) < noise_rate
            # Don't corrupt the first token (BOS)
            noise_mask[0] = False
            # Don't corrupt padding positions
            noise_mask = noise_mask & (x != pad)
            # Replace with random tokens
            random_tokens = torch.randint(1, VOCAB_SIZE, x.shape)
            x = torch.where(noise_mask, random_tokens, x)
        
        xs.append(x)
        ys.append(y)
    
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

# =====================================================================
# Model & Training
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

# =====================================================================
# Training with noise
# =====================================================================

N_STEPS = 30000
SEQ_LEN = 256
BATCH_SIZE = 8
NOISE_RATE = 0.1  # 10% input corruption

t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    # Cosine LR
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_noised_batch(BATCH_SIZE, SEQ_LEN, NOISE_RATE)
    _, loss = model(x, targets=y)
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
        
        # Also check how many generations are non-empty
        inp = torch.tensor([tok.encode("def two_sum(nums,target):\n", add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=80, temp=0.3, top_k=20)
        prefix = "def two_sum(nums,target):\n"
        gen = tok.decode(out[0].tolist())
        print(f'  >> Sample gen: "{gen[len(prefix):70]}"')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'\nFinal:')
final = evaluate()
print(f'\nFINAL: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v11_noise.pt')
with open('experiments/leetcodeformer/runs/v11_results.json', 'w') as f:
    json.dump({'method': 'input_noise', 'noise_rate': NOISE_RATE,
               'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print('Saved')
