"""
train_v12_distill.py — Knowledge distillation: 50M teacher → 20M student.

Previous attempts train from scratch on raw text. The model memorizes tokens
but doesn't learn patterns. Knowledge distillation fixes this by having a
LARGER teacher model generate soft targets — the student learns from the
teacher's probability distribution, which encodes which tokens are plausible
alternates (not just the one correct token).

This gives the student MUCH more signal per training example.
"""
import sys, math, time, random, json, os, torch, torch.nn.functional as F
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id
V = tok.vocab_size

from model import LeetCodeFormer, configs as student_configs
device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Training data
# =====================================================================

ALL_DATA = [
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
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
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
    "def even_list(n): return [i for i in range(n) if i%2==0]",
]

# Expand with mutations
all_expanded = []
for ex in ALL_DATA:
    all_expanded.append(ex)
    for _ in range(5):
        s = ex
        for old,new in [('nums','arr'),('nums','data'),('target','k'),
                       ('seen','cache'),('res','out'),('cnt','freq')]:
            s = s.replace(old,new)
        all_expanded.append(s)
random.shuffle(all_expanded)
print(f'Training data: {len(all_expanded)} examples')

# =====================================================================
# Build teacher model (50M params)
# =====================================================================

class TeacherConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

teacher_cfg = TeacherConfig(
    vocab_size=8192, d_model=640, d_ff=2560,
    n_layers=8, n_heads=10, n_kv_heads=5,
    max_seq_len=1024, dropout=0.1,
    ffn_type='swiglu', cp_rank=64,
    share_embeddings=True,
)

teacher = LeetCodeFormer(teacher_cfg).to(device)
t_params = sum(p.numel() for p in teacher.parameters())
print(f'Teacher: {t_params:,} ({t_params/1e6:.2f}M)')

# Check if teacher fits
x_test = torch.randint(0, V, (2, 256)).to(device)
try:
    with torch.no_grad():
        _ = teacher(x_test)
    print('Teacher forward OK')
except RuntimeError as e:
    print(f'Teacher OOM: {e}')
    # Fall back to smaller teacher
    teacher_cfg = TeacherConfig(
        vocab_size=8192, d_model=576, d_ff=2304,
        n_layers=6, n_heads=9, n_kv_heads=3,
        max_seq_len=1024, dropout=0.1,
        ffn_type='swiglu', cp_rank=64,
        share_embeddings=True,
    )
    teacher = LeetCodeFormer(teacher_cfg).to(device)
    t_params = sum(p.numel() for p in teacher.parameters())
    print(f'Fallback teacher: {t_params:,} ({t_params/1e6:.2f}M)')

# =====================================================================
# Train teacher
# =====================================================================

print('\n=== Training Teacher ===')
teacher_opt = torch.optim.AdamW(teacher.parameters(), lr=2e-4, weight_decay=0.01)
T_STEPS = 15000
t0 = time.time()

for step in range(T_STEPS):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(T_STEPS-100)))/2)
    for g in teacher_opt.param_groups: g['lr'] = lr
    
    teacher.train()
    xs, ys = [], []
    for _ in range(4):  # smaller batch for teacher
        ex = random.choice(all_expanded)
        i = tok.encode(ex, add_bos=True)
        if len(i) > 257: i = i[:257]
        elif len(i) < 257: i = i + [pad] * (257 - len(i))
        xs.append(torch.tensor(i[:256]))
        ys.append(torch.tensor(i[1:257]))
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    _, loss = teacher(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
    teacher_opt.step()
    teacher_opt.zero_grad()
    
    if step % 5000 == 0:
        print(f'  step={step}: loss={loss.item():.4f}, time={time.time()-t0:.0f}s')

et = time.time() - t0
print(f'Teacher done: {T_STEPS} steps, {et:.0f}s, best_loss={loss.item():.4f}')

# =====================================================================
# Generate soft targets from teacher
# =====================================================================

print('\n=== Generating Soft Targets ===')
teacher.eval()

# For each training example, get teacher's logits
soft_data = []  # (input_tokens, soft_target_logits)
all_encoded = []

for ex in all_expanded:
    i = tok.encode(ex, add_bos=True)
    if len(i) > 257: i = i[:257]
    elif len(i) < 257: i = i + [pad] * (257 - len(i))
    all_encoded.append(i)

print(f'Encoded {len(all_encoded)} examples')

# =====================================================================
# Train student with distillation
# =====================================================================

print('\n=== Training Student (Distillation) ===')
student = LeetCodeFormer(student_configs['leetcodeformer-20M']).to(device)
s_params = sum(p.numel() for p in student.parameters())
print(f'Student: {s_params:,} ({s_params/1e6:.2f}M)')

student_opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.01)
D_STEPS = 20000
temp = 4.0  # softmax temperature for distillation

t0 = time.time()

for step in range(D_STEPS):
    lr = 3e-4
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(D_STEPS-100)))/2)
    for g in student_opt.param_groups: g['lr'] = lr
    
    # Pick a batch
    batch_enc = random.choices(all_encoded, k=4)
    xs, ys = [], []
    for enc in batch_enc:
        xs.append(torch.tensor(enc[:256]))
        ys.append(torch.tensor(enc[1:257]))
    
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    # Student forward
    student_logits = student(x)
    
    # Get teacher soft targets (with temperature)
    with torch.no_grad():
        teacher_logits = teacher(x)
    
    # Distillation loss:
    # 1. KL divergence between student and teacher SOFTMAX (temp-scaled)
    # 2. Standard CE loss with hard targets (for correctness)
    student_soft = F.log_softmax(student_logits / temp, dim=-1)
    teacher_soft = F.softmax(teacher_logits / temp, dim=-1)
    kl_loss = F.kl_div(student_soft.view(-1, V), teacher_soft.view(-1, V), 
                       reduction='batchmean') * (temp ** 2)
    
    ce_loss = F.cross_entropy(student_logits.view(-1, V), y.view(-1), ignore_index=-1)
    
    # Combined loss
    loss = 0.7 * kl_loss + 0.3 * ce_loss
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    student_opt.step()
    student_opt.zero_grad()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'  step={step}: loss={loss.item():.4f} (kl={kl_loss.item():.4f}, ce={ce_loss.item():.4f}), time={et:.0f}s')

et = time.time() - t0
print(f'Student (distilled) done: {D_STEPS} steps, {et:.0f}s')

# =====================================================================
# Evaluate student
# =====================================================================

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

print(f'\n{"="*50}')
print('STUDENT EVALUATION')
print(f'{"="*50}')

student.eval()
for t, k in [(0.1,10),(0.2,20),(0.3,20),(0.4,30),(0.5,40)]:
    correct = 0
    for name, prompt in EVAL:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = student.generate(inp, max_new=100, temp=t, top_k=k)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        if rule(sol): correct += 1
    print(f'  t={t}, top_k={k}: {correct}/10')
    # Show first generation
    if correct > 0:
        print(f'    Sample: "{sol[:80]}"')

# Also evaluate teacher for comparison
print(f'\n{"="*50}')
print('TEACHER EVALUATION')
print(f'{"="*50}')
teacher.eval()
for t, k in [(0.3,20)]:
    correct = 0
    for name, prompt in EVAL:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = teacher.generate(inp, max_new=100, temp=t, top_k=k)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        if rule(sol): correct += 1
    print(f'  Teacher: {correct}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(student.state_dict(), 'experiments/leetcodeformer/runs/v12_student.pt')
torch.save(teacher.state_dict(), 'experiments/leetcodeformer/runs/v12_teacher.pt')
print('\nSaved')
