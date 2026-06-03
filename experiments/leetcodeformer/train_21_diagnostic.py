"""
train_21_diagnostic.py — Pure memorization test.

Train ONLY on the 10 evaluation solutions. If the model can't even
MEMORIZE these 10 specific examples, the architecture can't represent
the solution patterns at all.
If it CAN memorize them (loss → 0, generates them at test time),
then the issue is generalization, not representation.
"""
import sys, math, time, random, torch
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
# ONLY the 10 evaluation solutions
# =====================================================================

EVAL_SOLUTIONS = {
    "two_sum": "def two_sum(nums,target): seen={}\nfor i,num in enumerate(nums):\n    comp=target-num\n    if comp in seen: return[seen[comp],i]\n    seen[num]=i\nreturn[]",
    "contains_duplicate": "def contains_duplicate(nums): seen=set()\nfor n in nums:\n    if n in seen: return True\n    seen.add(n)\nreturn False",
    "missing_number": "def missing_number(nums): n=len(nums); return n*(n+1)//2-sum(nums)",
    "first_unique_char": "def first_unique_char(s): cnt={}\nfor c in s: cnt[c]=cnt.get(c,0)+1\nfor i,c in enumerate(s):\n    if cnt[c]==1: return i\nreturn-1",
    "reverse_string": "def reverse_string(s): return s[::-1]",
    "is_palindrome": "def is_palindrome(s):\n    s=''.join(c.lower()for c in s if c.isalnum())\n    return s==s[::-1]",
    "max_subarray": "def max_subarray(nums): ms=nums[0]; cs=nums[0]\nfor n in nums[1:]:\n    cs=max(n,cs+n); ms=max(ms,cs)\nreturn ms",
    "merge_sorted": "def merge_sorted(a,b): i=j=0; res=[]\nwhile i<len(a)and j<len(b):\n    if a[i]<b[j]: res.append(a[i]); i+=1\n    else: res.append(b[j]); j+=1\nres.extend(a[i:]); res.extend(b[j:])\nreturn res",
    "fizzbuzz": "def fizzbuzz(n): res=[]\nfor i in range(1,n+1):\n    if i%15==0: res.append('FizzBuzz')\n    elif i%3==0: res.append('Fizz')\n    elif i%5==0: res.append('Buzz')\n    else: res.append(str(i))\nreturn res",
    "is_power_of_three": "def is_power_of_three(n):\n    if n<=0: return False\n    while n%3==0: n//=3\n    return n==1",
}

# Generate variant: prompt → solution pairs
# We want the model to see: "def two_sum(nums,target):" → generate the body
train_pairs = []
for name, full_solution in EVAL_SOLUTIONS.items():
    sig = full_solution.split('\n')[0] + "\n"
    body = '\n'.join(full_solution.split('\n')[1:])
    train_pairs.append((sig, full_solution))

print(f'Training pairs: {len(train_pairs)}')
for sig, full in train_pairs:
    name = sig.split('(')[0].replace('def ', '').strip()
    print(f'  {name}: sig={len(sig)}B, full={len(full)}B')

# =====================================================================
# Model
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# Evaluation: same exact solutions we trained on
EVAL_PROMPTS = [(name, sol.split('\n')[0] + '\n') for name, sol in EVAL_SOLUTIONS.items()]

@torch.no_grad()
def evaluate(show_all=False):
    model.eval()
    correct_syntax = 0
    correct_algorithm = 0
    exact_match = 0
    
    for name, prompt in EVAL_PROMPTS:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        out = model.generate(inp, max_new=100, temp=0.1, top_k=5)
        gen = tok.decode(out[0].tolist())
        generated_body = gen[len(prompt):].strip()
        expected_body = '\n'.join(EVAL_SOLUTIONS[name].split('\n')[1:]).strip()
        
        # Check 1: exact match
        exact = (generated_body == expected_body)
        if exact: exact_match += 1
        
        # Check 2: syntax check
        import ast
        try:
            full_gen = prompt + generated_body
            ast.parse(full_gen)
            correct_syntax += 1
        except:
            pass
        
        # Check 3: keyword match
        ok = False
        if name == 'two_sum' and ('seen' in generated_body or 'complement' in generated_body): ok = True
        elif name == 'contains_duplicate' and ('seen' in generated_body or 'set(' in generated_body): ok = True
        elif name == 'missing_number' and ('//' in generated_body and 'sum' in generated_body): ok = True
        elif name == 'first_unique_char' and ('get(' in generated_body or 'cnt' in generated_body): ok = True
        elif name == 'reverse_string' and ('[::-1]' in generated_body): ok = True
        elif name == 'is_palindrome' and ('isalnum' in generated_body or 'alnum' in generated_body): ok = True
        elif name == 'max_subarray' and ('max_sum' in generated_body or 'mx' in generated_body): ok = True
        elif name == 'merge_sorted' and ('extend' in generated_body or ('while' in generated_body and 'append' in generated_body)): ok = True
        elif name == 'fizzbuzz' and ('Fizz' in generated_body and 'Buzz' in generated_body): ok = True
        elif name == 'is_power_of_three' and ('%' in generated_body and '//' in generated_body): ok = True
        
        if ok: correct_algorithm += 1
        
        if show_all or (step % 5000 == 0):
            em = "✓" if exact else "✗"
            sk = "✓" if ok else "✗"
            print(f'  [{name:20s}] EM={em} Alg={sk} gen="{generated_body[:60]}"')
    
    return correct_syntax, exact_match, correct_algorithm

# =====================================================================
# Training
# =====================================================================

N_STEPS = 30000
SEQ_LEN = 256
BATCH_SIZE = 8
t0 = time.time()
best_loss = float('inf')

print('\nDiagnostic: Memoization test (train on eval solutions only)')
print(f'{N_STEPS} steps on {len(train_pairs)} examples\n')

for step in range(N_STEPS):
    if step < 100: lr = 3e-4 * (step+1)/100
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        sig, full = random.choice(train_pairs)
        ex = full  # Train on the full function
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
    
    if loss.item() < best_loss: best_loss = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        syn, exact, alg = evaluate(show_all=True)
        print(f'Step {step}: loss={loss.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        print(f'  Syntax={syn}/10, ExactMatch={exact}/10, Algorithm={alg}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'DIAGNOSTIC RESULT')
print(f'{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'\nIf model CANNOT memorize 10 specific solutions:')
print('  → Issue is representational capacity (model can\'t encode these patterns)')
print(f'If model CAN memorize them (exact match > 0):')
print('  → Issue is generalization (model can memorize but not generalize)')
print(f'\nFinal:')
syn, exact, alg = evaluate(show_all=True)
print(f'\nSyntax valid: {syn}/10')
print(f'Exact match: {exact}/10')
print(f'Algorithm match: {alg}/10')
