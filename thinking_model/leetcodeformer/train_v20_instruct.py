"""
train_v20_instruction.py — Train on the dataset's native instruction format.

The LeetCodeDataset has 'query' and 'response' fields with proper
instruction format:
  "You are an expert Python programmer...
   ### Question: {problem_description}
   ### Solution: {code}"

I've been extracting raw code and ignoring this format.
Training on instruction format means the model learns the FULL mapping
from problem description → solution, not just function completion.
"""
import sys, os, json, math, time, random, torch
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
# Process dataset in native format
# =====================================================================
print('Loading dataset...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

# Keep 10 problems for evaluation (same ones we've been testing)
EVAL_NAMES = {'two-sum', 'contains-duplicate', 'missing-number', 
              'first-unique-character', 'reverse-string', 'palindrome-number',
              'maximum-subarray', 'merge-sorted-array', 'fizz-buzz', 'power-of-three'}

train_examples = []
test_examples = []

for ex in ds:
    task_id = ex['task_id']
    # Use the raw query/response format
    text = ex['query'] + '\n' + ex['response']
    
    if task_id in EVAL_NAMES:
        test_examples.append(text)
    else:
        train_examples.append(text)

print(f'Train: {len(train_examples)}, Test: {len(test_examples)}')

# =====================================================================
# Also add the original basic patterns in their format
# =====================================================================
BASICS = [
    "def add(a,b): return a+b", "def sub(a,b): return a-b", "def mul(a,b): return a*b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_prime(n):\n    if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
    "def rev(s): return s[::-1]", "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b):\n    try: return a/b\n    except: return None",
]

for b in BASICS:
    train_examples.append(b)

random.shuffle(train_examples)
print(f'Total train: {len(train_examples)}')

# =====================================================================
# Model & Training
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

N_STEPS = 30000
SEQ_LEN = 512  # longer for instruction format
BATCH_SIZE = 4  # smaller due to longer seqs
t0 = time.time()
best_loss = float('inf')

# Evaluation on our standard test set
EVAL_PROBLEMS = [
    ("two_sum", "def two_sum(nums, target):\n"),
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

def evaluate():
    model.eval()
    correct = 0
    for name, prompt in EVAL_PROBLEMS:
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        
        ok = False
        if name == 'two_sum' and ('seen' in sol or 'complement' in sol): ok = True
        elif name == 'contains_duplicate' and ('seen' in sol or 'set(' in sol): ok = True
        elif name == 'missing_number' and ('//' in sol and 'sum' in sol): ok = True
        elif name == 'first_unique_char' and ('get(' in sol or 'cnt' in sol): ok = True
        elif name == 'reverse_string' and ('[::-1]' in sol): ok = True
        elif name == 'is_palindrome' and ('isalnum' in sol or 'alnum' in sol): ok = True
        elif name == 'max_subarray' and ('max_sum' in sol or 'mx' in sol): ok = True
        elif name == 'merge_sorted' and ('extend' in sol or ('while' in sol and 'append' in sol)): ok = True
        elif name == 'fizzbuzz' and ('Fizz' in sol and 'Buzz' in sol): ok = True
        elif name == 'is_power_of_three' and ('%' in sol and '//' in sol): ok = True
        
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'  [{name:25s}] {mk} {sol[:70]}')
    return correct

for step in range(N_STEPS):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(train_examples)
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
        print(f'\nStep {step}: loss={loss.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        s = evaluate()
        print(f'  >> Score: {s}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'Format: Native instruction (query → response)')
print(f'Train examples: {len(train_examples)}')
print(f'\nFinal:')
final = evaluate()
print(f'\nFINAL: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v20_instruct.pt')
with open('experiments/leetcodeformer/runs/v20_results.json', 'w') as f:
    json.dump({'format': 'native_instruction', 'train_examples': len(train_examples),
               'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print('Saved')
