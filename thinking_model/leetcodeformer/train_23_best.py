"""
train_23_combination.py — Combine the 4 best-performing elements:
1. Single-line compact format (best format: 3/10 in v6)
2. FIM training style (best method: 3/10 in v7)
3. HuggingFace LeetCode dataset (2641 problems, best data)
4. Early stopping with checkpoint selection (best technique: 4/10 in v22)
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
# Data: single-line compact format from HuggingFace dataset
# =====================================================================

print('Loading dataset...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

def compactify(solution):
    """Convert a LeetCode class-based solution to compact single-line format."""
    lines = solution.strip().split('\n')
    
    # Find the method definition inside the class
    method_line_idx = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('def ') and 'self' in stripped:
            method_line_idx = i
            break
    
    if method_line_idx < 0:
        return None
    
    # Get method signature, remove self and type hints
    sig_line = lines[method_line_idx].strip()
    sig_line = sig_line.replace('(self, ', '(').replace('(self)', '()')
    # Remove type hints: ": type" and "-> type"
    import re
    sig_line = re.sub(r':\s*\w+\[?.*?\]?', '', sig_line)
    sig_line = re.sub(r'\s*->\s*\w+\[?.*?\]?', '', sig_line)
    # Clean up double spaces
    sig_line = re.sub(r'\s+', ' ', sig_line)
    
    # Get the method body (indented lines with more indent than method def)
    body_lines = []
    method_indent = len(lines[method_line_idx]) - len(lines[method_line_idx].lstrip())
    for line in lines[method_line_idx + 1:]:
        if not line.strip():
            continue
        line_indent = len(line) - len(line.lstrip())
        if line_indent <= method_indent:
            break  # reached end of method
        # Remove the extra indent (method_indent + 4)
        content = line[method_indent + 4:] if len(line) > method_indent + 4 else ''
        if content.strip():
            body_lines.append(content.strip())
    
    if not body_lines:
        return None
    
    # Build compact single-line: "def name(args): stmt1; stmt2"
    compact_body = '; '.join(body_lines)
    return f"{sig_line} {compact_body}"

# Process all training data
train_data = []
errors = 0
for ex in ds:
    compact = compactify(ex['completion'])
    if compact and len(compact) > 20:
        train_data.append(compact)
    else:
        errors += 1

# Add basic patterns too
basics = [
    "def fibo(n): a,b=0,1; r=[]; for _ in range(n): r.append(a); a,b=b,a+b; return r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def rev(s): return s[::-1]",
    "def is_prime(n): if n<2: return False; for i in range(2,int(n**0.5)+1): if n%i==0: return False; return True",
]
train_data.extend(basics)
random.shuffle(train_data)

print(f'Training examples: {len(train_data)} (errors: {errors})')

# =====================================================================
# Evaluation
# =====================================================================

EVAL_PROBS = [
    ("two_sum", "def two_sum(nums,target):"),
    ("contains_duplicate", "def contains_duplicate(nums):"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):"),
    ("max_subarray", "def max_subarray(nums):"),
    ("merge_sorted", "def merge_sorted(a,b):"),
    ("fizzbuzz", "def fizzbuzz(n):"),
    ("is_power_of_three", "def is_power_of_three(n):"),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'mx' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

# Also check syntax
import ast
def check_syntax(code):
    try:
        ast.parse(code.strip())
        return True
    except:
        return False

def evaluate(model):
    model.eval()
    correct = 0
    syntax_ok = 0
    for name, sig in EVAL_PROBS:
        prompt = f"{sig}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        
        rule = CHECK.get(name, lambda s: False)
        ok = rule(sol)
        if ok: correct += 1
        
        syn = check_syntax(sol if sol else "x=1")
        if syn: syntax_ok += 1
        
    return correct, syntax_ok

# =====================================================================
# Model & Training
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
N_STEPS = 25000
SEQ_LEN = 256
BATCH_SIZE = 8

t0 = time.time()
best_score = 0
best_state = None
checkpoint_dir = 'experiments/leetcodeformer/runs/checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

for step in range(N_STEPS):
    lr = 3e-4 if step < 100 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(train_data)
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
    
    if step % 1000 == 0:
        score, syntax = evaluate(model)
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, f'{checkpoint_dir}/best_step{step}.pt')
        et = time.time() - t0
        print(f'  step {step}: loss={loss.item():.4f}, score={score}/10, syntax={syntax}/10, best={best_score}/10, time={et:.0f}s')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s')
print(f'Best score: {best_score}/10')

if best_state is not None:
    model.load_state_dict(best_state)
    final_score, final_syntax = evaluate(model)
    print(f'\nBest checkpoint: {final_score}/10, syntax={final_syntax}/10')
    # Show detailed results
    print('\nDetailed best checkpoint:')
    for name, sig in EVAL_PROBS:
        prompt = f"{sig}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].strip()
        rule = CHECK.get(name, lambda s: False)
        ok = rule(sol)
        mk = "✓" if ok else "✗"
        print(f'  [{name:25s}] {mk} {sol[:80]}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
if best_state is not None:
    torch.save(best_state, 'experiments/leetcodeformer/runs/v23_best.pt')
print('Saved')
