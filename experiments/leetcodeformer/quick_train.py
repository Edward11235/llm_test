"""
quick_train.py — Train LeetCodeFormer directly on LeetCode problem-solution data.
Skips the basic pretrain Phase 1 and goes straight to what matters.
"""
import sys, math, time, random, json, torch, torch.nn.functional as F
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

# Generate LeetCode training data
train_data = generate_dataset(PROBLEM_TEMPLATES, n_per_template=30, var_mutate=True)
print(f'Training examples: {len(train_data)}')

SEQ_LEN = 512
BATCH_SIZE = 4
N_STEPS = 15000

# Create model
cfg = configs['leetcodeformer-20M']
model = LeetCodeFormer(cfg).to(device)
total_p = sum(p.numel() for p in model.parameters())
print(f'Model: {total_p:,} ({total_p/1e6:.2f}M)')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

# LeetCode eval problems (same as before)
LEETCODE_PROBLEMS = {
    "two_sum": "Given an array of integers nums and an integer target, return indices of the two numbers that add up to target.",
    "reverse_string": "Write a function that reverses a string.",
    "is_palindrome": "Given a string s, return true if it reads the same forwards and backwards.",
    "fizzbuzz": "Return an array of strings from 1 to n where multiples of 3 are Fizz, 5 are Buzz.",
    "contains_duplicate": "Given an array nums, return true if any value appears at least twice.",
    "is_power_of_three": "Given an integer n, return true if it is a power of three.",
    "missing_number": "Given an array nums containing n distinct numbers from 0 to n, find the missing one.",
    "first_unique_char": "Given a string s, find the first non-repeating character index.",
    "merge_sorted": "Merge two sorted arrays into one sorted array.",
    "max_subarray": "Find the contiguous subarray with the largest sum.",
}

def make_batch(bs, sl, data):
    xs, ys = [], []
    for _ in range(bs):
        ex, _ = random.choice(data)
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

def evaluate():
    model.eval()
    correct = 0
    for name, desc in LEETCODE_PROBLEMS.items():
        sig = f"def {name}({', '.join(['nums' if 'array' in d.lower() else 's' for d in [desc]][:1])}):"
        prompt = f"Problem: {desc}\nSolution:\n```python\n{sig}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=80, temp=0.3, top_k=20)
        gen = tok.decode(out[0].tolist())
        sol = gen[len(prompt):].split('```')[0].strip()
        
        ok = False
        if name == 'two_sum' and ('seen' in sol or 'dict' in sol or '{}' in sol): ok = True
        elif name == 'reverse_string' and ('[::-1]' in sol): ok = True
        elif name == 'is_palindrome' and ('isalnum' in sol or 'replace' in sol): ok = True
        elif name == 'fizzbuzz' and ('Fizz' in sol): ok = True
        elif name == 'contains_duplicate' and ('set' in sol or 'seen' in sol): ok = True
        elif name == 'is_power_of_three' and ('%' in sol): ok = True
        elif name == 'missing_number' and ('sum' in sol or 'len' in sol): ok = True
        elif name == 'first_unique_char' and ('count' in sol or 'get' in sol): ok = True
        elif name == 'merge_sorted' and ('while' in sol and 'append' in sol): ok = True
        elif name == 'max_subarray' and ('max_sum' in sol or 'cur_sum' in sol): ok = True
        
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'    [{name:25s}] {mk} {sol[:70]}')
    
    return correct

# ---- Training ----
t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    lr = 2e-4
    if step < 50: lr = 2e-4 * (step+1)/50
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-50)/(N_STEPS-50)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_batch(BATCH_SIZE, SEQ_LEN, train_data)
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
        print(f'  >> LeetCode: {score}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training complete: {N_STEPS} steps, {et:.0f}s')
print(f'Best loss: {best_loss:.4f}')
print(f'\nFinal evaluation:')
final = evaluate()
print(f'\n{"="*50}')
print(f'FINAL SCORE: {final}/10')

# Save
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/quick_model.pt')
with open('experiments/leetcodeformer/runs/quick_results.json', 'w') as f:
    json.dump({'steps': N_STEPS, 'best_loss': best_loss, 'score': final}, f)
print(f'Saved to experiments/leetcodeformer/runs/quick_model.pt')
