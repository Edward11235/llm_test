"""
train_v14_real_data.py — Train on the REAL LeetCodeDataset from HuggingFace.
2,641 problems with actual solutions and test cases.
"""
import sys, math, time, random, json, os, torch, ast, re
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
# Load dataset
# =====================================================================
print('Loading LeetCodeDataset...')
ds = load_dataset('newfacade/LeetCodeDataset')
train_raw = ds['train']
test_raw = ds['test']
print(f'Train: {len(train_raw)}, Test: {len(test_raw)}')

# =====================================================================
# Format data for our model (extract clean function definitions)
# =====================================================================

def extract_function(completion):
    """Extract the key function from a LeetCode solution.
    
    Input: class Solution:\n    def twoSum(self, nums, target):\n        ...
    Output: def two_sum(nums, target):\n    ...
    """
    # Find the method definition
    match = re.search(r'def\s+(\w+)\(self,\s*(.*?)\):', completion)
    if not match:
        # Try without self
        match = re.search(r'def\s+(\w+)\((.*?)\):', completion)
    if not match:
        return None
    
    func_name = match.group(1)
    params = match.group(2)
    
    # Get indented body
    lines = completion.split('\n')
    start_line = None
    body_lines = []
    
    for i, line in enumerate(lines):
        if 'def ' + func_name in line and i + 1 < len(lines):
            start_line = i + 1
            break
    
    if start_line is None:
        return None
    
    # Get body (lines with more indentation than the def line)
    def_indent = len(lines[start_line - 1]) - len(lines[start_line - 1].lstrip())
    for line in lines[start_line:]:
        if line.strip() and len(line) - len(line.lstrip()) > def_indent:
            body_lines.append(line)
        elif line.strip() and len(line) - len(line.lstrip()) <= def_indent and body_lines:
            break
    
    if not body_lines:
        return None
    
    body = '\n'.join(body_lines)
    # Remove the extra 4-space indent from class method
    body = '\n'.join(line[4:] if line.startswith('    ') else line for line in body.split('\n'))
    
    # Build clean function
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    clean_sig = f'def {snake_name}({params}):'
    return f'{clean_sig}\n{body}'


def format_training_data(completion, problem_desc):
    """Format for our model: just the function definition (raw code format)."""
    func = extract_function(completion)
    if func:
        return func
    # Fallback: use raw completion as-is
    return completion


# Process training data
print('Processing training data...')
train_data = []
errors = 0
for i, example in enumerate(train_raw):
    try:
        func = format_training_data(example['completion'], example['problem_description'])
        if func and len(func) > 10:  # at least 10 chars = meaningful
            train_data.append(func)
    except:
        errors += 1

print(f'Processed {len(train_data)} training examples ({errors} errors)')

# =====================================================================
# Train the model
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
total_p = sum(p.numel() for p in model.parameters())
print(f'Model: {total_p:,} ({total_p/1e6:.2f}M)')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

N_STEPS = 30000
SEQ_LEN = 256
BATCH_SIZE = 8
t0 = time.time()
best_loss = float('inf')

# Evaluation
EVAL = [
    ("two_sum", "def two_sum(nums, target):\n"),
    ("contains_duplicate", "def contains_duplicate(nums):\n"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):\n"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):\n"),
    ("max_subarray", "def max_subarray(nums):\n"),
    ("merge_sorted", "def merge_sorted(a, b):\n"),
    ("fizzbuzz", "def fizzbuzz(n):\n"),
    ("is_power_of_three", "def is_power_of_three(n):\n"),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s or 'cache' in s or 'lookup' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s or 'cache' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'count' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'best' in s or 'mx' in s,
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

for step in range(N_STEPS):
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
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
print(f'\nFINAL: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v14_real.pt')
print('Saved')
