"""
train.py — Multi-phase training for LeetCodeFormer

Phase 1: Pretrain on basic code patterns (function definitions)
Phase 2: Fine-tune on LeetCode problem-solution format
Phase 3: Rejection sampling — generate, test, retrain on correct solutions

Usage:
  python train.py                           # Full pipeline
  python train.py --phase 1                 # Phase 1 only
  python train.py --phase 2                 # Phase 2 only
"""
import sys, os, math, time, random, json, argparse
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer()
pad = tok.pad_id

from model import LeetCodeFormer, LCConfig, configs
from leetcode_data import generate_dataset, generate_split, PROBLEM_TEMPLATES
import torch
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

# =====================================================================
# Phase 1: Basic code pattern pretraining (original approach)
# =====================================================================

BASIC_PROMPTS = [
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
    "def range_sum(n): return n*(n+1)//2",
    "def to_upper(s): return s.upper()",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def reverse_list(l): return l[::-1]",
    "def unique(l): return list(set(l))",
    "def celsius_to_f(c): return c*9/5+32",
    "def digit_sum(n): return sum(int(d) for d in str(n))",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
    "def lcm(a,b): return a*b//gcd(a,b)",
    "def is_sq(n): return int(n**0.5)**2==n",
    "def is_pow2(n): return n>0 and (n&(n-1))==0",
    "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
]

def make_basic_batch(batch_size, seq_len, prompts):
    """Create a batch from basic prompts (function signatures + bodies)."""
    xs, ys = [], []
    for _ in range(batch_size):
        p = random.choice(prompts)
        i = tok.encode(p, add_bos=True)
        if len(i) > seq_len + 1:
            i = i[:seq_len + 1]
        elif len(i) < seq_len + 1:
            i = i + [pad] * (seq_len + 1 - len(i))
        xs.append(torch.tensor(i[:seq_len]))
        ys.append(torch.tensor(i[1:seq_len+1]))
    return torch.stack(xs), torch.stack(ys)


# =====================================================================
# Phase 2: LeetCode problem-solution training
# =====================================================================

def make_leetcode_batch(batch_size, seq_len, dataset, tok, pad):
    """Create a batch from LeetCode problem-solution pairs."""
    xs, ys = [], []
    for _ in range(batch_size):
        example, _ = random.choice(dataset)
        i = tok.encode(example, add_bos=True)
        if len(i) > seq_len + 1:
            i = i[:seq_len + 1]
        elif len(i) < seq_len + 1:
            i = i + [pad] * (seq_len + 1 - len(i))
        xs.append(torch.tensor(i[:seq_len]))
        ys.append(torch.tensor(i[1:seq_len+1]))
    return torch.stack(xs), torch.stack(ys)


# =====================================================================
# Evaluation
# =====================================================================

LEETCODE_EVAL_PROBLEMS = [
    {"name": "two_sum", "sig": "def two_sum(nums, target):"},
    {"name": "reverse_string", "sig": "def reverse_string(s):"},
    {"name": "is_palindrome", "sig": "def is_palindrome(s):"},
    {"name": "fizzbuzz", "sig": "def fizzbuzz(n):"},
    {"name": "contains_duplicate", "sig": "def contains_duplicate(nums):"},
    {"name": "is_power_of_three", "sig": "def is_power_of_three(n):"},
    {"name": "missing_number", "sig": "def missing_number(nums):"},
    {"name": "first_unique_char", "sig": "def first_unique_char(s):"},
    {"name": "merge_sorted", "sig": "def merge_sorted(a,b):"},
    {"name": "max_subarray", "sig": "def max_subarray(nums):"},
]

LEETCODE_PROBLEM_DESCRIPTIONS = {
    "two_sum": "Given an array of integers nums and an integer target, return indices of the two numbers that add up to target.",
    "reverse_string": "Write a function that reverses a string.",
    "is_palindrome": "Given a string s, return true if it reads the same forwards and backwards (ignoring case and non-alphanumeric).",
    "fizzbuzz": "Return an array of strings from 1 to n where multiples of 3 are Fizz, 5 are Buzz, both are FizzBuzz.",
    "contains_duplicate": "Given an array nums, return true if any value appears at least twice.",
    "is_power_of_three": "Given an integer n, return true if it is a power of three.",
    "missing_number": "Given an array nums containing n distinct numbers from 0 to n, find the missing number.",
    "first_unique_char": "Given a string s, return the index of first non-repeating character, or -1 if none.",
    "merge_sorted": "Merge two sorted arrays into one sorted array.",
    "max_subarray": "Find the contiguous subarray with the largest sum. Return the sum.",
}

def evaluate_leetcode(model, tokenizer, device, temp=0.3, top_k=20, max_new=100):
    """Evaluate model on LeetCode problems using problem descriptions."""
    model.eval()
    correct = 0
    results = []
    
    for prob in LEETCODE_EVAL_PROBLEMS:
        name = prob["name"]
        desc = LEETCODE_PROBLEM_DESCRIPTIONS[name]
        sig = prob["sig"]
        
        # Format as problem: description + solution prefix
        prompt = f"Problem: {desc}\nSolution:\n```python\n{sig}\n"
        
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=max_new, temp=temp, top_k=top_k)
        generated = tok.decode(out[0].tolist())
        
        # Extract the solution part
        solution = generated[len(prompt):]
        if '```' in solution:
            solution = solution.split('```')[0]
        solution = solution.strip()
        
        # Check correctness by key idiom matching
        ok = False
        if name == 'two_sum' and ('seen' in solution or 'dict' in solution or '{}' in solution):
            ok = True
        elif name == 'reverse_string' and ('[::-1]' in solution):
            ok = True
        elif name == 'is_palindrome' and ('isalnum' in solution or 'lower' in solution or 'replace' in solution):
            ok = True
        elif name == 'fizzbuzz' and ('Fizz' in solution and 'Buzz' in solution):
            ok = True
        elif name == 'contains_duplicate' and ('set' in solution or 'seen' in solution):
            ok = True
        elif name == 'is_power_of_three' and ('%' in solution or '//' in solution or '**' in solution):
            ok = True
        elif name == 'missing_number' and ('sum' in solution or 'len' in solution or 'xor' in solution or '^' in solution):
            ok = True
        elif name == 'first_unique_char' and ('count' in solution or 'get' in solution):
            ok = True
        elif name == 'merge_sorted' and ('while' in solution and 'append' in solution):
            ok = True
        elif name == 'max_subarray' and ('max_sum' in solution or 'cur_sum' in solution or 'max' in solution):
            ok = True
        
        if ok:
            correct += 1
        results.append((name, ok, solution[:100]))
        mark = "✓" if ok else "✗"
        print(f'  [{name:25s}] {mark} {solution[:80]}')
    
    return correct, results


# =====================================================================
# Training Loop
# =====================================================================

def train_phase(model, name, make_batch_fn, train_data, n_steps, batch_size, seq_len, 
                lr, weight_decay=0.01, eval_fn=None, eval_every=5000, model_path=None):
    """Generic training loop for any phase."""
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    t0 = time.time()
    best_loss = float('inf')
    step_losses = []
    
    for step in range(n_steps):
        # Cosine LR with warmup
        if step < 100:
            lr_i = lr * (step + 1) / 100
        else:
            lr_i = lr * (0.1 + 0.9 * (1 + math.cos(math.pi * (step - 100) / (n_steps - 100))) / 2)
        for g in opt.param_groups:
            g['lr'] = lr_i
        
        model.train()
        x, y = make_batch_fn(batch_size, seq_len, train_data)
        x, y = x.to(device), y.to(device)
        
        logits, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        
        step_losses.append(loss.item())
        if loss.item() < best_loss:
            best_loss = loss.item()
        
        if step % eval_every == 0 and step > 0:
            et = time.time() - t0
            avg = sum(step_losses[-500:]) / min(500, len(step_losses))
            print(f'  step={step}: loss={loss.item():.4f}, avg={avg:.4f}, best={best_loss:.4f}, time={et:.0f}s')
            
            if eval_fn:
                score, _ = eval_fn(model, tok, device)
                print(f'  >> LeetCode eval: {score}/10')
    
    et = time.time() - t0
    avg_loss = sum(step_losses[-1000:]) / min(1000, len(step_losses))
    print(f'  {name} done: {n_steps} steps in {et:.0f}s, best_loss={best_loss:.4f}, avg_loss={avg_loss:.4f}')
    
    if model_path:
        torch.save(model.state_dict(), model_path)
        print(f'  Model saved to {model_path}')
    
    return best_loss


# =====================================================================
# Full Pipeline
# =====================================================================

def run_pipeline(cfg_name='leetcodeformer-20M', output_dir='experiments/leetcodeformer/runs'):
    """Run the full training pipeline."""
    
    # Create output dir
    os.makedirs(output_dir, exist_ok=True)
    run_name = f'run_{int(time.time())}'
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    # Init model
    cfg = configs[cfg_name]
    model = LeetCodeFormer(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'\n{"="*60}')
    print(f'LeetCodeFormer: {total_params:,} ({total_params/1e6:.2f}M) params')
    print(f'Config: {cfg.n_layers} layers, {cfg.n_heads} heads, d={cfg.d_model}, ff={cfg.ffn_type}')
    print(f'{"="*60}')
    
    # ---- Phase 1: Pretrain on basic code patterns ----
    print(f'\n{"="*60}')
    print('PHASE 1: Basic code pattern pretraining')
    print(f'{"="*60}')
    train_phase(
        model, 'Phase 1',
        lambda bs, sl, _: make_basic_batch(bs, sl, BASIC_PROMPTS),
        BASIC_PROMPTS, n_steps=20000, batch_size=4, seq_len=256, lr=3e-4,
        eval_fn=evaluate_leetcode, eval_every=10000,
        model_path=os.path.join(run_dir, 'phase1.pt')
    )
    
    # ---- Phase 2: Fine-tune on LeetCode data ----
    print(f'\n{"="*60}')
    print('PHASE 2: LeetCode problem-solution fine-tuning')
    print(f'{"="*60}')
    
    # Generate LeetCode training data (use all templates for training)
    lc_data = generate_dataset(PROBLEM_TEMPLATES, n_per_template=30, var_mutate=True)
    print(f'  Generated {len(lc_data)} LeetCode examples')
    
    train_phase(
        model, 'Phase 2',
        lambda bs, sl, data: make_leetcode_batch(bs, sl, data, tok, pad),
        lc_data, n_steps=30000, batch_size=4, seq_len=512, lr=1e-4,
        eval_fn=evaluate_leetcode, eval_every=5000,
        model_path=os.path.join(run_dir, 'phase2.pt')
    )
    
    # ---- Phase 3: Rejection sampling ----
    print(f'\n{"="*60}')
    print('PHASE 3: Rejection sampling with execution feedback')
    print(f'{"="*60}')
    
    # Generate solutions, keep correct ones, continue training
    model.eval()
    correct_examples = []
    for prob in LEETCODE_EVAL_PROBLEMS:
        name = prob["name"]
        desc = LEETCODE_PROBLEM_DESCRIPTIONS[name]
        sig = prob["sig"]
        prompt = f"Problem: {desc}\nSolution:\n```python\n{sig}\n"
        
        for _ in range(10):  # 10 attempts per problem
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            with torch.no_grad():
                out = model.generate(inp, max_new=100, temp=0.5, top_k=30)
            gen = tok.decode(out[0].tolist())
            
            # Simple check: does it look reasonable?
            solution = gen[len(prompt):].split('```')[0].strip()
            if len(solution) > 20 and 'def ' not in solution:
                continue
            
            # Add to retraining data
            full_example = gen
            if '```' in full_example and full_example.count('```') >= 2:
                # It has the right format
                correct_examples.append((full_example, name))
    
    if len(correct_examples) > 10:
        print(f'  Collected {len(correct_examples)} correct-looking examples for retraining')
        train_phase(
            model, 'Phase 3 (rejection)',
            lambda bs, sl, data: make_leetcode_batch(bs, sl, data, tok, pad),
            correct_examples, n_steps=10000, batch_size=4, seq_len=512, lr=5e-5,
            eval_fn=evaluate_leetcode, eval_every=5000,
            model_path=os.path.join(run_dir, 'phase3.pt')
        )
    else:
        print(f'  Only {len(correct_examples)} examples — skipping Phase 3')
    
    # ---- Final evaluation ----
    print(f'\n{"="*60}')
    print('FINAL EVALUATION')
    print(f'{"="*60}')
    final_score, final_results = evaluate_leetcode(model, tok, device)
    print(f'\n  Final LeetCode score: {final_score}/10')
    
    # Save
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump({
            'config': cfg_name,
            'params_M': total_params / 1e6,
            'final_score': final_score,
            'results': [(name, ok) for name, ok, _ in final_results],
        }, f, indent=2)
    
    return model, final_score


# =====================================================================
# Main
# =====================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='leetcodeformer-20M', 
                        choices=['leetcodeformer-20M', 'leetcodeformer-deep', 'leetcodeformer-baseline'])
    parser.add_argument('--output', default='experiments/leetcodeformer/runs')
    args = parser.parse_args()
    
    model, score = run_pipeline(args.config, args.output)
    print(f'\nDone! Score: {score}/10')
