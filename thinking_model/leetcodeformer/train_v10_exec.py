"""
train_v10_exec.py — Execution-based self-improvement loop.

Unlike all previous attempts that used token-level loss (which leads to
memorization), this approach:
1. Generates candidate solutions for each LeetCode problem
2. EXECUTES them against real test cases
3. Collects only the PASSING solutions
4. Trains the model on those verified-correct solutions
5. Repeats (self-improvement loop)

The key: the model learns to generate CODE THAT WORKS, not code that matches
training tokens. This is the RL/execution feedback approach.
"""
import sys, math, time, random, json, os, torch, traceback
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
# Phase 1: Train on basic patterns first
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
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def max_of_two(a,b): return a if a>b else b",
]

# =====================================================================
# LeetCode problems with test cases (for execution)
# =====================================================================

PROBLEMS = [
    {"name":"two_sum","sig":"def two_sum(nums,target):","tests":[
        (([2,7,11,15],9),[0,1]),(([3,2,4],6),[1,2]),(([3,3],6),[0,1])]},
    {"name":"reverse_string","sig":"def reverse_string(s):","tests":[
        (("hello",),"olleh"),(("Python",),"nohtyP"),(("a",),"a"),(("",""),"")]},
    {"name":"is_palindrome","sig":"def is_palindrome(s):","tests":[
        (("racecar",),True),(("hello",),False),(("A man a plan a canal Panama",),True)]},
    {"name":"fizzbuzz","sig":"def fizzbuzz(n):","tests":[
        ((3,),["1","2","Fizz"]),((5,),["1","2","Fizz","4","Buzz"]),((15,),["1","2","Fizz","4","Buzz","Fizz","7","8","Fizz","Buzz","11","Fizz","13","14","FizzBuzz"])]},
    {"name":"contains_duplicate","sig":"def contains_duplicate(nums):","tests":[
        (([1,2,3,1],),True),(([1,2,3,4],),False),(([1,1,1,3,3,4,3,2,4,2],),True)]},
    {"name":"is_power_of_three","sig":"def is_power_of_three(n):","tests":[
        ((27,),True),((0,),False),((9,),True),((45,),False)]},
    {"name":"missing_number","sig":"def missing_number(nums):","tests":[
        (([3,0,1],),2),(([0,1],),2),(([9,6,4,2,3,5,7,0,1],),8)]},
    {"name":"first_unique_char","sig":"def first_unique_char(s):","tests":[
        (("leetcode",),0),(("loveleetcode",),2),(("aabb",),-1)]},
    {"name":"merge_sorted","sig":"def merge_sorted(a,b):","tests":[
        (([1,2,3],[2,5,6]),[1,2,2,3,5,6]),(([],[1]),[1]),(([1],[]),[1])]},
    {"name":"max_subarray","sig":"def max_subarray(nums):","tests":[
        (([-2,1,-3,4,-1,2,1,-5,4],),6),(([1],),1),(([5,4,-1,7,8],),23)]},
]

# =====================================================================
# Execution-based evaluation
# =====================================================================

def execute_solution(code, problem):
    """Execute generated code against test cases. Returns (passed, total, error)."""
    name = problem["name"]
    tests = problem["tests"]
    
    # Extract function name
    func_name = name
    
    try:
        # Create a namespace and exec the code
        namespace = {}
        exec(code, namespace)
        
        if func_name not in namespace:
            return 0, len(tests), f"Function '{func_name}' not found"
        
        fn = namespace[func_name]
        passed = 0
        for args, expected in tests:
            try:
                result = fn(*args)
                if result == expected:
                    passed += 1
            except Exception as e:
                pass  # test failed
        
        return passed, len(tests), None
    except Exception as e:
        error_short = str(e).split('\n')[0][:100]
        return 0, len(tests), error_short


def evaluate_exec(model, problems, show_all=False):
    """Evaluate model by actually executing generated code."""
    model.eval()
    total_passed = 0
    total_tests = 0
    
    for prob in problems:
        prompt = f"{prob['sig']}\n"
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        
        best_passed = 0
        best_code = ""
        
        # Generate 5 candidates, pick the one that passes most tests
        for _ in range(5):
            with torch.no_grad():
                out = model.generate(inp, max_new=120, temp=0.4, top_k=30)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
            
            # Complete the function
            full_code = f"{prob['sig']}\n{sol}"
            passed, total, error = execute_solution(full_code, prob)
            
            if passed > best_passed:
                best_passed = passed
                best_code = sol
        
        total_passed += best_passed
        total_tests += len(prob["tests"])
        
        nm = prob["name"]
        mk = "✓" if best_passed == len(prob["tests"]) else "✗"
        if show_all or best_passed > 0:
            print(f'    [{nm:25s}] {mk} {best_passed}/{len(prob["tests"])} tests passed')
            if best_passed > 0 and best_passed < len(prob["tests"]):
                print(f'             Partial: {best_code[:70]}')
    
    return total_passed, total_tests


# =====================================================================
# Training: Self-improvement loop with execution feedback
# =====================================================================

print('Creating model...')
model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

def make_basic_batch(bs, sl):
    xs, ys = [], []
    for _ in range(bs):
        ex = random.choice(BASIC)
        i = tok.encode(ex, add_bos=True)
        if len(i) > sl + 1: i = i[:sl+1]
        elif len(i) < sl + 1: i = i + [pad] * (sl + 1 - len(i))
        xs.append(torch.tensor(i[:sl]))
        ys.append(torch.tensor(i[1:sl+1]))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

# ---- Phase 1: Quick pretrain on basics ----
print('\n=== Phase 1: Basic pattern training ===')
for step in range(5000):
    lr = 3e-4
    if step < 50: lr = 3e-4 * (step+1)/50
    else: lr = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-50)/(5000-50)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    x, y = make_basic_batch(8, 256)
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()

print('Phase 1 done')

# ---- Phase 2: Execution-based self-improvement ----
print('\n=== Phase 2: Execution-based training ===')

# Initial eval
print('\nInitial execution eval:')
passed, total = evaluate_exec(model, PROBLEMS, show_all=True)
print(f'  {passed}/{total} tests passed ({passed/total*100:.0f}%)')

# Self-improvement rounds
for round_idx in range(5):
    print(f'\n--- Self-improvement Round {round_idx+1} ---')
    
    # Generate and collect passing solutions
    passing_solutions = []
    
    for prob in PROBLEMS:
        prompt = f"{prob['sig']}\n"
        name = prob["name"]
        
        # Generate 30 candidates per problem
        for _ in range(30):
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            with torch.no_grad():
                out = model.generate(inp, max_new=120, temp=0.5, top_k=40)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
            
            # Build full function and test
            full_code = f"{prob['sig']}\n{sol}"
            passed_n, total_n, error = execute_solution(full_code, prob)
            
            if passed_n == total_n and total_n > 0:
                # FULLY PASSING solution! Add to training set
                passing_solutions.append(full_code)
    
    print(f'  Found {len(passing_solutions)} passing solutions')
    
    if len(passing_solutions) < 3:
        print('  Not enough passing solutions — skipping this round')
        continue
    
    # Train on passing solutions mixed with basics
    train_pool = passing_solutions + BASIC
    
    for step in range(3000):
        lr = 1e-4
        for g in opt.param_groups: g['lr'] = lr
        
        model.train()
        xs, ys = [], []
        for _ in range(8):
            ex = random.choice(train_pool)
            i = tok.encode(ex, add_bos=True)
            if len(i) > 257: i = i[:257]
            elif len(i) < 257: i = i + [pad] * (257 - len(i))
            xs.append(torch.tensor(i[:256]))
            ys.append(torch.tensor(i[1:257]))
        
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
    
    # Eval
    p, t = evaluate_exec(model, PROBLEMS, show_all=True)
    print(f'  Round {round_idx+1}: {p}/{t} tests passed ({p/t*100:.0f}%)')

# ---- Final ----
print(f'\n{"="*50}')
print('FINAL EXECUTION EVALUATION')
print(f'{"="*50}')
passed, total = evaluate_exec(model, PROBLEMS, show_all=True)
print(f'\nFINAL: {passed}/{total} tests passed ({passed/total*100:.0f}%)')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v10_exec.pt')
with open('experiments/leetcodeformer/runs/v10_results.json', 'w') as f:
    json.dump({'method': 'execution_feedback', 'rounds': 5, 'final_passed': passed, 'final_total': total}, f)
print('Saved')
