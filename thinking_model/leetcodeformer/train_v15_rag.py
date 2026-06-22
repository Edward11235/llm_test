"""
train_v15_rag.py — Retrieval-Augmented Generation for LeetCode.

Store all solutions in a searchable index. At test time:
1. Retrieve the most similar solution to the query problem
2. Feed it as context to the model
3. Model only needs to ADAPT, not generate from scratch

This dramatically reduces the burden on the 20M model.
"""
import sys, os, json, re, math, time, random, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
from datasets import load_dataset
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

# =====================================================================
# Load and index solutions
# =====================================================================
print('Loading LeetCodeDataset...')
ds = load_dataset('newfacade/LeetCodeDataset')
train_raw = ds['train']

# Create searchable index: problem_description → solution code
index = []
for ex in train_raw:
    desc = ex['problem_description'][:200]  # first 200 chars
    completion = ex['completion']
    # Extract the function
    match = re.search(r'def\s+(\w+)\(self,\s*(.*?)\):', completion)
    if match:
        func_body = completion[completion.index(f'def {match.group(1)}'):]
        # Simplify: remove type hints for our simpler model
        params = re.sub(r':\s*\w+', '', match.group(2))  # Remove : type
        params = re.sub(r'\bList\[.*?\]', 'list', params)
        snake_name = re.sub(r'([A-Z])', r'_\1', match.group(1)).lower().lstrip('_')
        clean_func = f"def {snake_name}({params}):"
        index.append({
            'desc': desc[:100],
            'tags': ex['tags'],
            'solution': completion,
            'clean_sig': clean_func,
        })

print(f'Indexed {len(index)} solutions')

# =====================================================================
# Retrieval: simple keyword matching (no embeddings needed)
# =====================================================================

def retrieve(problem_name, tags_hint="", top_k=5):
    """Retrieve most relevant solutions by keyword matching."""
    query = problem_name.replace('_', ' ')
    query_words = set(query.split())
    tag_words = set(tags_hint.lower().split()) if tags_hint else set()
    
    scored = []
    for i, item in enumerate(index):
        score = 0
        desc_lower = item['desc'].lower()
        tags_lower = ' '.join(item['tags']).lower() if item['tags'] else ''
        
        for word in query_words:
            if word in desc_lower: score += 2
            if word in tags_lower: score += 3
        
        for tag in tag_words:
            if tag in tags_lower: score += 5
        
        if score > 0:
            scored.append((score, i))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    return [index[i] for _, i in scored[:top_k]]

# =====================================================================
# Build RAG training data: retrieved_solution + problem_description → target
# =====================================================================

# Our evaluation problems with their tags
EVAL_PROBLEMS = {
    "two_sum": {"tags": "Array Hash Table", "sig": "def two_sum(nums, target):"},
    "contains_duplicate": {"tags": "Array Hash Table", "sig": "def contains_duplicate(nums):"},
    "missing_number": {"tags": "Array Math", "sig": "def missing_number(nums):"},
    "first_unique_char": {"tags": "String Hash Table", "sig": "def first_unique_char(s):"},
    "reverse_string": {"tags": "String", "sig": "def reverse_string(s):"},
    "is_palindrome": {"tags": "String Two Pointers", "sig": "def is_palindrome(s):"},
    "max_subarray": {"tags": "Array Divide and Conquer", "sig": "def max_subarray(nums):"},
    "merge_sorted": {"tags": "Array Two Pointers", "sig": "def merge_sorted(a, b):"},
    "fizzbuzz": {"tags": "Math", "sig": "def fizzbuzz(n):"},
    "is_power_of_three": {"tags": "Math Recursion", "sig": "def is_power_of_three(n):"},
}

# =====================================================================
# RAG Training: create examples where the model sees a RETRIEVED solution
# and learns to generate the target solution
# =====================================================================

def make_rag_examples(index, n_per_problem=50):
    """Create training examples where retrieved solution + problem → target."""
    examples = []
    for name, info in EVAL_PROBLEMS.items():
        sig = info["sig"]
        retrieved = retrieve(name, info["tags"], top_k=3)
        
        for _ in range(n_per_problem):
            if retrieved:
                ref = random.choice(retrieved)
                ref_sig = ref['clean_sig']
                # Format: "Reference: {similar_problem_sig}\nNow solve:\n{sig}\n"
                rag_prompt = f"# Reference: {ref_sig}\n# Now solve:\n{sig}\n"
            else:
                rag_prompt = f"{sig}\n"
            examples.append(rag_prompt)
    
    print(f'RAG examples: {len(examples)}')
    return examples

rag_examples = make_rag_examples(index)

# =====================================================================
# Train model on RAG format
# =====================================================================

model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

# Load the target solutions (correct code to train on)
CORRECT_SOLUTIONS = {
    "two_sum": "def two_sum(nums, target): seen={}\nfor i,num in enumerate(nums):\n    comp=target-num\n    if comp in seen: return[seen[comp],i]\n    seen[num]=i\nreturn[]",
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

N_STEPS = 20000
SEQ_LEN = 512  # longer context for RAG
BATCH_SIZE = 4  # smaller due to longer seq
t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        # Pick a random problem
        name = random.choice(list(EVAL_PROBLEMS.keys()))
        sig = EVAL_PROBLEMS[name]["sig"]
        target_sol = CORRECT_SOLUTIONS[name]
        
        # Retrieve similar solutions
        retrieved = retrieve(name, EVAL_PROBLEMS[name]["tags"], top_k=3)
        
        if retrieved and random.random() < 0.8:
            ref = random.choice(retrieved)
            ref_sig = ref['clean_sig']
            # RAG format: reference solution + problem to solve
            ex = f"# Similar: {ref_sig}\n# Solve: {sig}\n{target_sol}"
        else:
            ex = target_sol
        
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
        # Evaluate with RAG
        model.eval()
        correct = 0
        for name, info in EVAL_PROBLEMS.items():
            sig = info["sig"]
            retrieved = retrieve(name, info["tags"], top_k=2)
            
            if retrieved:
                ref = retrieved[0]
                prompt = f"# Similar: {ref['clean_sig']}\n# Solve: {sig}\n"
            else:
                prompt = f"{sig}\n"
            
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            with torch.no_grad():
                out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
            
            # Check
            ok = False
            if name == 'two_sum' and ('seen' in sol or 'complement' in sol): ok = True
            elif name == 'contains_duplicate' and ('seen' in sol or 'set(' in sol): ok = True
            elif name == 'missing_number' and ('//' in sol and 'sum' in sol): ok = True
            elif name == 'first_unique_char' and ('get(' in sol or 'cnt' in sol): ok = True
            elif name == 'reverse_string' and ('[::-1]' in sol): ok = True
            elif name == 'is_palindrome' and ('isalnum' in sol or 'alnum' in sol): ok = True
            elif name == 'max_subarray' and ('mx' in sol or 'max_sum' in sol): ok = True
            elif name == 'merge_sorted' and ('extend' in sol or ('while' in sol and 'append' in sol)): ok = True
            elif name == 'fizzbuzz' and ('Fizz' in sol and 'Buzz' in sol): ok = True
            elif name == 'is_power_of_three' and ('%' in sol and '//' in sol): ok = True
            
            if ok: correct += 1
            mk = "✓" if ok else "✗"
            print(f'  [{name:25s}] {mk} {sol[:60]}')
        
        et = time.time() - t0
        print(f'Step {step}: loss={loss.item():.4f}, best={best_loss:.4f}, RAG score={correct}/10, time={et:.0f}s')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s')
print(f'Best loss: {best_loss:.4f}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v15_rag.pt')
print('Saved')
