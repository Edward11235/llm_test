#!/usr/bin/env python3
"""Test model on 30 unseen problems to check generalization."""
import sys, os, torch, subprocess, json
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID

device = 'cuda'
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_full_v8/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
tokenizer = LeetCodeTokenizer()

# Load unseen problems
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from problems import UNSEEN_PROBLEMS

def gen(sig):
    ids = tokenizer.encode_ordinary(sig)
    hint = '\n    '
    hint_ids = tokenizer.encode_ordinary(hint)
    p = torch.tensor([[BOS_ID] + ids + hint_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        g = model.generate(p, max_new=400, temp=0.3, top_k=30, eos_id=EOS_ID)
    gen_tokens = g[0][1 + len(ids) + len(hint_ids):].tolist()
    if EOS_ID in gen_tokens:
        gen_tokens = gen_tokens[:gen_tokens.index(EOS_ID)]
    return tokenizer.decode(gen_tokens)

correct = exec_ok = total = 0
all_results = []

for prob in UNSEEN_PROBLEMS:
    total += 1
    name = prob['name']
    sol = prob['solution']
    
    # Get signature from normalize_variables
    norm, _ = normalize_variables(sol)
    sig = norm.strip().split('\n')[0]
    
    # Generate
    body = gen(sig)
    full_code = sig + '\n    ' + body
    
    # Find function name
    fn_name = None
    for line in sol.strip().split('\n'):
        if line.strip().startswith('def '):
            fn_name = line.strip().split('(')[0].replace('def ', '').strip()
            break
    
    # Run against all test cases
    tests_passed = 0
    all_tests_ok = True
    
    for test_case in prob['tests']:
        # Build args list
        sig_orig = sol.strip().split('\n')[0]
        ps = sig_orig.split('(')[1].split(')')[0] if '(' in sig_orig else ''
        params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
        params = [p for p in params if p and p != 'self']
        args = [test_case[p] for p in params if p in test_case]
        
        # Build and run subprocess
        script = 'import sys,json\nc=' + repr(full_code) + ';a=' + repr(args) + '\n'
        script += 'try:\n ns={"__builtins__":__builtins__};exec(c,ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
        
        try:
            p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=10)
            out = p.stdout.strip()
            if out.startswith('OK:'):
                r = json.loads(out[3:])
                # Compute expected
                ns2 = {"__builtins__": __builtins__}
                exec(sol, ns2)
                expected = ns2[fn_name](*args)
                if r == expected:
                    tests_passed += 1
                else:
                    all_tests_ok = False
            else:
                all_tests_ok = False
        except:
            all_tests_ok = False
    
    if all_tests_ok and tests_passed > 0:
        correct += 1
        exec_ok += 1
        all_results.append((name, '+', f'{tests_passed}/{len(prob["tests"])}'))
        print(f'  + {name} ({tests_passed}/{len(prob["tests"])})')
    elif tests_passed > 0:
        exec_ok += 1
        all_results.append((name, '~', f'{tests_passed}/{len(prob["tests"])}'))
        print(f'  ~ {name} ({tests_passed}/{len(prob["tests"])})')
    else:
        all_results.append((name, '-', '0'))
        print(f'  - {name}')

print(f'\n=== {correct}/{total} correct, {exec_ok}/{total} execute ===')
print(f'Generalization rate: {correct/total*100:.0f}%')

# Save results
import pickle
with open('/home/edward/桌面/llm_test/unseen_questions/results.pkl', 'wb') as f:
    pickle.dump(all_results, f)
