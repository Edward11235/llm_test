#!/usr/bin/env python3
"""Test instruct model on 30 unseen problems with instruction prompts."""
import sys, os, torch, subprocess, json
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID

device = 'cuda'
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_instruct_v1/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
tokenizer = LeetCodeTokenizer()

sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from problems import UNSEEN_PROBLEMS

def gen_with_instruction(instruction, sig):
    """Generate code from instruction + signature."""
    prompt = f"{instruction}\n{sig}\n    "
    ids = tokenizer.encode_ordinary(prompt)
    p = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    with torch.no_grad():
        g = model.generate(p, max_new=400, temp=0.3, top_k=30, eos_id=EOS_ID)
    gen_tokens = g[0][1 + len(ids):].tolist()
    if EOS_ID in gen_tokens:
        gen_tokens = gen_tokens[:gen_tokens.index(EOS_ID)]
    return tokenizer.decode(gen_tokens)

def get_signature_and_fn(sol):
    lines = sol.strip().split('\n')
    sig_line = lines[0]
    fn_name = sig_line.split('(')[0].replace('def ', '').strip()
    # Get parameter names
    ps = sig_line.split('(')[1].split(')')[0] if '(' in sig_line else ''
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
    params = [p for p in params if p and p != 'self']
    return sig_line, fn_name, params

correct = exec_ok = total = 0

for prob in UNSEEN_PROBLEMS:
    total += 1
    name = prob['name']
    sol = prob['solution']
    instruction = f"Write a Python function that solves the {name} problem."
    sig, fn_name, params = get_signature_and_fn(sol)
    
    # Generate with instruction
    body = gen_with_instruction(instruction, sig)
    full_code = f"{instruction}\n{sig}\n    {body}"
    
    # Run test cases
    all_ok = True
    tests_passed = 0
    for tc in prob['tests']:
        args = [tc[p] for p in params if p in tc]
        script = 'import sys,json\nc=' + repr(full_code) + ';a=' + repr(args) + '\n'
        script += 'try:\n ns={"__builtins__":__builtins__};exec(c,ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
        try:
            p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=10)
            out = p.stdout.strip()
            if out.startswith('OK:'):
                r = json.loads(out[3:])
                ns2 = {"__builtins__": __builtins__}
                exec(sol, ns2)
                expected = ns2[fn_name](*args)
                if r == expected:
                    tests_passed += 1
                else:
                    all_ok = False
            else:
                all_ok = False
        except:
            all_ok = False
    
    if all_ok and tests_passed > 0:
        correct += 1
        exec_ok += 1
        print(f'  + {name}')
    elif tests_passed > 0:
        exec_ok += 1
        print(f'  ~ {name} ({tests_passed}/{len(prob["tests"])})')
    else:
        print(f'  - {name}')

print(f'\n=== {correct}/{total} correct, {exec_ok}/{total} execute ===')
print(f'Generalization: {correct/total*100:.0f}%')
