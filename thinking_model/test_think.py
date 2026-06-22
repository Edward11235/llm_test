#!/usr/bin/env python3
"""Test thinking model on all 34 problems."""
import sys, os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, '/home/edward/桌面/llm_test/thinking_model')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
import torch, subprocess, json
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID
from leetcode_data import PROBLEM_TEMPLATES

device = 'cuda'
ckpt = torch.load('/home/edward/桌面/llm_test/thinking_model/runs/think_v1/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
tokenizer = LeetCodeTokenizer()

def gen(sig):
    ids = tokenizer.encode_ordinary(sig)
    p = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    with torch.no_grad():
        g = model.generate(p, max_new=600, temp=0.3, top_k=30, eos_id=EOS_ID)
    gen_tokens = g[0][1 + len(ids):].tolist()
    if EOS_ID in gen_tokens: gen_tokens = gen_tokens[:gen_tokens.index(EOS_ID)]
    return tokenizer.decode(gen_tokens)

correct = exec_ok = total = 0
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    total += 1; sol = prob['solution']; fn_name = prob.get('fn_name', prob['name'])
    norm, _ = normalize_variables(sol)
    sig = norm.strip().split('\n')[0]
    output = gen(sig)
    code_only = output.split('</think>')[-1].strip() if '</think>' in output else output
    
    sig_orig = sol.strip().split('\n')[0]
    ps = sig_orig.split('(')[1].split(')')[0] if '(' in sig_orig else ''
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
    params = [p for p in params if p and p != 'self']
    ti = prob['test']()
    args = [ti[p] for p in params if p in ti]
    full_code = sig + '\n' + code_only
    
    script = 'import sys,json\nc=' + repr(full_code) + ';a=' + repr(args) + '\n'
    script += 'try:\n ns={};exec(c,{"__builtins__":__builtins__},ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
    
    try:
        p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=5)
        out = p.stdout.strip()
        if out.startswith('OK:'):
            r = json.loads(out[3:])
            ns2 = {}; exec(sol, {"__builtins__": __builtins__}, ns2)
            expected = ns2[fn_name](*args)
            if r == expected: correct += 1; exec_ok += 1; print(f'  + {prob["name"]}')
            else: exec_ok += 1; print(f'  ~ {prob["name"]}')
        else: print(f'  - {prob["name"]}: {out[:35]}')
    except: print(f'  - {prob["name"]}: T/O')

print(f'\n=== {correct}/{total} correct, {exec_ok}/{total} execute ===')
