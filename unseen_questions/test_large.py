#!/usr/bin/env python3
"""Test large model with proper indent handling."""
import sys, os, torch, subprocess, json
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
script_dir = '/home/edward/桌面/llm_test/leetcode_small'
sys.path.insert(0, script_dir)
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from model import make_model
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID
device = 'cuda'
ckpt = torch.load(f'{script_dir}/runs/sft_200m_long/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
tokenizer = LeetCodeTokenizer()

from concept_problems import CONCEPT_PROBLEMS

correct = 0
for prob in CONCEPT_PROBLEMS:
    name = prob['name']
    sol = prob['solution']
    sig = sol.strip().split('\n')[0]
    fn_name = sig.split('(')[0].replace('def ', '').strip()
    ps = sig.split('(')[1].split(')')[0]
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
    params = [p for p in params if p and p != 'self']
    
    # Use \n    as indent hint
    prompt = f'{sig}\n    '
    ids = tokenizer.encode_ordinary(prompt)
    p = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    with torch.no_grad():
        g = model.generate(p, max_new=300, temp=0.3, top_k=30, eos_id=EOS_ID)
    gen_tokens = g[0][1 + len(ids):].tolist()
    if EOS_ID in gen_tokens: gen_tokens = gen_tokens[:gen_tokens.index(EOS_ID)]
    body = tokenizer.decode(gen_tokens)
    
    # Fix: ensure body starts with indent
    if not body.startswith('    '):
        body = '    ' + body.lstrip()
    full = sig + '\n' + body
    
    passed = 0
    for tc in prob['tests']:
        args = [tc[p] for p in params if p in tc]
        script = 'import sys,json\nc=' + repr(full) + ';a=' + repr(args) + '\n'
        script += 'try:\n ns={"__builtins__":__builtins__};exec(c,ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
        try:
            p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=5)
            out = p.stdout.strip()
            if out.startswith('OK:'):
                r = json.loads(out[3:])
                ns2 = {"__builtins__": __builtins__}
                exec(sol, ns2)
                exp = ns2[fn_name](*args)
                if r == exp: passed += 1
        except: pass
    
    if passed == len(prob['tests']):
        correct += 1
        print(f'  + {name}')
    else:
        print(f'  - {name} ({passed}/{len(prob["tests"])})')

print(f'\n=== {correct}/{len(CONCEPT_PROBLEMS)} correct ===')
