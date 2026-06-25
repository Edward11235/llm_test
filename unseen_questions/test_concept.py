#!/usr/bin/env python3
"""Test concept model on 20 easy + 10 hard unseen problems with thinking traces."""
import sys, os, torch, subprocess, json
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID
device = 'cuda'
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_concept_v1/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
tokenizer = LeetCodeTokenizer()

sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from concept_problems import CONCEPT_PROBLEMS

def gen(think, sig):
    prompt = f"{think}{sig}\n    "
    ids = tokenizer.encode_ordinary(prompt)
    p = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    with torch.no_grad():
        g = model.generate(p, max_new=400, temp=0.3, top_k=30, eos_id=EOS_ID)
    gen_tokens = g[0][1 + len(ids):].tolist()
    if EOS_ID in gen_tokens: gen_tokens = gen_tokens[:gen_tokens.index(EOS_ID)]
    return tokenizer.decode(gen_tokens)

THINKS = {
    'hash_table': '[THINK]: This problem needs hash table for O(1) lookup.\n',
    'two_pointers': '[THINK]: This problem needs two pointers for efficient traversal.\n',
    'hash_table+two_pointers': '[THINK]: This problem combines hash table lookup with two pointers for sorted traversal.\n',
    'hash_table+string_ops': '[THINK]: This problem uses hash table grouping of string patterns.\n',
    'hash_table+sorting': '[THINK]: This problem needs hash table counting then sorting by frequency.\n',
    'array_math': '[THINK]: This problem uses mathematical array prefix/suffix operations.\n',
    'array_math+two_pointers': '[THINK]: This problem needs prefix products and two-pass traversal.\n',
    'two_pointers+string_ops': '[THINK]: This problem expands from center using two pointers for string palindrome.\n',
    'string_ops': '[THINK]: This problem needs string manipulation operations.\n',
    'binary_search': '[THINK]: This problem uses binary search for efficient finding.\n',
    'math': '[THINK]: This problem uses mathematical reasoning.\n',
    'linked_list': '[THINK]: This problem involves linked list traversal and merging.\n',
    'dfs+array_math': '[THINK]: This problem uses depth-first search on a 2D grid to count connected components.\n',
    'dp+math': '[THINK]: This problem uses dynamic programming with a bottom-up table for optimal substructure.\n',
}

correct_easy = correct_hard = total_easy = total_hard = 0
for prob in CONCEPT_PROBLEMS:
    name = prob['name']
    sol = prob['solution']
    concept = prob.get('concept', 'math')
    is_hard = concept.count('+') > 0
    
    think = THINKS.get(concept, '[THINK]: Solve this problem step by step.\n')
    sig = sol.strip().split('\n')[0]
    fn_name = sig.split('(')[0].replace('def ', '').strip()
    ps = sig.split('(')[1].split(')')[0]
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
    params = [p for p in params if p and p != 'self']
    
    body = gen(think, sig)
    full = think + sig + '\n' + ('    ' + body) if not body.startswith('    ') else think + sig + '\n' + body
    
    tests_passed = 0
    for tc in prob['tests']:
        args = [tc[p] for p in params if p in tc]
        script = 'import sys,json\nc=' + repr(full) + ';a=' + repr(args) + '\n'
        script += 'try:\n ns={"__builtins__":__builtins__};exec(c,ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
        try:
            p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=10)
            out = p.stdout.strip()
            if out.startswith('OK:'):
                r = json.loads(out[3:])
                ns2 = {"__builtins__": __builtins__}
                exec(sol, ns2)
                exp = ns2[fn_name](*args)
                if r == exp: tests_passed += 1
        except: pass
    
    if is_hard:
        total_hard += 1
        if tests_passed == len(prob['tests']):
            correct_hard += 1
            print(f'  + [HARD] {name}')
        else:
            print(f'  - [HARD] {name} ({tests_passed}/{len(prob["tests"])})')
    else:
        total_easy += 1
        if tests_passed == len(prob['tests']):
            correct_easy += 1
            print(f'  + [EASY] {name}')
        else:
            print(f'  - [EASY] {name} ({tests_passed}/{len(prob["tests"])})')

print(f'\n=== Easy: {correct_easy}/{total_easy} | Hard: {correct_hard}/{total_hard} | Total: {correct_easy+correct_hard}/{total_easy+total_hard} ===')
