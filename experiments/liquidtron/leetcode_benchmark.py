#!/usr/bin/env python3
"""
leetcode_benchmark_v2.py — Test ALL trained models on LeetCode problems.
Loads each model with its ORIGINAL checkpoint config (no shape mismatches).
"""
import os, sys, math, time, random, json, ast, textwrap
os.environ["PYTHONUNBUFFERED"] = "1"
import torch, importlib.util

device = 'cuda'

# =====================================================================
# LeetCode Problems
# =====================================================================
PROBLEMS = [
    {"name":"two_sum","sig":"def two_sum(nums, target):","tests":[
        (([2,7,11,15],9),[0,1]),(([3,2,4],6),[1,2]),(([3,3],6),[0,1])]},
    {"name":"reverse_string","sig":"def reverse_string(s):","tests":[
        (("hello",),"olleh"),(("Python",),"nohtyP"),(("a",),"a"),(("",),"")]},
    {"name":"valid_parentheses","sig":"def is_valid(s):","tests":[
        (("()",),True),(("()[]{}",),True),(("(]",),False),(("{[]}",),True)]},
    {"name":"fizzbuzz","sig":"def fizzbuzz(n):","tests":[
        ((3,),["1","2","Fizz"]),((5,),["1","2","Fizz","4","Buzz"])]},
    {"name":"contains_duplicate","sig":"def contains_duplicate(nums):","tests":[
        (([1,2,3,1],),True),(([1,2,3,4],),False),(([1,1,1,3,3,4,3,2,4,2],),True)]},
    {"name":"power_of_three","sig":"def is_power_of_three(n):","tests":[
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


def load_tokenizer():
    spec = importlib.util.spec_from_file_location('tok','experiments/tinycoder/tokenizer.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.TinyCoderTokenizer()

def try_import(path, name):
    """Import a Python file by path."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tok = load_tokenizer()

models = []

# 1. TinyCoder (33M)
try:
    mod = try_import('experiments/tinycoder/model.py', 'tc')
    cfg = mod.configs['50M']
    model = mod.TinyCoder(cfg).to(device)
    state = torch.load('experiments/tinycoder/runs/50M_tinycoder_v1_20260602_150054/model.pt', weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    p = sum(p.numel() for p in model.parameters())/1e6
    models.append(('TinyCoder', p, model, mod.TinyCoder, cfg))
    print(f'Loaded TinyCoder: {p:.1f}M')
except Exception as e:
    print(f'TinyCoder failed: {e}')

# 2. LiquidTron v1 — needs old config (n_embd=384, expansion=3)
try:
    # Recreate the original LiquidTron-19M config
    old_cfg = mod.LiquidTronConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=8, expansion=3)
    # Actually we need the module again
    mod2 = try_import('experiments/liquidtron/model.py', 'lt')
    old_cfg = mod2.LiquidTronConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=8, expansion=3)
    model = mod2.LiquidTron(old_cfg).to(device)
    state = torch.load('experiments/liquidtron/runs/liquidtron_v1/model.pt', weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    p = sum(p.numel() for p in model.parameters())/1e6
    models.append(('LiquidTron', p, model, mod2.LiquidTron, old_cfg))
    print(f'Loaded LiquidTron: {p:.1f}M')
except Exception as e:
    print(f'LiquidTron failed: {e}')

# 3. Transformer (16M) — old config
try:
    mod3 = try_import('experiments/liquidtron/model.py', 'lt3')
    tf_cfg = mod3.TransformerConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=6, n_head=6, n_kv_head=3)
    model = mod3.TransformerBaseline(tf_cfg).to(device)
    state = torch.load('experiments/liquidtron/runs/transformer_v1/model.pt', weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    p = sum(p.numel() for p in model.parameters())/1e6
    models.append(('Transformer', p, model, mod3.TransformerBaseline, tf_cfg))
    print(f'Loaded Transformer: {p:.1f}M')
except Exception as e:
    print(f'Transformer failed: {e}')

# Run benchmark
all_results = {}
for name, p, model, _, _ in models:
    print(f'\n=== {name} ({p:.0f}M) ===')
    passed = 0
    prob_results = []
    
    for prob in PROBLEMS:
        # Generate
        prompt = prob['sig']
        inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=100, temp=0.3, top_k=20)
        text = tok.decode(out[0].tolist())
        
        # Extract function body — take everything after 'def'
        clean_text = text.strip()
        if clean_text.startswith('def '):
            pass
        elif 'def ' in clean_text:
            clean_text = clean_text[clean_text.index('def '):]
        
        # Run tests
        tests_passed = 0
        for args, expected in prob['tests']:
            try:
                ns = {}
                exec(clean_text, ns)
                fn = prompt.split('(')[0].replace('def ','').strip()
                if fn in ns:
                    result = ns[fn](*args)
                    if result == expected or (isinstance(expected,list) and result == expected):
                        tests_passed += 1
                else:
                    # Try prepending import math
                    exec('import math\n'+clean_text, ns)
                    if fn in ns:
                        result = ns[fn](*args)
                        if result == expected:
                            tests_passed += 1
            except:
                pass
        
        ok = tests_passed == len(prob['tests'])
        if ok: passed += 1
        
        print(f"  {'✓' if ok else '✗'} {prob['name']:25s} {tests_passed}/{len(prob['tests'])} tests passed", end='')
        if tests_passed > 0 and not ok:
            print(f" (partial)", end='')
        print()
        
        prob_results.append({
            'name': prob['name'],
            'passed': ok,
            'score': f"{tests_passed}/{len(prob['tests'])}",
            'generated': clean_text[:200],
        })
    
    all_results[name] = {'params': p, 'passed': passed, 'total': len(PROBLEMS), 'problems': prob_results}
    print(f"  SCORE: {passed}/{len(PROBLEMS)}")

# Summary
print(f'\n{"="*60}')
print('LEETCODE BENCHMARK RESULTS')
print(f'{"="*60}')
sorted_results = sorted(all_results.items(), key=lambda x: -x[1]['passed'])
for name, r in sorted_results:
    print(f"  {name:20s} ({r['params']:.0f}M): {r['passed']}/{r['total']} ({r['passed']/r['total']*100:.0f}%)")

# Save
with open('experiments/liquidtron/leetcode_results.json','w') as f:
    json.dump({k:{'params':v['params'],'passed':v['passed'],'total':v['total']} for k,v in all_results.items()}, f, indent=2)
