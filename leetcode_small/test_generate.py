#!/usr/bin/env python3
"""
test_generate.py — Test code generation after pretrain/SFT.

Loads the 34 synthetic LeetCode problems, generates solutions from the model,
executes them against test cases, and reports pass/fail.
"""
import os, sys, json, random, time
from pathlib import Path

# Use project-local imports
sys.path.insert(0, '/home/edward/Desktop/llm_test/leetcode_small')

import torch
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID
from model import make_model

PROBLEMS_PATH = Path('/home/edward/Desktop/llm_test/experiments/leetcodeformer/leetcode_data.py')

# Load problems dynamically
import importlib.util
spec = importlib.util.spec_from_file_location('leetcode_data', str(PROBLEMS_PATH))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
PROBLEMS = mod.PROBLEM_TEMPLATES

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    return ckpt

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--n-head', type=int, default=12)
    parser.add_argument('--n-layer', type=int, default=18)
    parser.add_argument('--n-embd', type=int, default=768)
    parser.add_argument('--n-kv-head', type=int, default=4)
    parser.add_argument('--n-inner', type=int, default=6144)
    parser.add_argument('--max-seq-len', type=int, default=512)
    parser.add_argument('--max-new', type=int, default=200)
    parser.add_argument('--temp', type=float, default=0.3)
    parser.add_argument('--top-k', type=int, default=20)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f'[test] Device: {device}', flush=True)
    tokenizer = LeetCodeTokenizer()
    
    model, _ = make_model(
        vocab_size=512,
        n_positions=args.max_seq_len,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_inner=args.n_inner,
        device=device,
    )
    
    print(f'[test] Loading {args.model}', flush=True)
    ckpt = load_checkpoint(args.model, device)
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
    model.eval()
    
    results = []
    passed = 0
    
    for prob in PROBLEMS:
        code = prob['solution']
        norm_code, _ = normalize_variables(code)
        lines = norm_code.strip().split('\n')
        sig = lines[0]
        
        sig_ids = tokenizer.encode(sig)
        prompt = torch.tensor([sig_ids], dtype=torch.long, device=device)
        
        with torch.no_grad():
            gen_ids = model.generate(
                prompt, max_new=args.max_new, temp=args.temp,
                top_k=args.top_k, eos_id=EOS_ID
            )
        gen_text = tokenizer.decode(gen_ids[0].tolist())
        
        body = gen_text.split('\n', 1)[1] if '\n' in gen_text else ''
        full_code = sig + '\n' + body
        
        ok = False
        reward = 0.0
        if 'test' in prob and callable(prob.get('test')):
            try:
                # Filter dangerous infinite loops
                import re
                dangerous = re.compile(r'while\s+\w+\s+and\s*\(\s*\w+\[\w+\]\s*!=\s*\w+\[\w+\]\s*\)')
                if dangerous.search(body):
                    reward = -0.1
                else:
                    local_ns = {}
                    exec(full_code, {'__builtins__': __builtins__}, local_ns)
                    fn = local_ns.get(prob.get('fn_name', ''))
                    if fn and callable(fn):
                        test_input = prob['test']()
                        result = fn(**test_input)
                        orig_ns = {}
                        exec(prob['solution'], {'__builtins__': __builtins__}, orig_ns)
                        orig_fn = orig_ns[prob['fn_name']]
                        expected = orig_fn(**test_input)
                        if result == expected:
                            ok = True
                            reward = 1.0
                        else:
                            reward = 0.3
                    else:
                        reward = -0.1
            except Exception:
                reward = -0.1
        else:
            # Fallback: keyword scoring
            gen_lower = gen_text.lower()
            checks = {
                'two_sum': ['seen', 'comp'],
                'contains_duplicate': ['seen', 'set'],
                'missing_number': ['//', 'sum'],
                'max_subarray': ['max_sum', 'cur_sum'],
                'merge_sorted': ['extend', 'append', 'while'],
                'single_number': ['^'],
                'fizzbuzz': ['fizz', 'buzz'],
                'reverse_string': ['[::-1]'],
                'is_palindrome': ['isalnum', 'alnum'],
                'plus_one': ['range', 'digits'],
                'move_zeroes': ['pos', 'nums'],
                'remove_duplicates': ['if not', 'range'],
            }
            kws = checks.get(prob['name'], ['def', 'return'])
            if any(kw in gen_lower for kw in kws):
                reward = 0.5
        
        if ok:
            passed += 1
        results.append({
            'problem': prob['name'],
            'pass': ok,
            'reward': reward,
            'body': body[:300],
        })
        print(f"  {prob['name']:20s} pass={ok} reward={reward}", flush=True)
    
    print(f'\n[test] Passed {passed}/{len(PROBLEMS)}', flush=True)
    with open('runs/pretrain_clean/test_results.json', 'w') as f:
        json.dump({'passed': passed, 'total': len(PROBLEMS), 'results': results}, f, indent=2)
    print('[test] Saved test_results.json', flush=True)

if __name__ == '__main__':
    main()
