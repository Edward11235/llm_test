#!/usr/bin/env python3
"""
rlpif.py — Reinforcement Learning from Python Interpreter Feedback.
Optimized with batch subprocess execution (much faster).
"""
import os, sys, re, json, math, time, random, subprocess
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments', 'leetcodeformer'))
from leetcode_data import PROBLEM_TEMPLATES

N_CANDIDATES = 6
TEMPERATURES = [0.3, 0.5, 0.7]
TOP_K = 30
MAX_NEW = 150
EXEC_TIMEOUT = 8

DANGEROUS_PATTERNS = [
    r'while\s+\w+\s+and\s*\(\s*\w+\[\w+\]\s*!=\s*\w+\[\w+\]\s*\)',
    r'while\s+True\s*:',
    r'while\s+1\s*:',
]

def is_dangerous(code: str) -> bool:
    for pat in DANGEROUS_PATTERNS:
        if re.search(pat, code):
            return True
    return False

def batch_execute(candidates: List[Tuple], timeout=15) -> List[Tuple[bool, str, object]]:
    """Execute all candidates for one problem in a single subprocess call.
    
    NOTE: Indentation is preserved via repr(code). The generated code is a
    complete function def with 4-space indent, executed at module level.
    """
    script = ['import sys, json']
    script.append('# Indentation-safe batch execution')
    script.append('# Generated code uses 4-space per-space tokens')
    script.append('results = []')
    for i, (code, fn_name, test_kwargs) in enumerate(candidates):
        # Check syntax first (fast, no subprocess — validates indentation)
        try:
            compile(code, '<string>', 'exec')
        except SyntaxError as e:
            msg = f'Step {i}: SyntaxError: {e.msg}'
            script.append(f'results.append((False, "", {repr(msg)}))')
            continue
        
        kw = repr(test_kwargs)
        script.append(f"""
try:
    ns = {{}}
    exec({repr(code)}, {{'__builtins__': __builtins__}}, ns)
    fn = ns.get({repr(fn_name)})
    if fn is None:
        for kk,vv in list(ns.items()):
            if callable(vv) and kk.startswith('VAR_'):
                fn = vv; break
    if fn:
        result = fn(**{kw})
        results.append((True, json.dumps(result), ""))
    else:
        results.append((False, "", "fn_not_found"))
except Exception as e:
    results.append((False, "", str(e).replace(chr(92)," ")[:100]))
""")
    script.append('print("BR:" + json.dumps(results))')
    
    try:
        proc = subprocess.run([sys.executable, '-c', '\n'.join(script)],
            capture_output=True, text=True, timeout=timeout)
        out = proc.stdout.strip()
        if out.startswith('BR:'):
            raw = json.loads(out[3:])
            result = []
            for r in raw:
                if r[0]:
                    try: result.append((True, json.loads(r[1]), ''))
                    except: result.append((True, r[1], ''))
                else:
                    result.append((False, r[2], None))
            return result
        return [(False, f'bad batch output: {out[:60]}', None)] * len(candidates)
    except subprocess.TimeoutExpired:
        return [(False, 'TIMEOUT', None)] * len(candidates)
    except Exception as e:
        return [(False, str(e)[:80], None)] * len(candidates)

def get_param_order(solution):
    sig = solution.strip().split('\n')[0]
    pstr = sig.split('(')[1].split(')')[0] if '(' in sig else ''
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in pstr.split(',') if p.strip()]
    return [p for p in params if p and p != 'self']

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='runs/sft_200m_v3/model_final.pt')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--out-dir', default='runs/rlpif_200m')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--save-every', type=int, default=100)
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[rlpif] Device: {device}', flush=True)
    
    ckpt = torch.load(args.model, map_location=device)
    config = ckpt['config']
    model, _ = make_model(**{k: v for k,v in config.items() if k in
        ['vocab_size','n_positions','n_embd','n_layer','n_head','n_kv_head','n_inner']}, device=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.train()
    mparams = sum(p.numel() for p in model.parameters())/1e6
    print(f'[rlpif] Model: {mparams:.1f}M', flush=True)
    
    tokenizer = LeetCodeTokenizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    train_problems = [p for p in PROBLEM_TEMPLATES if 'test' in p and callable(p.get('test'))]
    print(f'[rlpif] {len(train_problems)} trainable problems', flush=True)
    
    total_correct = 0
    loss_history = []
    reward_history = []
    t0 = time.time()
    
    print(f'\n[rlpif] {args.steps} steps, {N_CANDIDATES} candidates/problem', flush=True)
    
    for step in range(args.steps):
        step_losses = []
        step_rewards = []
        step_correct = 0
        
        batch_problems = random.choices(train_problems, k=min(3, len(train_problems)))
        
        for prob in batch_problems:
            name = prob['name']
            solution = prob['solution']
            fn_name = prob.get('fn_name', name)
            test_fn = prob.get('test')
            
            norm_sol, _ = normalize_variables(solution)
            sig_line = norm_sol.strip().split('\n')[0]
            temp = random.choice(TEMPERATURES)
            param_order = get_param_order(solution)
            test_inputs = test_fn()
            args_list = [test_inputs[p] for p in param_order if p in test_inputs]
            
            sig_ids = tokenizer.encode_ordinary(sig_line)
            prompt = torch.tensor([[BOS_ID] + sig_ids], dtype=torch.long, device=device)
            
            # Generate candidates
            candidates_text = []
            with torch.no_grad():
                for _ in range(N_CANDIDATES):
                    gen = model.generate(prompt, max_new=MAX_NEW, temp=temp, top_k=TOP_K, eos_id=EOS_ID)
                    text = tokenizer.decode(gen[0].tolist())
                    lines = text.split('\n')
                    body = '\n'.join(lines[1:]).strip('\n') if len(lines) > 1 else ''
                    candidates_text.append(body)
            
            # Build full function for each candidate + syntax check
            exec_candidates = []
            valid_bodies = []
            for body in candidates_text:
                if not body or len(body) < 5:
                    continue
                full_code = sig_line + '\n' + body
                # Syntax check
                try:
                    compile(full_code, '<string>', 'exec')
                except SyntaxError:
                    step_rewards.append(-0.3)
                    continue
                if is_dangerous(body):
                    step_rewards.append(-0.3)
                    continue
                exec_candidates.append((full_code, fn_name, {p: test_inputs[p] for p in param_order if p in test_inputs}))
                valid_bodies.append(body)
            
            # Batch execute all valid candidates in ONE subprocess call
            if exec_candidates:
                exec_results = batch_execute(exec_candidates, timeout=EXEC_TIMEOUT)
                
                for body, (success, err, result) in zip(valid_bodies, exec_results):
                    if not success:
                        if err == 'TIMEOUT':
                            step_rewards.append(-0.3)
                        elif 'SyntaxError' in err or 'IndentationError' in err:
                            step_rewards.append(-0.2)
                        else:
                            # Exec error (runtime) — small positive for trying
                            step_rewards.append(0.05)
                        continue
                    
                    # Compare with expected
                    try:
                        ns2 = {}
                        exec(solution, {'__builtins__': __builtins__}, ns2)
                        expected = ns2[fn_name](**test_inputs)
                        if result == expected:
                            step_rewards.append(1.0)
                            step_correct += 1
                        else:
                            step_rewards.append(0.1)
                    except Exception:
                        step_rewards.append(0.0)
                    
                    # Policy gradient (re-forward with gradients)
                    if step_rewards[-1] != -0.3:
                        model.train()
                        full_ids = (prompt[0].tolist() + tokenizer.encode_ordinary(body))[:512]
                        if len(full_ids) >= 10:
                            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
                            y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
                            logits, _ = model(x, targets=y)
                            log_probs = F.log_softmax(logits, dim=-1)
                            target_lp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).sum()
                            # REINFORCE with advantage = actual reward
                            advantage = step_rewards[-1]
                            pg_loss = -target_lp * advantage
                            step_losses.append(pg_loss / max(len(full_ids), 1))
        
        # Update
        if step_losses:
            loss = torch.stack(step_losses).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_history.append(loss.item())
        
        avg_r = np.mean(step_rewards) if step_rewards else 0
        reward_history.append(avg_r)
        total_correct += step_correct
        
        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - t0
            avg_l = np.mean(loss_history[-20:]) if loss_history else 0
            recent_r = np.mean(reward_history[-20:]) if reward_history else 0
            msg = (f'Step {step:3d}/{args.steps} | loss={avg_l:.4f} | '
                   f'reward={recent_r:.3f} | correct={total_correct} | {elapsed:.0f}s')
            print(f'  {msg}', flush=True)
            with open(out_dir / 'progress.txt', 'w') as f:
                f.write(msg + '\n')
        
        if step > 0 and step % args.save_every == 0:
            torch.save({
                'step': step, 'model_state_dict': model.state_dict(),
                'config': config, 'loss_history': loss_history,
                'reward_history': reward_history, 'total_correct': total_correct,
            }, out_dir / f'model_step{step}.pt')
    
    torch.save({
        'step': args.steps, 'model_state_dict': model.state_dict(),
        'config': config, 'loss_history': loss_history,
        'reward_history': reward_history, 'total_correct': total_correct,
    }, out_dir / 'model_final.pt')
    print(f'\n[rlpif] Done! {args.steps} steps, correct: {total_correct}', flush=True)

if __name__ == '__main__':
    main()
