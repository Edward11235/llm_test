#!/usr/bin/env python3
"""RLPIF v4: simplified, with explicit flushing and eval/train mode switching."""
import sys, os, math, random, torch, gc
import torch.nn.functional as F
from torch import optim
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID
from problems import UNSEEN_PROBLEMS
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
device = 'cuda'
G = 8; STEPS = 200; LR = 2e-6; B = 2; TEMP = 0.7

print("Loading model...", flush=True)
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_full_v8/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.train()
tokenizer = LeetCodeTokenizer()
opt = optim.AdamW(model.parameters(), lr=LR)
print("Ready", flush=True)

def gen_samples(sig):
    ids = tokenizer.encode_ordinary(sig)
    hint = '\n    '
    ids += tokenizer.encode_ordinary(hint)
    prompt = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    model.eval()
    samples = []
    for _ in range(G):
        with torch.no_grad():
            g = model.generate(prompt, max_new=200, temp=TEMP, top_k=50, eos_id=EOS_ID)
        tokens = g[0][prompt.shape[1]:].tolist()
        if EOS_ID in tokens: tokens = tokens[:tokens.index(EOS_ID)]
        body = tokenizer.decode(tokens)
        samples.append((body, sig + '\n    ' + body))
    model.train()
    return samples, prompt

def score(sol, fn_name, params, tests, full_code):
    passed = 0
    for tc in tests:
        args = [tc[p] for p in params if p in tc]
        ns = {"__builtins__": __builtins__}
        try:
            exec(full_code, ns)
            fn = next((v for v in ns.values() if callable(v)), None)
            if not fn: continue
            r = fn(*args)
            ns2 = {"__builtins__": __builtins__}
            exec(sol, ns2)
            if r == ns2[fn_name](*args): passed += 1
        except: pass
    t = len(tests)
    return 1.0 if passed == t and t > 0 else (0.3 * passed / t if passed > 0 else 0.0)

print(f"Running RLPIF: G={G}, steps={STEPS}", flush=True)
for step in range(1, STEPS + 1):
    batch = random.sample(UNSEEN_PROBLEMS, min(B, len(UNSEEN_PROBLEMS)))
    all_rewards = []
    
    for prob in batch:
        sol, tests = prob['solution'], prob['tests']
        sig = sol.strip().split('\n')[0]
        fn_name = sig.split('(')[0].replace('def ', '').strip()
        ps = sig.split('(')[1].split(')')[0]
        params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
        params = [p for p in params if p and p != 'self']
        
        samples, prompt_t = gen_samples(sig)
        rewards = []
        for body, full in samples:
            r = score(sol, fn_name, params, tests, full)
            rewards.append(r)
            all_rewards.append(r)
        
        # GRPO: compute advantages
        mr = sum(rewards) / G
        sr = math.sqrt(sum((r-mr)**2 for r in rewards) / G + 1e-4)
        
        # Train on non-zero reward samples
        for idx, r in enumerate(rewards):
            if r <= 0: continue
            adv = (r - mr) / sr
            body, full = samples[idx]
            
            # Forward pass on full sequence
            full_prompt = prompt_t[0].tolist()
            body_tokens = tokenizer.encode_ordinary('\n    ' + body.split('\n    ', 1)[-1] if '\n    ' in body else body)
            seq = full_prompt + body_tokens
            if len(seq) <= prompt_t.shape[1]: continue
            
            x = torch.tensor([seq], dtype=torch.long, device=device)
            labels = x.clone()
            labels[:, :prompt_t.shape[1]] = -100
            
            logits = model(x)
            if isinstance(logits, tuple): logits = logits[0]
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction='none')
            weighted = (loss * max(adv * 0.3, 0.05)).mean()
            
            opt.zero_grad()
            weighted.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    
    if step % 10 == 0 or step == 1:
        avg_r = sum(all_rewards) / len(all_rewards)
        max_r = max(all_rewards)
        n_pass = sum(1 for r in all_rewards if r >= 1.0)
        print(f"Step {step:3d} | avg_r={avg_r:.3f} | max_r={max_r:.3f} | pass={n_pass}/{len(all_rewards)}", flush=True)

out = '/home/edward/桌面/llm_test/leetcode_small/runs/rlpif_v4'
os.makedirs(out, exist_ok=True)
torch.save({'model_state_dict': model.state_dict(), 'config': config}, f'{out}/model_final.pt')
print(f"Saved to {out}/model_final.pt", flush=True)
