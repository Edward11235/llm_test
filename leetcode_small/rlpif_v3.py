#!/usr/bin/env python3
"""
RLPIF v3: Simplified RL from execution feedback on unseen problems.
G=8 samples per problem, exec feedback, GRPO-style update.
"""
import sys, os, json, pickle, random, math, gc, copy
import torch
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

# Config
G = 8          # samples per prompt
STEPS = 300
LR = 2e-6
B = 2           # problems per step
MAX_NEW = 250
TEMP = 0.7

print("Loading model...")
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_full_v8/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.train()
tokenizer = LeetCodeTokenizer()
opt = optim.AdamW(model.parameters(), lr=LR)

def get_sig_and_fn(sol):
    lines = sol.strip().split('\n')
    sig = lines[0]
    fn_name = sig.split('(')[0].replace('def ', '').strip()
    ps = sig.split('(')[1].split(')')[0]
    params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
    params = [p for p in params if p and p != 'self']
    return sig, fn_name, params

def gen_samples(sig, n=G):
    ids = tokenizer.encode_ordinary(sig)
    hint = '\n    '
    ids += tokenizer.encode_ordinary(hint)
    prompt = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    samples = []
    for _ in range(n):
        with torch.no_grad():
            g = model.generate(prompt, max_new=MAX_NEW, temp=TEMP, top_k=50, eos_id=EOS_ID)
        tokens = g[0][prompt.shape[1]:].tolist()
        if EOS_ID in tokens: tokens = tokens[:tokens.index(EOS_ID)]
        body = tokenizer.decode(tokens)
        full = sig + '\n    ' + body
        samples.append((body, full))
    return samples, prompt

def exec_and_check(full_code, args, sol, fn_name):
    """Execute and check result. Returns (passed, result)."""
    ns = {"__builtins__": __builtins__}
    try:
        exec(full_code, ns)
        fn = next((v for v in ns.values() if callable(v)), None)
        if not fn: return False, None
        r = fn(*args)
        ns2 = {"__builtins__": __builtins__}
        exec(sol, ns2)
        expected = ns2[fn_name](*args)
        return r == expected, r
    except:
        return False, None

print(f"RLPIF on {len(UNSEEN_PROBLEMS)} unseen problems: G={G}, {STEPS} steps")
best_avg = 0

for step in range(1, STEPS + 1):
    batch = random.sample(UNSEEN_PROBLEMS, min(B, len(UNSEEN_PROBLEMS)))
    
    all_outputs = []
    all_advs = []
    
    for prob in batch:
        sol = prob['solution']
        sig, fn_name, params = get_sig_and_fn(sol)
        
        # Generate G samples
        samples, prompt_tensor = gen_samples(sig, G)
        
        # Execute and reward
        rewards = []
        full_codes = []
        for body, full in samples:
            # Test against all test cases
            passed = 0
            for tc in prob['tests']:
                args = [tc[p] for p in params if p in tc]
                ok, _ = exec_and_check(full, args, sol, fn_name)
                if ok: passed += 1
            if passed == len(prob['tests']) and len(prob['tests']) > 0:
                rewards.append(1.0)
            elif passed > 0:
                rewards.append(0.3 * passed / len(prob['tests']))
            else:
                rewards.append(0.0)
            full_codes.append(full)
        
        # GRPO advantage within group
        mean_r = sum(rewards) / G
        std_r = math.sqrt(sum((r - mean_r)**2 for r in rewards) / G + 1e-4)
        advantages = [(r - mean_r) / std_r for r in rewards]
        
        for idx in range(G):
            all_outputs.append((prompt_tensor.clone(), samples[idx][1], advantages[idx]))
    
    # Policy gradient update
    total_loss = 0.0
    updates = 0
    for prompt_tensor, full_code, adv in all_outputs:
        if adv <= 0: continue  # Skip negative advantage samples
        
        # Forward pass on full sequence
        full_seq = prompt_tensor[0]
        body_text = full_code[len(full_code) - len(full_code.split('    ')[-1]):]
        # Actually simpler: decode the prompt + body
        full_ids = prompt_tensor[0].tolist()
        body_ids = tokenizer.encode_ordinary('\n    ' + full_code.split('\n    ', 1)[-1] if '\n    ' in full_code else full_code)
        full_ids = full_ids + body_ids
        full_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
        
        prompt_len = prompt_tensor.shape[1]
        if full_tensor.shape[1] <= prompt_len: continue
        
        labels = full_tensor.clone()
        labels[:, :prompt_len] = -100
        
        logits = model(full_tensor)
        if isinstance(logits, tuple): logits = logits[0]
        
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction='none')
        weight = max(adv * 0.5, 0.05)  # Scale advantage
        total_loss = total_loss + (loss * weight).mean()
        updates += 1
    
    if updates > 0:
        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    
    # Stats
    all_r = [r for _, _, r in all_outputs]
    avg_r = sum(all_r) / len(all_r)
    max_r = max(all_r)
    if avg_r > best_avg: best_avg = avg_r
    
    if step % 10 == 0 or step == 1:
        n_pass = sum(1 for r in all_r if r >= 1.0)
        print(f"Step {step:3d}/{STEPS} | avg_r={avg_r:.3f} | max_r={max_r:.3f} | pass={n_pass}/{len(all_r)} ({n_pass/len(all_r)*100:.0f}%) | updates={updates}")

# Save final model
out_dir = '/home/edward/桌面/llm_test/leetcode_small/runs/rlpif_v3'
os.makedirs(out_dir, exist_ok=True)
torch.save({'model_state_dict': model.state_dict(), 'config': config}, f'{out_dir}/model_final.pt')
print(f"\nDone! Best avg reward: {best_avg:.3f}")
print(f"Model saved to {out_dir}/model_final.pt")
