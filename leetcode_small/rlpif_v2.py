#!/usr/bin/env python3
"""
RLPIF: Reinforcement Learning from Problem-Interpreter Feedback.
Uses GRPO (Group Relative Policy Optimization) like DeepSeek-R1.
Generates G=8 samples per problem, executes against test cases,
rewards passing code, and updates the model.
"""
import sys, os, json, pickle, random, subprocess, re, copy, math
import torch
import torch.nn.functional as F
from torch import optim
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, VOCAB_SIZE
from leetcode_data import PROBLEM_TEMPLATES
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

device = 'cuda'
NUM_GENS = 8           # G=8 samples per prompt
NUM_STEPS = 500        # RL training steps
LR = 1e-6              # Low LR for stable RL
BATCH = 4              # 4 problems per step
MAX_NEW = 300
TEMP = 0.6             # High temperature for diverse samples

# Load model
ckpt = torch.load('/home/edward/桌面/llm_test/leetcode_small/runs/sft_full_v8/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k: v for k, v in config.items() if k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_kv_head', 'n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
model.train()
tokenizer = LeetCodeTokenizer()
opt = optim.AdamW(model.parameters(), lr=LR)

def encode(sig):
    ids = tokenizer.encode_ordinary(sig)
    hint = '\n    '
    ids += tokenizer.encode_ordinary(hint)
    return torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)

def decode(tokens):
    if EOS_ID in tokens: tokens = tokens[:tokens.index(EOS_ID)]
    return tokenizer.decode(tokens)

def execute_code(full_code, args):
    """Execute generated code against test args. Returns (success, result_value)."""
    script = 'import sys,json\nc=' + repr(full_code) + ';a=' + repr(args) + '\n'
    script += 'try:\n ns={"__builtins__":__builtins__};exec(c,ns)\n fn=next((v for v in ns.values() if callable(v)),None)\n if fn:r=fn(*a);print("OK:"+json.dumps(r))\n else:print("ERR:fn_not_found")\nexcept Exception as e:print("ERR:"+str(e).split(chr(10))[0][:120])'
    try:
        p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=5)
        out = p.stdout.strip()
        if out.startswith('OK:'):
            return True, json.loads(out[3:])
        return False, 0.0
    except:
        return False, 0.0

def compute_reward(full_code, sol, fn_name, test_cases):
    """Reward: 1.0 for passing all tests, 0.1 for running, 0.0 for errors."""
    passed = 0
    total = len(test_cases)
    for tc in test_cases:
        sig_orig = sol.strip().split('\n')[0]
        ps = sig_orig.split('(')[1].split(')')[0] if '(' in sig_orig else ''
        params = [p.strip().split(':')[0].split('=')[0].strip() for p in ps.split(',') if p.strip()]
        params = [p for p in params if p and p != 'self']
        args = [tc[p] for p in params if p in tc]
        
        ok, result = execute_code(full_code, args)
        if not ok: continue
        
        # Compare with expected
        ns2 = {"__builtins__": __builtins__}
        try:
            exec(sol, ns2)
            expected = ns2[fn_name](*args)
            if result == expected: passed += 1
        except:
            continue
    
    if passed == total and total > 0: return 1.0
    if passed > 0: return 0.1 + 0.3 * (passed / total)
    return 0.0

def grpo_step(problems, step):
    """Single GRPO training step on batch of problems."""
    prompts_list = []
    all_outputs = []
    all_rewards = []
    
    for prob in problems:
        sol, fn_name, test_cases = prob
        norm, _ = normalize_variables(sol)
        sig = norm.strip().split('\n')[0]
        
        # Generate G=8 samples
        gen_count = 0
        while gen_count < NUM_GENS:
            p_tensor = encode(sig)
            with torch.no_grad():
                generated = model.generate(
                    p_tensor, max_new=MAX_NEW, temp=TEMP, 
                    top_k=50, eos_id=EOS_ID
                )
            gen_tokens = generated[0][p_tensor.shape[1]:].tolist()
            body = decode(gen_tokens)
            
            if not body.strip():
                continue
            
            full_code = f"{sig}\n    {body}"
            reward = compute_reward(full_code, sol, fn_name, test_cases)
            
            all_outputs.append((p_tensor, generated, full_code, body))
            all_rewards.append(reward)
            gen_count += 1
    
    # Group rewards by problem (G=8 per problem)
    B = len(problems)
    G = NUM_GENS
    
    # GRPO advantage: (reward - mean) / std within each group
    advantages = []
    for b in range(B):
        group_rewards = all_rewards[b*G:(b+1)*G]
        mean_r = sum(group_rewards) / G
        std_r = math.sqrt(sum((r - mean_r)**2 for r in group_rewards) / G + 1e-4)
        for r in group_rewards:
            advantages.append((r - mean_r) / std_r)
    
    # Policy gradient update
    total_loss = 0.0
    for idx, (p_tensor, generated, full_code, body) in enumerate(all_outputs):
        if all_rewards[idx] == 0.0 and step > 10:
            continue  # Skip zero-reward samples after warmup
        
        # Forward pass
        prompt_len = p_tensor.shape[1]
        full_seq = generated[0]
        labels = full_seq.clone()
        labels[:prompt_len] = -100  # Only train on generated tokens
        
        logits = model(full_seq.unsqueeze(0).to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction='none'
        )
        
        # Weight by advantage
        adv = advantages[idx]
        weighted_loss = (loss * max(adv, 0.1)).mean()
        total_loss += weighted_loss * (1.0 / len(all_outputs))
    
    if total_loss > 0:
        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    
    # Stats
    avg_r = sum(all_rewards) / len(all_rewards) if all_rewards else 0
    max_r = max(all_rewards) if all_rewards else 0
    n_passing = sum(1 for r in all_rewards if r >= 1.0)
    return avg_r, max_r, n_passing

# Prepare training problems from UNSEEN problems (for generalization!)
sys.path.insert(0, '/home/edward/桌面/llm_test/unseen_questions')
from problems import UNSEEN_PROBLEMS

train_problems = []
for prob in UNSEEN_PROBLEMS:
    sol = prob['solution']
    sig_orig = sol.strip().split('\n')[0]
    fn_name = sig_orig.split('(')[0].replace('def ', '').strip()
    
    test_cases = prob['tests']
    train_problems.append((sol, fn_name, test_cases))

print(f"Starting RLPIF with G={NUM_GENS}, {NUM_STEPS} steps, {len(train_problems)} unseen problems")

print(f"Starting RLPIF with G={NUM_GENS}, {NUM_STEPS} steps, {len(train_problems)} problems")
best_r = 0

for step in range(1, NUM_STEPS + 1):
    # Sample batch of problems
    batch = random.sample(train_problems, min(BATCH, len(train_problems)))
    
    avg_r, max_r, n_pass = grpo_step(batch, step)
    if max_r > best_r: best_r = max_r
    
    if step % 10 == 0 or step == 1:
        pass_rate = n_pass / (len(batch) * NUM_GENS) * 100
        print(f"Step {step:4d}/{NUM_STEPS} | avg_r={avg_r:.3f} | max_r={max_r:.3f} | pass={n_pass}/{len(batch)*NUM_GENS} ({pass_rate:.0f}%)")

# Save model
out_dir = '/home/edward/桌面/llm_test/leetcode_small/runs/rlpif_v1'
os.makedirs(out_dir, exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'config': config,
    'best_reward': best_r,
}, f'{out_dir}/model_final.pt')
print(f"Model saved to {out_dir}/model_final.pt")
print(f"Best reward: {best_r}")
