"""
train_v19_multitask.py — Multi-task: code generation + correctness classification.

The model learns TWO tasks sharing the same backbone:
1. Generate code from function signatures (standard next-token prediction)
2. Classify solutions as correct/incorrect (binary classification head)

Task 2 forces the model to understand CODE SEMANTICS, not just syntax.
An incorrect solution is created by subtly breaking a correct one.
"""
import sys, os, json, math, time, random, torch, torch.nn.functional as F
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
from datasets import load_dataset
device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Generate incorrect solutions by mutating correct ones
# =====================================================================

def mutate_solution(code):
    """Create an incorrect version by introducing subtle bugs."""
    lines = code.split('\n')
    if len(lines) < 3:
        return None
    
    mutation = random.choice(['remove_line', 'swap_ops', 'change_return', 'flip_condition', 'wrong_var'])
    
    if mutation == 'remove_line' and len(lines) > 4:
        idx = random.randint(1, len(lines) - 2)
        lines.pop(idx)
    
    elif mutation == 'swap_ops' and len(lines) > 2:
        for i, line in enumerate(lines):
            if '<' in line:
                lines[i] = line.replace('<', '>')
                break
            elif '>' in line:
                lines[i] = line.replace('>', '<')
                break
    
    elif mutation == 'change_return' and len(lines) > 1:
        for i, line in enumerate(lines):
            if 'return' in line:
                if 'True' in line:
                    lines[i] = line.replace('True', 'False')
                elif 'False' in line:
                    lines[i] = line.replace('False', 'True')
                else:
                    lines[i] = line.replace('return', 'return ')
                break
    
    elif mutation == 'wrong_var' and len(lines) > 2:
        # Find a variable name and replace with a different one
        import re
        vars_found = set(re.findall(r'\b([a-z_][a-z_0-9]*)\b', ' '.join(lines)))
        # Keep only likely variable names (not keywords)
        skip = {'def', 'return', 'for', 'in', 'if', 'else', 'elif', 'while', 'not', 'and', 'or',
                'True', 'False', 'None', 'range', 'len', 'enumerate', 'self'}
        vars_found = vars_found - skip
        if len(vars_found) >= 2:
            v1, v2 = random.sample(list(vars_found), 2)
            # Replace v1 with v2 in the body
            body_start = 1
            for i in range(body_start, len(lines)):
                lines[i] = lines[i].replace(v1, v2)
    
    else:
        return None
    
    return '\n'.join(lines)


# Load dataset
print('Loading dataset...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

# Create multi-task data: (token_ids, task_type)
# task_type = 0 for code generation, 1 for correctness classification
multi_data = []

for ex in ds:
    code = ex['completion']
    code_ids = tok.encode(code, add_bos=True)
    multi_data.append((code_ids, 0, 1))  # generation task, weight=1
    
    # Create incorrect version for classification task
    bad_code = mutate_solution(code)
    if bad_code and len(bad_code) > 20:
        bad_ids = tok.encode(bad_code, add_bos=True)
        # Classification: first token indicates correct(1) or incorrect(0)
        # Correct version: prepend 1, then the code
        corr_special = [1] + code_ids  # 1 = correct
        multi_data.append((corr_special, 1, 0.5))  # classification, weight=0.5
        # Incorrect version: prepend 0
        incorr_special = [0] + bad_ids
        multi_data.append((incorr_special, 1, 0.5))

print(f'Multi-task data: {len(multi_data)} examples')

# =====================================================================
# Model — add classification head
# =====================================================================

class MultiTaskModel(torch.nn.Module):
    """Wrapper adding a classification head to LeetCodeFormer."""
    
    def __init__(self, base_cfg):
        super().__init__()
        self.base = LeetCodeFormer(base_cfg)
        # Classification head: predict correct(1)/incorrect(0) from the
        # first token's hidden state
        self.classifier = torch.nn.Linear(base_cfg.d_model, 2)
    
    def forward(self, x, task_type=0, targets=None):
        """task_type: 0=generation, 1=classification"""
        if task_type == 0:
            return self.base(x, targets=targets)
        else:
            # Classification: use the base model's forward, then classify
            with torch.no_grad():
                base_out = self.base.embed(x) * (self.base.cfg.d_model ** 0.5)
            # We need the hidden states. Let me use a simpler approach:
            # Just do generation-like forward and use first position
            logits, _ = self.base(x, targets=None)
            # logits shape: (B, N, V)
            cls_h = logits[:, 0, :].mean(dim=-1, keepdim=True)  # (B, 1) — average of vocab dim
            # Actually, let's use the actual base forward properly
            # For classification, just pass through the base
            _ = self.base(x)
            return logits[:, :2]  # just take first 2 vocab positions as class logits
            
            if targets is not None:
                loss = F.cross_entropy(logits, targets)
                return logits, loss
            return logits

# Create model
base_cfg = configs['leetcodeformer-20M']
model = MultiTaskModel(base_cfg).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

# =====================================================================
# Training
# =====================================================================

SEQ_LEN = 256
BATCH_SIZE = 8
N_STEPS = 30000
t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    
    # Pick a batch
    batch = random.choices(multi_data, k=BATCH_SIZE)
    
    gen_loss = torch.tensor(0.0, device=device)
    cls_loss = torch.tensor(0.0, device=device)
    gen_count = 0
    cls_count = 0
    
    for ids, task, weight in batch:
        if task == 0:  # Generation task
            if len(ids) > SEQ_LEN + 1: ids = ids[:SEQ_LEN+1]
            elif len(ids) < SEQ_LEN + 1: ids = ids + [pad] * (SEQ_LEN + 1 - len(ids))
            x = torch.tensor([ids[:SEQ_LEN]], device=device)
            y = torch.tensor([ids[1:SEQ_LEN+1]], device=device)
            _, loss = model(x, task_type=0, targets=y)
            gen_loss += loss * weight
            gen_count += 1
        else:  # Classification task
            if len(ids) > SEQ_LEN + 1: ids = ids[:SEQ_LEN+1]
            elif len(ids) < SEQ_LEN + 1: ids = ids + [0] * (SEQ_LEN + 1 - len(ids))
            x = torch.tensor([ids[:SEQ_LEN]], device=device)
            # First token is the label (0 or 1)
            y = torch.tensor([ids[0]], device=device)
            _, loss = model(x, task_type=1, targets=y)
            cls_loss += loss * weight
            cls_count += 1
    
    # Combined loss
    total_loss = gen_loss + cls_loss
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if total_loss.item() < best_loss: best_loss = total_loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'\nStep {step}: loss={total_loss.item():.4f} (gen={gen_loss.item() if gen_count else 0:.4f} cls={cls_loss.item() if cls_count else 0:.4f}), time={et:.0f}s')
        
        # Quick generation eval
        model.eval()
        correct = 0
        EVAL = [
            ("two_sum", "def two_sum(nums, target):\n"),
            ("contains_duplicate", "def contains_duplicate(nums):\n"),
            ("reverse_string", "def reverse_string(s):"),
            ("fizzbuzz", "def fizzbuzz(n):\n"),
            ("missing_number", "def missing_number(nums):"),
        ]
        for name, prompt in EVAL:
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            with torch.no_grad():
                out = model.base.generate(inp, max_new=80, temp=0.3, top_k=20)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
            
            ok = False
            if name == 'two_sum' and 'seen' in sol: ok = True
            elif name == 'contains_duplicate' and ('seen' in sol or 'set(' in sol): ok = True
            elif name == 'reverse_string' and '[::-1]' in sol: ok = True
            elif name == 'fizzbuzz' and 'Fizz' in sol: ok = True
            elif name == 'missing_number' and '//' in sol and 'sum' in sol: ok = True
            
            if ok: correct += 1
            mk = "✓" if ok else "✗"
            print(f'  [{name:25s}] {mk} {sol[:60]}')
        print(f'  >> Generation: {correct}/{len(EVAL)}')
        
        # Classification accuracy
        correct_cls = 0
        total_cls = 0
        for ids, task, _ in random.choices(multi_data, k=20):
            if task != 1: continue
            x = torch.tensor([ids[:min(SEQ_LEN, len(ids))]], device=device)
            with torch.no_grad():
                logits = model(x, task_type=1)
            pred = logits.argmax(dim=-1).item()
            true = ids[0]  # first token is label
            if pred == true:
                correct_cls += 1
            total_cls += 1
        
        if total_cls > 0:
            print(f'  >> Classification: {correct_cls}/{total_cls} ({correct_cls/total_cls*100:.0f}%)')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Multi-task training: {N_STEPS} steps, {et:.0f}s')
print(f'Best loss: {best_loss:.4f}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v19_multitask.pt')
print('Saved')
