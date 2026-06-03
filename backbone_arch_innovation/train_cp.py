"""
train_cp.py: Train CP-Transformer (12 layers) vs Standard Transformer (6 layers)
"""
import sys, math, time, random, json
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/liquidtron')

import importlib.util
spec = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer()
pad = tok.pad_id

from cp_transformer import CPTransformer, CPTConfig, configs
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

PROMPTS = [
    "def add(a,b): return a+b",
    "def sub(a,b): return a-b",
    "def mul(a,b): return a*b",
    "def div(a,b): return None if b==0 else a/b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_even(n): return n%2==0",
    "def is_prime(n):\n    if n<2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
    "def rev(s): return s[::-1]",
    "def avg(l): return sum(l)/len(l) if l else 0",
    "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
    "def circle_area(r): import math; return math.pi*r**2",
    "def safe_div(a,b):\n    try: return a/b\n    except: return None",
    "def max_of_two(a,b): return a if a>b else b",
    "def min_of_two(a,b): return a if a<b else b",
    "def abs_val(x): return x if x>=0 else -x",
    "def power(b,e): return b**e",
    "def str_len(s): return len(s)",
    "def is_positive(n): return n>0",
    "def double(n): return n*2",
    "def square(n): return n*n",
    "def cube(n): return n*n*n",
    "def first_char(s): return s[0] if s else ''",
    "def last_char(s): return s[-1] if s else ''",
    "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
    "def sum_list(l): return sum(l)",
    "def max_list(l): return max(l) if l else None",
    "def range_sum(n): return n*(n+1)//2",
    "def is_sorted(l): return all(l[i]<=l[i+1] for i in range(len(l)-1))",
    "def greet(n): return f'Hello, {n}!'",
    "def to_upper(s): return s.upper()",
    "def to_lower(s): return s.lower()",
    "def even_list(n): return [i for i in range(n) if i%2==0]",
    "def reverse_list(l): return l[::-1]",
    "def unique(l): return list(set(l))",
    "def celsius_to_f(c): return c*9/5+32",
    "def is_pal_num(n): return str(n)==str(n)[::-1]",
    "def digit_sum(n): return sum(int(d) for d in str(n))",
    "def gcd(a,b): return a if b==0 else gcd(b,a%b)",
    "def lcm(a,b): return a*b//gcd(a,b)",
    "def is_sq(n): return int(n**0.5)**2==n",
    "def is_pow2(n): return n>0 and (n&(n-1))==0",
    "def hamming(a,b): return sum(c1!=c2 for c1,c2 in zip(a,b))",
]

TEST_PROMPTS = [
    "def fibo(n):",
    "def is_prime(n):",
    "def pal(s):",
    "def circle_area(r):",
    "def safe_div(a,b):",
    "def rev(s):",
    "def avg(l):",
    "def is_even(n):",
    "def max_of_two(a,b):",
    "def fact(n):",
]

def make_batch(batch_size, seq_len, prompts, tok, pad):
    xs, ys = [], []
    for _ in range(batch_size):
        p = random.choice(prompts)
        i = tok.encode(p, add_bos=True)
        if len(i) > seq_len + 1:
            i = i[:seq_len + 1]
        elif len(i) < seq_len + 1:
            i = i + [pad] * (seq_len + 1 - len(i))
        xs.append(torch.tensor(i[:seq_len]))
        ys.append(torch.tensor(i[1:seq_len+1]))
    return torch.stack(xs), torch.stack(ys)

def evaluate(model, prompts, tok, device, temp=0.3, top_k=20):
    model.eval()
    correct = 0
    results = []
    for p in prompts:
        fn_name = p.split('(')[0].split('def ')[1].strip()
        inp = torch.tensor([tok.encode(p, add_bos=True)], device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=80, temp=temp, top_k=top_k)
        txt = tok.decode(out[0].tolist())
        
        ok = False
        if fn_name == 'fibo' and ('a,b=' in txt or 'a,b =' in txt) and 'range' in txt:
            ok = True
        elif fn_name == 'is_prime' and ('n%' in txt or 'for i' in txt or 'int(n' in txt):
            ok = True
        elif fn_name == 'pal' and ('[::-1]' in txt or 'replace' in txt):
            ok = True
        elif fn_name == 'circle_area' and ('pi' in txt and 'r**' in txt):
            ok = True
        elif fn_name == 'safe_div' and ('try' in txt):
            ok = True
        elif fn_name == 'rev' and ('[::-1]' in txt):
            ok = True
        elif fn_name == 'avg' and ('sum' in txt and 'len' in txt):
            ok = True
        elif fn_name == 'is_even' and ('%' in txt):
            ok = True
        elif fn_name == 'max_of_two' and ('if' in txt and 'else' in txt):
            ok = True
        elif fn_name == 'fact' and ('fact(' in txt or 'n-1' in txt):
            ok = True
        
        if ok:
            correct += 1
        results.append((fn_name, ok, txt[:80]))
    return correct, results


def train_model(name, model, prompts, test_prompts, tok, pad, device,
                n_steps=20000, batch_size=4, seq_len=256, lr=3e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    t0 = time.time()
    best_loss = float('inf')
    
    for step in range(n_steps):
        if step < 100:
            lr_i = lr * (step + 1) / 100
        else:
            lr_i = lr * (0.1 + 0.9 * (1 + math.cos(math.pi * (step - 100) / (n_steps - 100))) / 2)
        for g in opt.param_groups:
            g['lr'] = lr_i
        
        model.train()
        x, y = make_batch(batch_size, seq_len, prompts, tok, pad)
        x, y = x.to(device), y.to(device)
        
        logits, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        
        losses.append(loss.item())
        if loss.item() < best_loss:
            best_loss = loss.item()
        
        if step % 5000 == 0:
            correct, results = evaluate(model, test_prompts[:5], tok, device)
            print(f'  step={step}: loss={loss.item():.4f}, best={best_loss:.4f}, eval={correct}/5')
    
    et = time.time() - t0
    correct, results = evaluate(model, test_prompts, tok, device)
    
    print(f'\n=== {name} Results ===')
    print(f'  Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    print(f'  Best loss: {best_loss:.4f}')
    print(f'  Time: {et:.0f}s ({n_steps} steps)')
    print(f'  Score: {correct}/{len(test_prompts)}')
    for fn_name, ok, out in results:
        mark = "✓" if ok else "✗"
        print(f'  [{fn_name:20s}] {mark} {out[:60]}')
    
    return best_loss, correct, results


# ---- Run ----
print('\n' + '='*60)
print('TRAINING: CP-Transformer (12 layers, CP-FFN)')
print('='*60)

cp_cfg = configs['cp_transformer']
model_cp = CPTransformer(cp_cfg).to(device)
cp_loss, cp_score, cp_results = train_model(
    'CP-Transformer', model_cp, PROMPTS, TEST_PROMPTS, tok, pad, device
)

print('\n' + '='*60)
print('TRAINING: Standard Transformer (6 layers)')
print('='*60)

# Load standard transformer model (for true comparison)
spec_m = importlib.util.spec_from_file_location('m', 'experiments/liquidtron/model.py')
mod = importlib.util.module_from_spec(spec_m)
spec_m.loader.exec_module(mod)

tf_cfg = mod.configs['transformer-16M']
model_tf = mod.TransformerBaseline(tf_cfg).to(device)
tf_loss, tf_score, tf_results = train_model(
    'Standard Transformer', model_tf, PROMPTS, TEST_PROMPTS, tok, pad, device
)

print('\n' + '='*60)
print('FINAL COMPARISON')
print('='*60)
print(f'  CP-Transformer (12 layers):  {cp_loss:.4f} loss, {cp_score}/{len(TEST_PROMPTS)} code gen ({sum(p.numel() for p in model_cp.parameters())/1e6:.2f}M)')
print(f'  Standard Transformer (6L):   {tf_loss:.4f} loss, {tf_score}/{len(TEST_PROMPTS)} code gen ({sum(p.numel() for p in model_tf.parameters())/1e6:.2f}M)')

results = {
    'cp_transformer': {'loss': cp_loss, 'score': cp_score, 'params': sum(p.numel() for p in model_cp.parameters())/1e6,
                        'layers': cp_cfg.n_layers, 'results': [(fn, ok) for fn, ok, _ in cp_results]},
    'standard_transformer': {'loss': tf_loss, 'score': tf_score, 'params': sum(p.numel() for p in model_tf.parameters())/1e6,
                              'layers': 6, 'results': [(fn, ok) for fn, ok, _ in tf_results]},
}
with open('experiments/liquidtron/cp_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print('\nResults saved to experiments/liquidtron/cp_results.json')
