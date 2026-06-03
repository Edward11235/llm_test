"""
train_v18_smallvocab.py — 1024-vocab tokenizer + 19% larger backbone.

Backbone: 18.9M (vs 15.8M baseline, +19% increase)
Embed: 0.52M (vs 4.19M baseline, saved from smaller vocab)
Total: ~19.4M (under 20M budget)
"""
import sys, os, json, math, time, random, torch, torch.nn.functional as F
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

# Load the dataset for training
from datasets import load_dataset
from tokenizers import Tokenizer

# Load our custom 1024-token tokenizer
tokenizer = Tokenizer.from_file('experiments/leetcodeformer/runs/tokenizer_1024.json')
V = tokenizer.get_vocab_size()
PAD_ID = 0
print(f'Tokenizer vocab: {V}')

# Build model
from model import LeetCodeFormer

class SmallVocabConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

cfg = SmallVocabConfig(
    vocab_size=V, d_model=512, d_ff=2048,
    n_layers=6, n_heads=8, n_kv_heads=4,
    max_seq_len=1024, dropout=0.1,
    ffn_type='gelu', cp_rank=64,
    share_embeddings=True,
)

device = 'cuda'
model = LeetCodeFormer(cfg).to(device)
total = sum(p.numel() for p in model.parameters())
embed = sum(p.numel() for p in model.embed.parameters())
backbone = total - embed
print(f'Model: {total:,} ({total/1e6:.2f}M) — embed={embed/1e6:.2f}M backbone={backbone/1e6:.2f}M')
print(f'Backbone increase: {(backbone/15.8e6 - 1)*100:.0f}%')

# Load training data
print('Loading dataset...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

# Encode all training data
train_encoded = []
for ex in ds:
    code = ex['completion']
    enc = tokenizer.encode(code)
    train_encoded.append(enc.ids)
print(f'Encoded {len(train_encoded)} training examples')

# Add basic patterns too
BASIC_PATTERNS = [
    "def add(a,b): return a+b", "def sub(a,b): return a-b",
    "def mul(a,b): return a*b", "def div(a,b): return None if b==0 else a/b",
    "def fibo(n): a,b=0,1; r=[]\nfor _ in range(n): r.append(a); a,b=b,a+b\nreturn r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_even(n): return n%2==0",
    "def rev(s): return s[::-1]", "def avg(l): return sum(l)/len(l) if l else 0",
    "def circle_area(r): import math; return math.pi*r**2",
]

for p in BASIC_PATTERNS:
    enc = tokenizer.encode(p)
    train_encoded.append(enc.ids)

print(f'Total training examples: {len(train_encoded)}')

# Evaluation
EVAL_PROBLEMS = [
    ("two_sum", "def two_sum(nums, target):"),
    ("contains_duplicate", "def contains_duplicate(nums):"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):"),
    ("max_subarray", "def max_subarray(nums):"),
    ("merge_sorted", "def merge_sorted(a,b):"),
    ("fizzbuzz", "def fizzbuzz(n):"),
    ("is_power_of_three", "def is_power_of_three(n):"),
]

def encode_eval_prompt(text):
    return tokenizer.encode(text).ids

def decode(ids):
    return tokenizer.decode(ids)

@torch.no_grad()
def generate(model, prompt_ids, max_new=100, temp=0.3, top_k=20):
    x = torch.tensor([prompt_ids], device=device)
    for _ in range(max_new):
        if x.size(1) > 1024: x = x[:, -1024:]
        logits = model(x)
        logits = logits[:, -1, :]
        if top_k > 0:
            vals, _ = torch.topk(logits, top_k)
            logits[logits < vals[:, -1:]] = -float('inf')
        probs = F.softmax(logits / temp, dim=-1)
        next_token = torch.multinomial(probs, 1)
        x = torch.cat([x, next_token], dim=1)
    return x[0].tolist()

def evaluate():
    model.eval()
    correct = 0
    for name, sig in EVAL_PROBLEMS:
        prompt_ids = tokenizer.encode(f"{sig}\n").ids
        gen_ids = generate(model, prompt_ids, max_new=100)
        gen_text = tokenizer.decode(gen_ids)
        prompt_text = f"{sig}\n"
        sol = gen_text[len(prompt_text):].strip()
        
        ok = False
        if name == 'two_sum' and ('seen' in sol or 'complement' in sol): ok = True
        elif name == 'contains_duplicate' and ('seen' in sol or 'set(' in sol): ok = True
        elif name == 'missing_number' and ('//' in sol and 'sum' in sol): ok = True
        elif name == 'first_unique_char' and ('get(' in sol or 'cnt' in sol): ok = True
        elif name == 'reverse_string' and ('[::-1]' in sol): ok = True
        elif name == 'is_palindrome' and ('isalnum' in sol or 'alnum' in sol): ok = True
        elif name == 'max_subarray' and ('max_sum' in sol or 'mx' in sol): ok = True
        elif name == 'merge_sorted' and ('extend' in sol or ('while' in sol and 'append' in sol)): ok = True
        elif name == 'fizzbuzz' and ('Fizz' in sol and 'Buzz' in sol): ok = True
        elif name == 'is_power_of_three' and ('%' in sol and '//' in sol): ok = True
        
        if ok: correct += 1
        mk = "✓" if ok else "✗"
        print(f'  [{name:25s}] {mk} {sol[:70]}')
    return correct

# Training
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
BATCH_SIZE = 8
SEQ_LEN = 256
N_STEPS = 30000
t0 = time.time()
best_loss = float('inf')

for step in range(N_STEPS):
    lr = 2e-4
    if step < 100: lr = 2e-4 * (step+1)/100
    else: lr = 2e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ids = random.choice(train_encoded)
        if len(ids) > SEQ_LEN + 1: ids = ids[:SEQ_LEN+1]
        elif len(ids) < SEQ_LEN + 1: ids = ids + [PAD_ID] * (SEQ_LEN + 1 - len(ids))
        xs.append(torch.tensor(ids[:SEQ_LEN]))
        ys.append(torch.tensor(ids[1:SEQ_LEN+1]))
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if loss.item() < best_loss: best_loss = loss.item()
    
    if step % 5000 == 0:
        et = time.time() - t0
        print(f'\nStep {step}: loss={loss.item():.4f}, best={best_loss:.4f}, time={et:.0f}s')
        s = evaluate()
        print(f'  >> Score: {s}/10')

et = time.time() - t0
print(f'\n{"="*50}')
print(f'Training: {N_STEPS} steps, {et:.0f}s, best_loss={best_loss:.4f}')
print(f'(Small vocab: 1024 tokens, backbone: {backbone/1e6:.1f}M, +{(backbone/15.8e6-1)*100:.0f}%)')
print(f'\nFinal:')
final = evaluate()
print(f'\nFINAL SCORE: {final}/10')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/v18_smallvocab.pt')
print('Saved')
