"""train_pkm.py — Train LeetCodeFormer with PKM memory layers."""
import sys, math, time, random, json, os, re, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LCConfig
from pkm_layer import PKMemory

device = 'cuda'

# =====================================================================
# PKM-Enhanced LeetCodeFormer
# =====================================================================

class LeetCodePKMBlock(torch.nn.Module):
    """Block with standard attention + PKM memory (replaces FFN)."""
    def __init__(self, d_model, n_heads, n_kv_heads=4, 
                 pkm_n_keys=256, pkm_k=8, dropout=0.1, max_seq_len=2048):
        super().__init__()
        from model import RotaryEmbedding, apply_rotary, RMSNorm
        self.d = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_groups = n_heads // n_kv_heads
        
        self.W_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = torch.nn.Linear(d_model, d_model, bias=False)
        
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        self.pkm = PKMemory(d_model, n_keys=pkm_n_keys, k=pkm_k, dropout=dropout)
        
        self.norm1 = RMSNorm(d_model)
        self.drop = torch.nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x, rope_cos=None, rope_sin=None):
        from model import apply_rotary
        B, N, D = x.shape
        
        Q = self.W_q(x).view(B, N, self.n_heads, self.head_dim)
        K = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim)
        V = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim)
        
        if rope_cos is not None:
            Q = Q.transpose(1, 2); K = K.transpose(1, 2)
            Q = apply_rotary(Q, rope_cos, rope_sin)
            K = apply_rotary(K, rope_cos, rope_sin)
            Q = Q.transpose(1, 2); K = K.transpose(1, 2)
        
        if self.n_groups > 1:
            K = K.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            K = K.reshape(B, N, self.n_heads, self.head_dim)
            V = V.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            V = V.reshape(B, N, self.n_heads, self.head_dim)
        
        Q = Q.transpose(1, 2); K = K.transpose(1, 2); V = V.transpose(1, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.W_o(out)
        
        x = self.norm1(x + self.drop(out))
        x = self.pkm(x)
        return x


class LeetCodePKM(torch.nn.Module):
    """LeetCodeFormer with PKM memory in selected layers."""
    def __init__(self, cfg, pkm_layers=(4, 5), pkm_n_keys=256, pkm_k=8):
        super().__init__()
        self.cfg = cfg
        from model import RMSNorm, LeetCodeBlock, RotaryEmbedding
        
        self.embed = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = torch.nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        
        self.blocks = torch.nn.ModuleList()
        for i in range(cfg.n_layers):
            if i in pkm_layers:
                self.blocks.append(LeetCodePKMBlock(
                    d_model=cfg.d_model, n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    pkm_n_keys=pkm_n_keys, pkm_k=pkm_k,
                    dropout=cfg.dropout, max_seq_len=cfg.max_seq_len,
                ))
            else:
                self.blocks.append(LeetCodeBlock(
                    d_model=cfg.d_model, n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads, d_ff=cfg.d_ff,
                    ffn_type='swiglu', dropout=cfg.dropout,
                    max_seq_len=cfg.max_seq_len,
                ))
        
        self.norm_out = torch.nn.LayerNorm(cfg.d_model)
        
        if cfg.share_embeddings:
            self.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight
        else:
            self.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    
    def forward(self, x, targets=None):
        B, N = x.shape
        h = self.embed(x) * (self.cfg.d_model ** 0.5)
        h = self.embed_drop(h)
        
        # Compute RoPE
        cos, sin = None, None
        if hasattr(self, 'rope'):
            t = torch.arange(N, device=x.device).float()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.cfg.d_model // self.cfg.n_heads, 2, device=x.device).float() / (self.cfg.d_model // self.cfg.n_heads)))
            freqs = torch.einsum('i,j->ij', t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        
        for block in self.blocks:
            h = block(h, cos, sin)
        
        h = self.norm_out(h)
        logits = self.lm_head(h)
        
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            return logits, loss
        return logits
    
    @torch.no_grad()
    def generate(self, x, max_new=100, temp=0.5, top_k=20):
        for _ in range(max_new):
            if x.size(1) > self.cfg.max_seq_len:
                x = x[:, -self.cfg.max_seq_len:]
            logits = self.forward(x)
            logits = logits[:, -1, :]
            
            # Repetition penalty
            for b in range(x.size(0)):
                for token in set(x[b].tolist()):
                    logits[b, token] /= 1.2
            
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = -float('inf')
            
            probs = torch.nn.functional.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, 1)
            x = torch.cat([x, next_token], dim=1)
        return x


if __name__ == '__main__':
    # Config
    cfg = LCConfig(
        vocab_size=8192, d_model=512, d_ff=1800,
        n_layers=6, n_heads=8, n_kv_heads=4,
        max_seq_len=2048, dropout=0.1,
        ffn_type='swiglu', cp_rank=64,
        share_embeddings=True,
    )
    
    model = LeetCodePKM(cfg, pkm_layers=(4, 5), pkm_n_keys=256, pkm_k=8).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f'LeetCodePKM model: {total:,} ({total/1e6:.2f}M)')
    
    # Data
    print('Loading dataset...')
    from datasets import load_dataset
    ds = load_dataset('newfacade/LeetCodeDataset', split='train')
    
    train_data = []
    for ex in ds:
        code = ex['completion']
        lines = code.split('\n')
        for i, line in enumerate(lines):
            if 'def ' in line and 'self' in line:
                sig = line.replace('(self, ', '(').replace('(self)', '()')
                sig = re.sub(r':\s*\w+\[?.*?\]?', '', sig)
                sig = re.sub(r'\s*->\s*\w+\[?.*?\]?', '', sig)
                body_lines = []
                indent = len(line) - len(line.lstrip())
                for l in lines[i+1:]:
                    if not l.strip(): continue
                    li = len(l) - len(l.lstrip())
                    if li <= indent: break
                    body_lines.append(l[indent+4:] if len(l) > indent+4 else '')
                if body_lines:
                    compact = '; '.join(b for b in body_lines if b.strip())
                    full = f"{sig} {compact}" if compact else sig
                    if len(full) > 20:
                        train_data.append(full)
                break
    
    basics = [
        "def fibo(n): a,b=0,1; r=[]; for _ in range(n): r.append(a); a,b=b,a+b; return r",
        "def fact(n): return 1 if n<=1 else n*fact(n-1)",
        "def is_prime(n): if n<2: return False; for i in range(2,int(n**0.5)+1): if n%i==0: return False; return True",
        "def rev(s): return s[::-1]", "def avg(l): return sum(l)/len(l) if l else 0",
        "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
        "def circle_area(r): import math; return math.pi*r**2",
    ]
    train_data.extend(basics)
    random.shuffle(train_data)
    print(f'Training examples: {len(train_data)}')
    
    # Evaluation
    EVAL = [
        ("two_sum", "def two_sum(nums, target):"),
        ("contains_duplicate", "def contains_duplicate(nums):"),
        ("missing_number", "def missing_number(nums):"),
        ("first_unique_char", "def first_unique_char(s):"),
        ("reverse_string", "def reverse_string(s):"),
        ("is_palindrome", "def is_palindrome(s):"),
        ("max_subarray", "def max_subarray(nums):"),
        ("merge_sorted", "def merge_sorted(a, b):"),
        ("fizzbuzz", "def fizzbuzz(n):"),
        ("is_power_of_three", "def is_power_of_three(n):"),
    ]
    CHECK = {
        "two_sum": lambda s: 'seen' in s or 'complement' in s,
        "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
        "missing_number": lambda s: '//' in s and 'sum' in s,
        "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
        "reverse_string": lambda s: '[::-1]' in s,
        "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
        "max_subarray": lambda s: 'max_sum' in s or 'cur_sum' in s,
        "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
        "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
        "is_power_of_three": lambda s: '%' in s and '//' in s,
    }
    
    @torch.no_grad()
    def evaluate(best_of_n=1, temp=0.5):
        model.eval()
        correct = 0
        for name, sig in EVAL:
            best_sol = ""
            for _ in range(best_of_n):
                prompt = f"{sig}\n"
                inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
                out = model.generate(inp, max_new=120, temp=temp, top_k=30)
                gen = tok.decode(out[0].tolist())
                sol = gen[len(prompt):].strip()
                if len(sol) > len(best_sol):
                    best_sol = sol
            rule = CHECK.get(name, lambda s: False)
            if rule(best_sol): correct += 1
        return correct
    
    # Training loop
    N_STEPS = 30000
    SEQ_LEN = 256
    BATCH_SIZE = 4
    t0 = time.time()
    best_score = 0
    
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    
    print('\nTraining...')
    for step in range(N_STEPS):
        lr = 3e-4 * step / 100 if step < 100 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
        for g in opt.param_groups: g['lr'] = lr
        
        model.train()
        xs, ys = [], []
        for _ in range(BATCH_SIZE):
            ex = random.choice(train_data)
            i = tok.encode(ex, add_bos=True)
            if len(i) > SEQ_LEN + 1: i = i[:SEQ_LEN+1]
            elif len(i) < SEQ_LEN + 1: i = i + [pad] * (SEQ_LEN + 1 - len(i))
            xs.append(torch.tensor(i[:SEQ_LEN]))
            ys.append(torch.tensor(i[1:SEQ_LEN+1]))
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        if step % 2000 == 0:
            et = time.time() - t0
            score = evaluate(best_of_n=5, temp=0.4)
            best_score = max(best_score, score)
            print(f'step {step}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')
    
    # Final eval
    print(f'\n{"="*50}')
    print(f'PKM Training Complete | Best score: {best_score}/10')
    for n in [1, 5, 10, 20]:
        s = evaluate(best_of_n=n, temp=0.4)
        print(f'  Best-of-{n}: {s}/10')
    print(f'{"="*50}')
    
    os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
    torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/pkm_model.pt')
    print('Saved')
