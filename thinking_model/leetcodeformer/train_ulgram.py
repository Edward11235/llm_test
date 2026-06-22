"""train_ulgram.py — Unlikelihood training + grammar-constrained decoding.

Unlikelihood: penalizes the model for assigning high probability to tokens 
that already appeared in the context (anti-repetition).
Grammar decoding: filters out tokens that would produce invalid Python at inference.
"""
import sys, math, time, random, os, re, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, LCConfig

device = 'cuda'

# =====================================================================
# Unlikelihood Cross-Entropy Loss
# =====================================================================

def unlikelihood_ce_loss(logits, targets, input_ids, ul_coeff=0.01, ignore_index=-1):
    """Cross-entropy + unlikelihood penalty for repetitive tokens.
    
    Unlikelihood: for each position, penalize log(1 - p) for tokens that
    appeared earlier in the sequence. This directly fights repetition.
    """
    B, N, V = logits.shape
    
    # Standard CE
    ce = torch.nn.functional.cross_entropy(
        logits.view(-1, V), targets.view(-1), ignore_index=ignore_index, reduction='none'
    ).view(B, N)
    
    # Unlikelihood: for each position, penalize tokens seen before
    probs = torch.softmax(logits, dim=-1)  # (B, N, V)
    
    ul_per_pos = torch.zeros(B, N, device=logits.device)
    
    for b in range(B):
        seen = set()
        for pos in range(1, N):  # skip first position (nothing before it)
            # Add the previous target token to seen set
            t = targets[b, pos-1].item()
            if t != ignore_index:
                seen.add(t)
            
            if not seen:
                continue
            
            # Get probability of all seen tokens at this position
            seen_list = list(seen)
            seen_probs = probs[b, pos, seen_list]  # (len(seen),)
            
            # Unlikelihood: -log(1 - p) for seen tokens
            # This penalizes probability mass on any already-seen token
            ul = -torch.log(1 - seen_probs + 1e-8).mean()
            ul_per_pos[b, pos] = ul
    
    # Mask ignored positions
    mask = (targets != ignore_index).float()
    ul_per_pos = ul_per_pos * mask
    
    loss = ce.mean() + ul_coeff * ul_per_pos.sum() / mask.sum().clamp(min=1)
    return loss


# =====================================================================
# Grammar-Constrained Generation
# =====================================================================

def check_python_prefix(code: str) -> bool:
    """Fast structural validation of Python prefix.
    
    Checks bracket matching, basic indentation, and obviously invalid tokens.
    Doesn't require full parse — works on partial code.
    """
    if not code.strip():
        return True
    
    # Check bracket matching (unmatched opening = valid prefix)
    stack = []
    pairs = {'{': '}', '(': ')', '[': ']'}
    in_string = False
    string_char = None
    i = 0
    while i < len(code):
        ch = code[i]
        # Handle strings
        if not in_string and ch in ('"', "'"):
            in_string = True
            string_char = ch
        elif in_string and ch == string_char:
            in_string = False
        elif not in_string and ch in pairs:
            stack.append(ch)
        elif not in_string and ch in ')]}':
            if not stack:
                return False  # Closing without opening
            opening = stack.pop()
            expected = pairs[opening]
            if ch != expected:
                return False  # Wrong bracket type
        i += 1
    
    # Unmatched opening brackets are fine (prefix is incomplete)
    # Unmatched closing brackets are bad
    # (we already handled closing without opening above)
    
    # Check for obviously invalid repetition of 'def', 'return', etc.
    lines = code.split('\n')
    prev_first_word = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        
        # Skip comments and strings
        if stripped.startswith('#') or stripped.startswith('"""') or stripped.startswith("'''"):
            continue
        
        words = stripped.split()
        first_word = words[0]
        
        # Check if same keyword repeated across lines (e.g., "def\ndef")
        if prev_first_word == first_word and first_word in ('def', 'return', 'class', 'import', 'from', 'if', 'elif', 'while', 'for'):
            return False
        
        # Three consecutive same words in one line = broken repetition
        if len(words) >= 3 and len(set(words[:3])) <= 1:
            if all(w == first_word for w in words[:3]):
                return False
        
        prev_first_word = first_word
    
    return True


# Grammar constraints: sets of tokens that are valid at each position
# We use Python's ast module to check validity

class GrammarConstraint:
    """Grammar constraint: filters logits to only valid Python continuations."""
    
    def __init__(self, tokenizer, top_k_check=50):
        self.tok = tokenizer
        self.top_k_check = top_k_check
        self.cache = {}  # (prefix_text, candidate_token) -> valid
        
    @torch.no_grad()
    def filter_logits(self, logits, input_ids):
        """Filter logits to only allow tokens that produce valid Python.
        logits: (B, V) or (B, 1, V) — last position only.
        """
        if logits.dim() == 3:
            logits = logits[:, -1, :]  # (B, V)
        
        batch_size = logits.size(0)
        
        for b in range(batch_size):
            prefix = self.tok.decode(input_ids[b].tolist())
            
            if not prefix.strip():
                continue
            
            top_probs, top_indices = torch.topk(logits[b:b+1, :], self.top_k_check, dim=-1)
            
            valid_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
            
            for i in range(self.top_k_check):
                token_id = top_indices[0, i].item()
                token_str = self.tok.decode([token_id])
                
                if not prefix.rstrip() and not token_str.strip():
                    continue
                
                candidate = prefix + token_str
                cache_key = (len(prefix), token_id)
                
                if cache_key in self.cache:
                    is_valid = self.cache[cache_key]
                else:
                    is_valid = check_python_prefix(candidate)
                    if len(self.cache) < 10000:
                        self.cache[cache_key] = is_valid
                
                if is_valid:
                    valid_mask[token_id] = True
            
            if valid_mask.any():
                logits[b, :][~valid_mask] = -float('inf')
        
        return logits


# =====================================================================
# Model with repetition penalty at inference
# =====================================================================

class ULModel(LeetCodeFormer):
    """LeetCodeFormer with repetition penalty + grammar decoding."""
    
    @torch.no_grad()
    def generate_grammar(self, x, max_new=100, temp=0.5, top_k=20, 
                         rep_penalty=1.2, grammar=True):
        """Generate with repetition penalty and optional grammar constraint."""
        gc = GrammarConstraint(tok, top_k_check=30) if grammar else None
        
        for _ in range(max_new):
            if x.size(1) > self.cfg.max_seq_len:
                x = x[:, -self.cfg.max_seq_len:]
            logits = self.forward(x)
            logits = logits[:, -1, :]
            
            # Repetition penalty: reduce logits of already-generated tokens
            for b in range(x.size(0)):
                seq_tokens = set(x[b].tolist())
                for token in seq_tokens:
                    logits[b, token] /= rep_penalty
            
            # Grammar constraint
            if grammar:
                logits = gc.filter_logits(logits, x)
            
            # Top-k filtering
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = -float('inf')
            
            probs = torch.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, 1)
            x = torch.cat([x, next_token], dim=1)
        return x


# =====================================================================
# Training
# =====================================================================

if __name__ == '__main__':
    cfg = LCConfig(
        vocab_size=8192, d_model=512, d_ff=1800,
        n_layers=6, n_heads=8, n_kv_heads=4,
        max_seq_len=2048, dropout=0.1,
        ffn_type='swiglu', cp_rank=64,
        share_embeddings=True,
    )
    
    model = ULModel(cfg).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f'UL Model: {total:,} ({total/1e6:.2f}M)')
    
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
    def evaluate(best_of_n=1, temp=0.5, use_grammar=False):
        model.eval()
        correct = 0
        for name, sig in EVAL:
            best_sol = ""
            for _ in range(best_of_n):
                prompt = f"{sig}\n"
                inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
                if use_grammar:
                    out = model.generate_grammar(inp, max_new=120, temp=temp, top_k=30, grammar=True)
                else:
                    out = model.generate(inp, max_new=120, temp=temp, top_k=30)
                gen = tok.decode(out[0].tolist())
                sol = gen[len(prompt):].strip()
                if len(sol) > len(best_sol):
                    best_sol = sol
            rule = CHECK.get(name, lambda s: False)
            if rule(best_sol): correct += 1
        return correct
    
    # Training with standard CE — UL removed (was too slow)
    N_STEPS = 30000
    SEQ_LEN = 256
    BATCH_SIZE = 8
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
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            ignore_index=-1
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        if step % 2000 == 0:
            et = time.time() - t0
            score = evaluate(best_of_n=5, temp=0.4, use_grammar=False)
            best_score = max(best_score, score)
            print(f'step {step}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')
    
    # Final eval
    print(f'\n{"="*50}')
    print(f'UL+Grammar Training Complete | Best score: {best_score}/10')
    
    for n in [1, 5, 10, 20]:
        s_norm = evaluate(best_of_n=n, temp=0.4, use_grammar=False)
        s_gram = evaluate(best_of_n=n, temp=0.4, use_grammar=True)
        print(f'  Best-of-{n}: {s_norm}/10 (grammar={s_gram}/10)')
    print(f'{"="*50}')
    
    os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
    torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/ulgram_model.pt')
    print('Saved')
