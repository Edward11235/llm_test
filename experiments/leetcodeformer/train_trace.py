"""train_trace.py — Train on execution traces to teach state tracking.

Idea: for each training function, execute it step-by-step and record
variable state at each step. Train the model to predict the trace
interleaved with code. This builds a mental model of execution.
"""
import sys, math, time, random, os, re, ast, json, traceback
import torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, LCConfig

device = 'cuda'

# =====================================================================
# Execution Trace Generator
# =====================================================================

def generate_trace(code: str, max_steps=30) -> str:
    """Execute a Python function and return trace as a string.
    
    Uses Python's AST to find all assignments, then executes the function
    with sample inputs and records state after each line.
    
    Returns a code-with-trace string like:
      def f(x): ...
      # TRACE: x=5, y=10
      return x + y
      # TRACE: return 15
    """
    try:
        # Parse the function
        tree = ast.parse(code.strip())
        if not tree.body:
            return code
        
        # Find the function definition and extract body
        func_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                func_node = node
                break
        
        if not func_node:
            return code
        
        # Get function info
        func_name = func_node.name
        arg_names = [a.arg for a in func_node.args.args]
        
        # Create sample inputs based on parameter names and types
        sample_args = {}
        for name in arg_names:
            # Guess type from name
            if 'nums' in name or 'arr' in name or 'list' in name or 'a' == name or 'b' == name:
                sample_args[name] = [1, 2, 3]
            elif 'target' in name or 'val' in name or 'n' == name:
                sample_args[name] = 5
            elif 's' == name or 'str' in name or 'string' in name:
                sample_args[name] = 'abc'
            elif 'matrix' in name or 'grid' in name:
                sample_args[name] = [[1, 2], [3, 4]]
            else:
                sample_args[name] = 0
        
        # Prepare exec environment
        env = {}
        for k, v in sample_args.items():
            env[k] = v
        
        # We'll trace by monkey-patching
        trace_lines = []
        line_states = []
        
        # Get source lines
        source_lines = code.split('\n')
        
        # Execute with line tracing
        import sys as _sys
        
        def trace_calls(frame, event, arg):
            if event == 'line':
                lineno = frame.f_lineno
                if func_name in frame.f_globals.get('__name__', ''):
                    # Record locals at this line
                    local_vars = {}
                    for k, v in frame.f_locals.items():
                        if not k.startswith('_'):
                            try:
                                # Truncate long values
                                s = repr(v)
                                if len(s) > 30:
                                    s = s[:27] + '...'
                                local_vars[k] = s
                            except:
                                local_vars[k] = '?'
                    line_states.append((lineno, local_vars))
            return trace_calls
        
        # Build the function call
        args_str = ', '.join(f'{k}={repr(v)}' for k, v in sample_args.items())
        call_str = f"{func_name}({args_str})"
        
        full_code = code + f"\n\nresult = {call_str}"
        
        # Execute with tracing
        # Use simpler tracing via exec
        compiled = compile(full_code, '<trace>', 'exec')
        
        # Manual line-by-line tracing
        import dis
        
        # Actually, let's use a simpler approach: just extract the logic
        # and trace using Python's sys.settrace
        
        _sys.settrace(trace_calls)
        try:
            exec(compiled, {'__name__': '__trace__'})
        except Exception:
            _sys.settrace(None)
            return code  # fallback: return untraced code
        _sys.settrace(None)
        
        if not line_states:
            return code
        
        # Build traced code
        traced_lines = []
        indent = "    "
        for lineno, state in line_states:
            if 0 <= lineno - 1 < len(source_lines):
                traced_lines.append(source_lines[lineno - 1])
            # Add trace comment
            state_str = ', '.join(f'{k}={v}' for k, v in sorted(state.items())[:5])
            if state_str:
                traced_lines.append(f"{indent}# TRACE: {state_str}")
        
        # Add the return value
        traced_lines.append(f"{indent}# TRACE: result computed")
        
        traced_code = '\n'.join(traced_lines)
        if len(traced_code) < 50:
            return code
        
        return traced_code
        
    except Exception:
        return code  # fallback


def generate_trace_simple(code: str) -> str:
    """Simpler trace: add step-by-step comments based on function structure.
    
    Instead of actually executing, we analyze the AST and add trace comments
    showing variable state transitions. This is more robust.
    """
    try:
        tree = ast.parse(code.strip())
        if not tree.body:
            return code
        
        # Find function
        func_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                func_node = node
                break
        
        if not func_node:
            return code
        
        lines = code.split('\n')
        func_start = func_node.lineno - 1
        
        # Build traced version
        traced = []
        indent_level = 0
        local_vars = set()
        
        # Track variables from function arguments
        for arg in func_node.args.args:
            local_vars.add(arg.arg)
        
        for i, line in enumerate(lines):
            traced.append(line)
            stripped = line.strip()
            
            # Only add traces inside the function body
            if i <= func_start:
                continue
            
            # Track variable assignments
            if '=' in stripped and not stripped.startswith('#') and not stripped.startswith('"""'):
                var_part = stripped.split('=')[0].strip()
                # Handle tuple unpacking
                if var_part.startswith('(') or var_part.startswith('['):
                    for v in re.findall(r'\w+', var_part):
                        local_vars.add(v)
                else:
                    for v in var_part.split(','):
                        local_vars.add(v.strip())
            
            # Add trace comments for key lines
            add_trace = False
            for keyword in ['if', 'for', 'while', 'return', 'assert']:
                if stripped.startswith(keyword):
                    add_trace = True
                    break
            if ' = ' in stripped:
                add_trace = True
            
            if add_trace and local_vars:
                var_str = ', '.join(sorted(local_vars)[:4])
                indent = line[:len(line) - len(line.lstrip())]
                traced.append(f"{indent}# ST: {var_str}")
        
        traced_code = '\n'.join(traced)
        if len(traced_code) > len(code) + 20:
            return traced_code
        return code
    except Exception:
        return code


# =====================================================================
# Model — standard LeetCodeFormer with trace-style generation
# =====================================================================

class TraceModel(LeetCodeFormer):
    """LeetCodeFormer that can generate with trace-style prompting."""
    
    @torch.no_grad()
    def generate_with_trace(self, x, max_new=150, temp=0.4, top_k=20):
        """Generate code with trace comments."""
        return self.generate(x, max_new=max_new, temp=temp, top_k=top_k)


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
    
    model = TraceModel(cfg).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f'Trace Model: {total:,} ({total/1e6:.2f}M)')
    
    # Data
    print('Loading dataset...')
    from datasets import load_dataset
    ds = load_dataset('newfacade/LeetCodeDataset', split='train')
    
    print('Generating traces...')
    train_data = []
    trace_count = 0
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
                        # Create traced version
                        traced = generate_trace_simple(ex['completion'])
                        if traced != ex['completion']:
                            trace_count += 1
                            train_data.append(traced)
                        else:
                            train_data.append(full)
                break
    
    basics = [
        "def fibo(n): a,b=0,1; r=[]; for _ in range(n): r.append(a); a,b=b,a+b; return r",
        "def fact(n): return 1 if n<=1 else n*fact(n-1)",
        "def is_prime(n): if n<2: return False; for i in range(2,int(n**0.5)+1): if n%i==0: return False; return True",
        "def rev(s): return s[::-1]", "def avg(l): return sum(l)/len(l) if l else 0",
    ]
    train_data.extend(basics * 3)  # repeat basics 3x for more training
    random.shuffle(train_data)
    print(f'Training examples: {len(train_data)} (with traces: {trace_count})')
    print(f'Sample traced: {train_data[0][:100]}...')
    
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
    def evaluate(best_of_n=1, temp=0.4):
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
    
    # Training
    N_STEPS = 30000
    SEQ_LEN = 256
    BATCH_SIZE = 8
    t0 = time.time()
    best_score = 0
    
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    
    print('\nTraining on Execution Traces...')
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
            score = evaluate(best_of_n=5, temp=0.4)
            best_score = max(best_score, score)
            print(f'step {step}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')
    
    # Final eval
    print(f'\n{"="*50}')
    print(f'Trace Training Complete | Best score: {best_score}/10')
    for n in [1, 5, 10, 20]:
        s = evaluate(best_of_n=n, temp=0.4)
        print(f'  Best-of-{n}: {s}/10')
    print(f'{"="*50}')
    
    os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
    torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/trace_model.pt')
    print('Saved')
