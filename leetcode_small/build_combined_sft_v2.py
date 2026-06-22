#!/usr/bin/env python3
"""build_combined_sft_v2.py — Preserve function names in normalization."""
import re, os, sys, json, pickle, random

sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, NL_ID

def strip_docstrings(code):
    """Remove Python docstrings (''' and \"\"\") from code."""
    # Remove triple-quoted strings (both ''' and \"\"\")
    code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
    # Remove single-line docstrings
    code = re.sub(r'"""[^"]*"""', '', code)
    return code

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
OUT_FILE = os.path.join(OUT_DIR, 'sequences_sft_fn.pkl')
os.makedirs(OUT_DIR, exist_ok=True)

tokenizer = LeetCodeTokenizer()
random.seed(42)

def normalize_preserve_fn(code):
    """Normalize variables but preserve function names."""
    try:
        import ast
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    
    # Collect user-defined names (variables, NOT function names)
    var_names = []
    seen = {}
    
    reserved = {'False','None','True','and','as','assert','async','await','break',
                'class','continue','def','del','elif','else','except','finally','for',
                'from','global','if','import','in','is','lambda','nonlocal','not','or',
                'pass','raise','return','try','while','with','yield','self'}
    # Add builtins
    for b in ['abs','all','any','bin','bool','bytes','chr','dict','dir','divmod',
              'enumerate','filter','float','format','hash','hex','id','input','int',
              'isinstance','issubclass','iter','len','list','map','max','min','next',
              'oct','open','ord','pow','print','range','repr','reversed','round','set',
              'slice','sorted','str','sum','tuple','type','vars','zip']:
        reserved.add(b)
    
    def register(name):
        nonlocal var_names, seen
        if name not in seen and name not in reserved and not name.startswith('__'):
            seen[name] = len(var_names)
            var_names.append(name)
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            register(node.id)
        elif isinstance(node, ast.arg):
            register(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Don't register function name — preserve it for algorithm identification
            for a in node.args.args:
                register(a.arg)
            if node.args.vararg: register(node.args.vararg.arg)
            if node.args.kwarg: register(node.args.kwarg.arg)
        elif isinstance(node, ast.ClassDef):
            register(node.name)
    
    if not var_names:
        return code, []
    
    result = code
    for name in sorted(var_names, key=len, reverse=True):
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{seen[name]}', result)
    
    return result, var_names

def strip_class_solution(code):
    lines = code.split('\n')
    def_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('class '): continue
        if stripped.startswith('def '): def_line_idx = i; break
    if def_line_idx is None: return code
    def_line = lines[def_line_idx]
    def_indent = len(def_line) - len(def_line.lstrip())
    sig_lines = [def_line]
    body_start = None
    for k in range(def_line_idx + 1, len(lines)):
        line = lines[k]
        if not line.strip(): continue
        indent = len(line) - len(line.lstrip())
        if indent > def_indent: body_start = k; break
        else:
            if line.rstrip().endswith(')') or line.rstrip().endswith(':'):
                sig_lines.append(line); continue
            break
    sig_text = ' '.join(l.strip() for l in sig_lines)
    sig_text = re.sub(r'\s+', ' ', sig_text)
    body_lines = []
    if body_start is not None:
        for line in lines[body_start:]:
            if not line.strip(): body_lines.append(line); continue
            indent = len(line) - len(line.lstrip())
            if indent > def_indent:
                body_lines.append(line[4:] if line.startswith('    ') else line)
            else: break
    body = '\n'.join(body_lines).rstrip()
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text) or re.match(r'def\s+(\w+)\(([^)]*)\)', sig_text)
    if not m: return code
    func_name, params = m.group(1), m.group(2)
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
    params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
    return f'def {snake_name}({params_clean}):\n{body}'

# Load LeetCode
print('Loading LeetCode...')
leetcode_seq = []
with open(os.path.join(DATA_DIR, 'leetcode', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if code and len(code) >= 20 and 'def ' in code:
            code = strip_docstrings(code)
            stripped = strip_class_solution(code)
            if re.search(r'\bself\.', stripped): continue
            if len(stripped) < 15: continue
            # Use normalize_preserve_fn instead of normalize_variables
            norm, _ = normalize_preserve_fn(stripped)
            ids = tokenizer.encode(norm)
            if len(ids) <= 1024 and len(ids) >= 10:
                leetcode_seq.append(ids)
print(f'  {len(leetcode_seq)} sequences')

# Load CodeExercise (filtered)
print('Loading CodeExercise...')
algo_kw = ['for','while','if','return','list','dict','set']
codeexercise_seq = []
with open(os.path.join(DATA_DIR, 'codeexercise', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        instruction = ex.get('instruction', '')
        if not code or len(code) < 30: continue
        if not any(kw in code for kw in algo_kw): continue
        code = strip_docstrings(code)
        # Use code only, no instruction prefix (prevents docstring contamination)
        full_text = code
        norm, _ = normalize_preserve_fn(full_text)
        ids = tokenizer.encode(norm)
        if len(ids) <= 1024 and len(ids) >= 10:
            codeexercise_seq.append(ids)
        if len(codeexercise_seq) >= 5000: break
print(f'  {len(codeexercise_seq)} sequences')

all_seqs = leetcode_seq + codeexercise_seq
print(f'Total unique: {len(all_seqs)}')

augmented = list(all_seqs)
for seq in all_seqs:
    for _ in range(3):
        new_seq = [BOS_ID]
        for tid in seq[1:-1]:
            if 79 <= tid < 179:
                new_slot = (tid - 79 + random.randint(1, 50)) % 100
                new_seq.append(79 + new_slot)
            else:
                new_seq.append(tid)
        new_seq.append(EOS_ID)
        if len(new_seq) <= 1024:
            augmented.append(new_seq)

with open(OUT_FILE, 'wb') as f:
    pickle.dump(augmented, f)

total_tokens = sum(len(s) for s in augmented)
print(f'\nSaved: {OUT_FILE}')
print(f'Total: {len(augmented)} sequences, {total_tokens:,} tokens')
print(f'Avg: {total_tokens//len(augmented)} tokens/seq')
# Show first 3 decoded to verify function names are preserved
for i in range(min(3, len(all_seqs))):
    print(f'  Sample {i}: {tokenizer.decode(all_seqs[i])[:80]}...')
