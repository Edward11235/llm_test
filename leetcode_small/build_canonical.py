#!/usr/bin/env python3
"""Build canonical SFT — one solution per problem, original names preserved."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID, NL_ID
from leetcode_data import PROBLEM_TEMPLATES

OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
OUT_FILE = os.path.join(OUT_DIR, 'sequences_canonical.pkl')
os.makedirs(OUT_DIR, exist_ok=True)
tokenizer = LeetCodeTokenizer()
random.seed(42)

def strip_class(code):
    """Strip class wrapper, keep original variable names. Uses proper indent."""
    from build_sft_data import strip_class_solution
    result = strip_class_solution(code)
    # Remove self from params
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', result.split('\n')[0] if '\n' in result else result)
    if m:
        params = m.group(2)
        params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
        params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
        if params_clean != params:
            result = result.replace(params, params_clean)
    return result

def normalize_vars(text):
    """Normalize variables but keep function names."""
    try:
        import ast
        tree = ast.parse(text)
    except SyntaxError: return text
    var_names, seen = [], {}
    reserved = set(dir(__builtins__)) | {'self','None','True','False'}
    reserved |= {'VAR_0','VAR_1','VAR_2','VAR_3','VAR_4','VAR_5'}
    def register(name):
        if name not in seen and name not in reserved and not name.startswith('__'):
            seen[name] = len(var_names); var_names.append(name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name): register(node.id)
        elif isinstance(node, ast.arg): register(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in node.args.args: register(a.arg)
    if not var_names: return text
    result = text
    for name in sorted(var_names, key=len, reverse=True):
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{seen[name]}', result)
    return result

# Process each problem template's canonical solution
print('Building canonical dataset...')
sequences = []
for prob in PROBLEM_TEMPLATES:
    name = prob['name']
    solution = prob['solution']
    stripped = strip_class(solution)
    # Also filter self.xxx patterns
    if re.search(r'\bself\.', stripped): continue
    
    # Normalize body variables but keep function name
    norm = normalize_vars(stripped)
    
    ids = tokenizer.encode(norm)
    if len(ids) <= 1024 and len(ids) >= 10:
        sequences.append(ids)
        print(f'  {name:25s} -> {len(ids)} tokens')

print(f'\nTotal: {len(sequences)} canonical sequences')
padded = list(sequences)
for seq in sequences:
    for _ in range(4):  # 5x total
        ns = [BOS_ID]
        for tid in seq[1:-1]:
            if 79 <= tid < 179:
                ns.append(79 + ((tid - 79) + random.randint(1, 50)) % 100)
            else: ns.append(tid)
        ns.append(EOS_ID)
        if len(ns) <= 1024: padded.append(ns)

with open(OUT_FILE, 'wb') as f:
    pickle.dump(padded, f)
print(f'Saved: {OUT_FILE}')
print(f'Total: {len(padded)} sequences ({len(padded)//len(sequences)}x aug)')
for i in range(min(3, len(sequences))):
    print(f'\nSample {i}:')
    print(tokenizer.decode(sequences[i])[:200])
