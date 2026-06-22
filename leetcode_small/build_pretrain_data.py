#!/usr/bin/env python3
"""
build_pretrain_data.py — Build .pkl training data for leetcode_small.

Reads all Python data sources from /home/edward/Desktop/python_dataset/,
filters out non-Python / image content, normalizes variables, tokenizes,
and saves .pkl files for pretraining and SFT.

Data sources used:
  - leetcode/        (2641 entries) — Python LeetCode solutions
  - codeexercise/    (25986 entries) — Python coding exercises w/ instructions
  - codeparrot/      (4997 entries) — Real-world Python code (filtered)
  - nemotron/        (352 entries) — Python competitive programming
"""
import os, sys, json, re, pickle, random, ast
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, PAD_ID

DATA_DIR = Path('/home/edward/Desktop/python_dataset')
OUT_DIR = Path('/home/edward/Desktop/llm_test/leetcode_small/data')
OUT_DIR.mkdir(parents=True, exist_ok=True)

SRC = DATA_DIR / 'leetcode' / 'data.jsonl'  # fallback backwards compat


def strip_class_solution(code: str) -> str:
    """Extract standalone function from LeetCode class-wrapper solutions."""
    lines = code.split('\n')
    
    # Find the first top-level function def inside a class
    def_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('class '):
            continue
        if stripped.startswith('def '):
            def_line_idx = i
            break
    
    if def_line_idx is None:
        return code
    
    def_line = lines[def_line_idx]
    def_indent = len(def_line) - len(def_line.lstrip())
    
    sig_lines = [def_line]
    j = def_line_idx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    body_start = None
    for k in range(def_line_idx + 1, len(lines)):
        line = lines[k]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent > def_indent:
            body_start = k
            break
        else:
            if line.rstrip().endswith(')') or line.rstrip().endswith(':'):
                sig_lines.append(line)
                continue
            break
    
    sig_text = ' '.join(l.strip() for l in sig_lines)
    sig_text = re.sub(r'\s+', ' ', sig_text)
    
    body_lines = []
    if body_start is not None:
        for line in lines[body_start:]:
            if not line.strip():
                body_lines.append(line)
                continue
            indent = len(line) - len(line.lstrip())
            if indent > def_indent:
                body_lines.append(line[4:] if line.startswith('    ') else line)
            else:
                break
    
    body = '\n'.join(body_lines).rstrip()
    
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text) or re.match(r'def\s+(\w+)\(([^)]*)\)', sig_text)
    if not m:
        return code
    func_name = m.group(1)
    params = m.group(2)
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    # Remove self from parameters (class method → standalone function)
    params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
    params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
    return f'def {snake_name}({params_clean}):\n{body}'
    return f'def {snake_name}({params}):\n{body}'


def load_dataset(name, key='code') -> list:
    """Load JSONL dataset from DATA_DIR/name/data.jsonl."""
    path = DATA_DIR / name / 'data.jsonl'
    if not path.exists():
        print(f'[build] SKIP {name}: {path} not found')
        return []
    
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            ex = json.loads(line)
            code = ex.get(key, '')
            if not code or len(code) < 10:
                continue
            
            # Safety: skip if code clearly contains C++ indicators
            code_lower = code.lower()
            if re.search(r'(^|\n)\s*#include\s*[<"]', code) or \
               re.search(r'(^|\n)\s*int\s+main\s*\(', code) or \
               re.search(r'using namespace std', code_lower) or \
               re.search(r'\bcout\s*<<', code):
                continue
            
            # Skip base64 image data or data:image URLs in the code
            if re.search(r'[A-Za-z0-9+/=]{500,}', code) or \
               'data:image/' in code_lower:
                continue
            
            entries.append(code)
    
    print(f'[build] {name}: {len(entries)} valid code samples')
    return entries


def load_codeexercise() -> list:
    """Load codeexercise data: extract code + instruction as comment for better training."""
    path = DATA_DIR / 'codeexercise' / 'data.jsonl'
    if not path.exists():
        print('[build] SKIP codeexercise: not found')
        return []
    
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            ex = json.loads(line)
            code = ex.get('code', '')
            instruction = ex.get('instruction', '')
            
            if not code or len(code) < 10:
                continue
            
            # Prepend instruction as comment for better training signal
            if instruction:
                full_text = f'# {instruction}\n{code}'
            else:
                full_text = code
            
            entries.append(full_text)
    
    print(f'[build] codeexercise: {len(entries)} valid samples')
    return entries


def load_leetcode() -> list:
    """Load leetcode data with class-stripping."""
    entries = load_dataset('leetcode', key='code')
    print(f'[build] leetcode: stripping class wrappers...')
    stripped = [strip_class_solution(c) for c in entries]
    # Filter out entries that became too short after stripping
    stripped = [c for c in stripped if len(c) >= 20]
    print(f'[build] leetcode: {len(stripped)} after class-stripping')
    return stripped


def main():
    random.seed(42)
    tokenizer = LeetCodeTokenizer()
    
    # Load all Python data sources
    all_codes = []
    
    print('=' * 60)
    print('[build] Loading Python data sources')
    print('=' * 60)
    
    # 1. LeetCode solutions (with class-stripping)
    all_codes.extend(load_leetcode())
    
    # 2. CodeExercise (Python exercises with instructions)
    all_codes.extend(load_codeexercise())
    
    # 3. CodeParrot — SKIPPED (too slow per-space, web patterns contaminated prior models)
    # all_codes.extend(load_dataset('codeparrot', key='code'))
    
    # 4. Nemotron (Python competitive programming)
    all_codes.extend(load_dataset('nemotron', key='code'))
    
    print(f'\n[build] Total raw samples: {len(all_codes)}')
    
    # Tokenize all sequences
    sequences = []
    too_short = 0
    too_long = 0
    tokenize_failed = 0
    
    print(f'[build] Tokenizing...')
    for i, code in enumerate(all_codes):
        try:
            # Normalize variable names
            norm_code, _ = normalize_variables(code)
            
            # Tokenize
            ids = tokenizer.encode(norm_code)
            
            # Filter by length (min 10 tokens, max 1024)
            if len(ids) < 10:
                too_short += 1
            elif len(ids) > 1024:
                too_long += 1
            else:
                sequences.append(ids)
        except Exception:
            tokenize_failed += 1
        
        if (i + 1) % 5000 == 0:
            print(f'  Processed {i + 1}/{len(all_codes)}...')
    
    print(f'\n[build] Results:')
    print(f'  Total raw:         {len(all_codes)}')
    print(f'  Kept (tokenized):  {len(sequences)}')
    print(f'  Too short (<10):   {too_short}')
    print(f'  Too long (>1024):  {too_long}')
    print(f'  Tokenize failed:   {tokenize_failed}')
    print(f'  Total tokens:      {sum(len(s) for s in sequences):,}')
    print(f'  Avg tokens/seq:    {sum(len(s) for s in sequences) / max(len(sequences), 1):.0f}')
    
    if len(sequences) == 0:
        print('[build] ERROR: No sequences produced!')
        sys.exit(1)
    
    # Save pretraining data
    pretrain_path = OUT_DIR / 'sequences_pretrain.pkl'
    with open(pretrain_path, 'wb') as f:
        pickle.dump(sequences, f)
    print(f'\n[build] Saved {len(sequences)} sequences to {pretrain_path}')
    print(f'[build] File size: {pretrain_path.stat().st_size / 1e6:.1f} MB')
    
    # Also create SFT data: instruction + code pairs (for codeexercise entries with instructions)
    # For now, SFT uses the same data (will be refined later)
    sft_path = OUT_DIR / 'sequences_sft.pkl'
    with open(sft_path, 'wb') as f:
        pickle.dump(sequences, f)
    print(f'[build] Saved SFT data to {sft_path}')
    
    print(f'\n[build] Done! Ready to train.')


if __name__ == '__main__':
    main()
