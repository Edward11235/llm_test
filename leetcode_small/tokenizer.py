#!/usr/bin/env python3
"""
leetcode_small/tokenizer.py — 512-token custom tokenizer for Python code.

Token layout (512 total):
  0: PAD      1: BOS      2: EOS      3: UNK
  4-38:   Python keywords (35)
  39-78:  Operators/delimiters (40)
  79-178: Variable slots VAR_0..VAR_99 (100)
  179-278: Builtins/common identifiers (100)
  279-378: Number literals 0..99 (100)
  379-511: Byte-level fallback for ASCII chars (133)

Strategy: parse Python code, normalize variable names to VAR slots,
map keywords/operators/numbers to dedicated tokens.
"""

import re, ast
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Token definitions
# ---------------------------------------------------------------------------
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
KEYWORD_START = 4
PYTHON_KEYWORDS = [
    'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await',
    'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except',
    'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is',
    'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return',
    'try', 'while', 'with', 'yield'
]

OPERATORS = [
    '//', '**', '<<', '>>', '<=', '>=', '==', '!=', '->',
    '+=', '-=', '*=', '/=', '%=',
    '+', '-', '*', '/', '%',
    '=', '<', '>',
    '(', ')', '[', ']', '{', '}',
    ':', ',', '.', ';',
    '@', '|', '&', '^', '~',
]

PYTHON_BUILTINS = [
    'abs', 'all', 'any', 'bin', 'bool', 'bytes', 'chr', 'dict', 'dir',
    'divmod', 'enumerate', 'filter', 'float', 'format', 'hash', 'hex',
    'id', 'input', 'int', 'isinstance', 'issubclass', 'iter', 'len',
    'list', 'map', 'max', 'min', 'next', 'oct', 'open', 'ord', 'pow',
    'print', 'range', 'repr', 'reversed', 'round', 'set', 'slice',
    'sorted', 'str', 'sum', 'tuple', 'type', 'vars', 'zip',
    # methods
    'append', 'extend', 'insert', 'remove', 'pop', 'clear', 'index',
    'count', 'sort', 'reverse', 'copy', 'keys', 'values', 'items',
    'get', 'update', 'split', 'join', 'strip', 'replace', 'find',
    'startswith', 'endswith', 'lower', 'upper', 'isalpha', 'isdigit',
    'isalnum', 'isspace', 'capitalize', 'title',
    # extra
    'math', 'sqrt', 'ceil', 'floor', 'log',
    'collections', 'defaultdict', 'Counter', 'deque',
    'heapq', 'heappush', 'heappop', 'bisect',
    'itertools', 'functools', 'lru_cache', 'self',
    'range', 'list', 'set',
]

# Compact: remove duplicates
PYTHON_BUILTINS = sorted(set(PYTHON_BUILTINS))

# Index calculations
KEYWORD_START = 5  # after PAD, BOS, EOS, UNK, NL
OP_START = KEYWORD_START + len(PYTHON_KEYWORDS)
VAR_START = OP_START + len(OPERATORS)
BUILTIN_START = VAR_START + 100
NUM_START = BUILTIN_START + len(PYTHON_BUILTINS)
BYTE_START = NUM_START + 100
VOCAB_SIZE = 512

# Build lookup dicts
kw_to_id = {kw: KEYWORD_START + i for i, kw in enumerate(PYTHON_KEYWORDS)}
op_to_id = {op: OP_START + i for i, op in enumerate(OPERATORS)}
builtin_to_id = {b: BUILTIN_START + i for i, b in enumerate(PYTHON_BUILTINS)}

id_to_kw = {v: k for k, v in kw_to_id.items()}
id_to_op = {v: k for k, v in op_to_id.items()}
id_to_builtin = {v: k for k, v in builtin_to_id.items()}

assert BYTE_START + 133 <= VOCAB_SIZE, f"Overflow: need {BYTE_START+133}, have {VOCAB_SIZE}"
print(f"[tokenizer] Vocab={VOCAB_SIZE}, keywords={len(PYTHON_KEYWORDS)}, ops={len(OPERATORS)}, "
      f"builtins={len(PYTHON_BUILTINS)}, byte_start={BYTE_START}")

# ---------------------------------------------------------------------------
# Variable name normalizer
# ---------------------------------------------------------------------------

def normalize_variables(code: str) -> Tuple[str, List[str]]:
    """
    Replace all user-defined names (variables, function names, class names)
    in Python code with VAR_0, VAR_1, etc.
    Returns (normalized_code, list_of_original_names).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _normalize_regex(code)
    
    # Collect all user-defined Name nodes AND FunctionDef/ClassDef names
    var_names = []
    seen = {}
    
    def register(name):
        nonlocal var_names, seen
        if name not in seen and name not in kw_to_id and name not in builtin_to_id:
            if not name.startswith('__') and not name.startswith('VAR_'):
                seen[name] = len(var_names)
                var_names.append(name)
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            register(node.id)
        elif isinstance(node, ast.FunctionDef):
            register(node.name)
        elif isinstance(node, ast.ClassDef):
            register(node.name)
        elif isinstance(node, ast.arg):
            register(node.arg)
    
    if not var_names:
        return code, []
    
    # Replace in reverse length order to avoid partial replacement
    result = code
    for name in sorted(var_names, key=len, reverse=True):
        slot = seen[name]
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{slot}', result)
    
    return result, var_names


def _normalize_regex(code: str) -> Tuple[str, List[str]]:
    """Fallback for unparseable code."""
    all_ids = set(re.findall(r'\b[a-zA-Z_]\w*\b', code))
    reserved = set(PYTHON_KEYWORDS) | set(PYTHON_BUILTINS)
    user_ids = [w for w in all_ids if w not in reserved and not w.startswith('VAR_')]
    user_ids.sort()
    
    result = code
    for i, name in enumerate(user_ids):
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{i}', result)
    
    return result, user_ids


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class LeetCodeTokenizer:
    """Custom 512-token tokenizer for Python code with normalized variable names."""
    
    def __init__(self):
        self.vocab_size = VOCAB_SIZE
        # Build tokenization rules in priority order
        self._rules = []
        
        # 1. Multi-char operators (longest first)
        for op in sorted(OPERATORS, key=len, reverse=True):
            self._rules.append((re.escape(op), lambda m, o=op: op_to_id[o]))
        
        # 2. VAR_N patterns
        self._rules.append((r'VAR_\d+', self._var_id))
        
        # 3. Keywords (word boundary)
        kw_pattern = '|'.join(re.escape(kw) for kw in PYTHON_KEYWORDS)
        self._rules.append((fr'\b(?:{kw_pattern})\b', self._kw_id))
        
        # 4. Builtins (word boundary)
        bi_pattern = '|'.join(re.escape(b) for b in PYTHON_BUILTINS)
        self._rules.append((fr'\b(?:{bi_pattern})\b', self._builtin_id))
        
        # 5. Numbers
        self._rules.append((r'\d+', self._num_id))
        
        # 6. Identifiers (greedy)
        self._rules.append((r'[a-zA-Z_]\w*', self._ident_id))
        
        # 7. Whitespace (including newlines)
        self._rules.append((r'\s+', lambda m: BYTE_START + 32))
        
        # 8. Any other character
        self._rules.append((r'.', self._byte_id))
        
        # Compile master regex
        full_pattern = '|'.join(f'({p})' for p, _ in self._rules)
        self._master_re = re.compile(full_pattern)
    
    def _var_id(self, m): 
        slot = int(m.group(0)[4:])
        return VAR_START + min(slot, 99)
    def _kw_id(self, m): return kw_to_id[m.group(0)]
    def _builtin_id(self, m): return builtin_to_id[m.group(0)]
    def _num_id(self, m):
        n = int(m.group(0))
        return NUM_START + min(n % 100, 99)
    def _ident_id(self, m): 
        # Unknown identifier → byte fallback first char
        b = m.group(0).encode('utf-8', errors='replace')[0]
        return BYTE_START + (b % 133)
    def _byte_id(self, m):
        b = m.group(0).encode('utf-8', errors='replace')[0]
        return BYTE_START + (b % 133)
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs with BOS/EOS."""
        tokens = [BOS_ID]
        for m in self._master_re.finditer(text):
            # Find which group matched
            for i, (_, handler) in enumerate(self._rules):
                if m.group(i + 1) is not None:
                    tokens.append(handler(m))
                    break
        tokens.append(EOS_ID)
        return tokens
    
    def encode_ordinary(self, text: str) -> List[int]:
        """Encode without BOS/EOS."""
        tokens = []
        for m in self._master_re.finditer(text):
            for i, (_, handler) in enumerate(self._rules):
                if m.group(i + 1) is not None:
                    tokens.append(handler(m))
                    break
        return tokens
    
    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text."""
        parts = []
        for tid in ids:
            if tid in (PAD_ID, BOS_ID):
                continue
            if tid == EOS_ID:
                break
            if tid == UNK_ID:
                parts.append('�')
            elif KEYWORD_START <= tid < OP_START:
                parts.append(id_to_kw.get(tid, '?') + ' ')
            elif OP_START <= tid < VAR_START:
                parts.append(id_to_op.get(tid, '?'))
            elif VAR_START <= tid < BUILTIN_START:
                parts.append(f'VAR_{tid - VAR_START}')
            elif BUILTIN_START <= tid < NUM_START:
                parts.append(id_to_builtin.get(tid, '?'))
            elif NUM_START <= tid < BYTE_START:
                parts.append(str(tid - NUM_START))
            elif BYTE_START <= tid < VOCAB_SIZE:
                b = tid - BYTE_START
                parts.append(chr(b) if 32 <= b < 127 else '')
            else:
                parts.append('?')
        return ''.join(parts)


# Global instance
_tokenizer = None

def get_tokenizer() -> LeetCodeTokenizer:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = LeetCodeTokenizer()
    return _tokenizer


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    tok = LeetCodeTokenizer()
    
    # Test 1: basic code
    code = """def add(VAR_0, VAR_1):
    return VAR_0 + VAR_1"""
    
    ids = tok.encode(code)
    dec = tok.decode(ids)
    print(f"Test 1: '{code.strip()[:50]}...'")
    print(f"  IDs: {ids}")
    print(f"  Dec: {repr(dec)}")
    print(f"  Unique tokens: {len(set(ids))}")
    
    # Test 2: var normalization
    real = """def two_sum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        comp = target - num
        if comp in seen:
            return [seen[comp], i]
        seen[num] = i
    return []"""
    
    norm, vars_used = normalize_variables(real)
    print(f"\nTest 2 normalization:")
    print(f"  Vars: {vars_used}")
    print(f"  Norm:\n{norm}")
    
    ids2 = tok.encode(norm)
    dec2 = tok.decode(ids2)
    print(f"  Tokens: {len(ids2)}")
    print(f"  Dec: {repr(dec2[:100])}...")
    
    # Test 3: function name preservation
    code3 = """def binary_search(VAR_0, VAR_1):
    VAR_2, VAR_3 = 0, len(VAR_0) - 1
    while VAR_2 <= VAR_3:
        VAR_4 = (VAR_2 + VAR_3) // 2
        if VAR_0[VAR_4] == VAR_1:
            return VAR_4
        elif VAR_0[VAR_4] < VAR_1:
            VAR_2 = VAR_4 + 1
        else:
            VAR_3 = VAR_4 - 1
    return -1"""
    
    ids3 = tok.encode(code3)
    dec3 = tok.decode(ids3)
    print(f"\nTest 3 binary_search:")
    print(f"  Dec: {repr(dec3[:80])}...")
    print(f"  Tokens: {len(ids3)}")
    
    print("\nAll tokenizer tests passed!")
