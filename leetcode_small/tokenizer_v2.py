#!/usr/bin/env python3
"""
tokenizer_v2.py — 2048-token tokenizer with Python + English coverage.

Token layout (2048 tokens):
  0-3:     Special (PAD, BOS, EOS, SEP)
  4:       NEWLINE
  5-104:   Python keywords (100)
  105-154: Operators (50)
  155-204: Delimiters/brackets (50) 
  205-304: VAR slots (100)
  305-404: Builtins (100)
  405-504: Numbers 0-99 (100)
  505-704: Common English words (200)
  705-904: Common bigrams (200)
  905-1023: Byte fallback (119)
  1024-2047: Reserved / extended
"""

import re, json, os, math, ast
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Token definitions
# ---------------------------------------------------------------------------

PAD_ID, BOS_ID, EOS_ID, SEP_ID, NL_ID, INDENT_ID = 0, 1, 2, 3, 4, 5

PYTHON_KEYWORDS = [
    'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await',
    'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except',
    'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is',
    'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return',
    'try', 'while', 'with', 'yield',
    # Additional
    'self', 'cls', 'super',
]

OPERATORS = [
    '+', '-', '*', '/', '%', '//', '**',
    '=', '==', '!=', '<', '>', '<=', '>=',
    '+=', '-=', '*=', '/=', '%=',
    '->', '<<', '>>', '&', '|', '^', '~',
]

DELIMITERS = [
    '(', ')', '[', ']', '{', '}',
    ':', ',', '.', ';', '@',
]

PYTHON_BUILTINS = [
    'abs', 'all', 'any', 'bin', 'bool', 'chr', 'complex', 'dict',
    'dir', 'divmod', 'enumerate', 'eval', 'exec', 'filter', 'float',
    'format', 'frozenset', 'help', 'hex', 'id', 'input', 'int',
    'isinstance', 'issubclass', 'iter', 'len', 'list', 'locals',
    'map', 'max', 'memoryview', 'min', 'next', 'object', 'oct',
    'open', 'ord', 'pow', 'print', 'property', 'range', 'repr',
    'reversed', 'round', 'set', 'slice', 'sorted', 'staticmethod',
    'str', 'sum', 'super', 'tuple', 'type', 'vars', 'zip',
    'append', 'pop', 'extend', 'insert', 'remove', 'sort', 'reverse',
    'get', 'items', 'keys', 'values', 'split', 'strip', 'join',
    'find', 'replace', 'startswith', 'endswith', 'lower', 'upper',
    'copy', 'deepcopy', 'defaultdict', 'Counter', 'deque', 'heapq',
    'bisect', 'math', 'random', 'collections', 'itertools',
    'Optional', 'List', 'Dict', 'Tuple', 'Set', 'Any', 'Union',
    'Type', 'Callable', 'Iterator', 'Generator',
]

ENGLISH_WORDS = [
    'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'it',
    'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at', 'this',
    'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she', 'or',
    'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what',
    'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me',
    'when', 'make', 'can', 'like', 'time', 'no', 'just', 'him', 'know',
    'take', 'people', 'into', 'year', 'your', 'good', 'some', 'could',
    'them', 'see', 'other', 'than', 'then', 'now', 'look', 'only', 'come',
    'its', 'over', 'think', 'also', 'back', 'after', 'use', 'two', 'how',
    'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want', 'because',
    'any', 'these', 'give', 'day', 'most', 'us', 'is', 'are', 'was',
    # Problem-specific
    'array', 'target', 'string', 'number', 'integer', 'list', 'value',
    'function', 'return', 'given', 'input', 'output', 'length', 'index',
    'indices', 'sum', 'nums', 'solution', 'example', 'case', 'test',
    'find', 'search', 'sort', 'check', 'contain', 'write', 'call',
    'need', 'possible', 'following', 'each', 'such', 'than', 'less',
    'more', 'larger', 'smaller', 'equal', 'even', 'odd', 'positive',
    'negative', 'unique', 'duplicate', 'common', 'order', 'reverse',
    'solve', 'problem', 'python', 'function', 'class', 'method',
    'parameter', 'argument', 'result', 'output', 'without', 'within',
    'between', 'first', 'last', 'left', 'right', 'middle', 'top',
    'bottom', 'current', 'previous', 'next', 'minimum', 'maximum',
    'total', 'count', 'frequency', 'map', 'reduce', 'filter',
    'simple', 'complex', 'binary', 'linear', 'logarithmic', 'optimal',
    'efficient', 'better', 'worst', 'best', 'average', 'time',
    'space', 'complexity', 'constraint', 'Note', 'answer', 'minimum',
    'maximum', 'calculate', 'compute', 'determine', 'implement',
]

# Common bigrams/trigrams in code+English
COMMON_NGRAMS = [
    'in', 'er', 'ed', 'ly', 'of', 'to', 'on', 'at', 'or', 'is',
    'it', 'as', 'be', 'an', 'he', 'by', 'we', 'so', 'no', 'my',
    'ig', 'ic', 'al', 'ly', 've', 'ri', 're', 'ti', 'le', 'io',
    'ra', 'te', 'ne', 'st', 'nt', 'he', 'nd', 'ou', 'ea', 'ar',
    'es', 'en', 'th', 'ng', 'co', 'me', 'hi', 'se', 'wa', 'li',
    'll', 'ta', 'la', 'ha', 'pa', 'ma', 'do', 'gi', 'ge', 'ce',
    'ho', 'tr', 'ac', 'di', 'fo', 'tu', 'lo', 'mo', 'pi', 'sh',
    'si', 'ca', 'ch', 'ci', 'da', 'de', 'ec', 'el', 'em', 'ep',
    'et', 'fi', 'fr', 'gr', 'id', 'im', 'ke', 'ki', 'lu', 'mi',
    'mp', 'ol', 'om', 'po', 'pr', 'qu', 'ro', 'ru', 'sc', 'sp',
    'su', 'ta', 'ti', 'to', 'ui', 'un', 'up', 'ur', 'ut', 'vi',
    'wh', 'wi', 'xa', 'xa', 'xx', 'ab', 'ad', 'af', 'ag', 'ai',
]

# Index calculations
KEYWORD_START = 6  # after PAD, BOS, EOS, SEP, NL, INDENT
OP_START = KEYWORD_START + len(PYTHON_KEYWORDS)
DELIM_START = OP_START + len(OPERATORS)
VAR_START = DELIM_START + len(DELIMITERS)
BUILTIN_START = VAR_START + 100
NUM_START = BUILTIN_START + len(PYTHON_BUILTINS)
ENGLISH_START = NUM_START + 100
NGRAM_START = ENGLISH_START + len(ENGLISH_WORDS)
BYTE_START = NGRAM_START + len(COMMON_NGRAMS)

VOCAB_SIZE = 2048  # extra space beyond BYTE_START (119+ bytes)

# Build id → token mapping for quick lookup
TOKEN_NAMES = {}
def _build_names():
    for i, w in enumerate(PYTHON_KEYWORDS):
        TOKEN_NAMES[KEYWORD_START + i] = w
    for i, w in enumerate(OPERATORS):
        TOKEN_NAMES[OP_START + i] = w
    for i, w in enumerate(DELIMITERS):
        TOKEN_NAMES[DELIM_START + i] = w
    for i in range(100):
        TOKEN_NAMES[VAR_START + i] = f'VAR_{i}'
    for i, w in enumerate(PYTHON_BUILTINS):
        TOKEN_NAMES[BUILTIN_START + i] = w
    for i in range(100):
        TOKEN_NAMES[NUM_START + i] = str(i)
    for i, w in enumerate(ENGLISH_WORDS):
        TOKEN_NAMES[ENGLISH_START + i] = w
    for i, w in enumerate(COMMON_NGRAMS):
        TOKEN_NAMES[NGRAM_START + i] = w
_build_names()


def token_name(tid: int) -> str:
    """Return human-readable name for a token ID."""
    if tid == PAD_ID: return '<PAD>'
    if tid == BOS_ID: return '<BOS>'
    if tid == EOS_ID: return '<EOS>'
    if tid == SEP_ID: return '<SEP>'
    if tid == NL_ID: return '<NL>'
    if tid in TOKEN_NAMES: return TOKEN_NAMES[tid]
    if BYTE_START <= tid < VOCAB_SIZE:
        b = tid - BYTE_START
        if 32 <= b < 127:
            return chr(b)
        return f'\\x{b:02x}'
    return f'<{tid}>'


# ---------------------------------------------------------------------------
# Context-free tokenizer
# ---------------------------------------------------------------------------

class LeetCodeTokenizer:
    """Tokenizer with 2048 vocab covering Python + English."""
    
    def __init__(self):
        self._master_re = None
        self._rules = []
        self._build_rules()
    
    def _build_rules(self):
        # Build regex patterns in priority order
        self._rules = []
        
        # 0. Newline (highest priority)
        self._rules.append((r'\n', lambda m: NL_ID))
        
        # 0.5. Indentation (4 spaces — Python standard)
        self._rules.append((r'    ', lambda m: INDENT_ID))
        
        # 1. Keywords (case-insensitive, preserve original case)
        kws = sorted(PYTHON_KEYWORDS, key=len, reverse=True)
        # Build a case-insensitive lookup: 'true' -> 'True', 'if' -> 'if'
        kw_lower = {k.lower(): k for k in kws}
        self._rules.append(('(?i)' + '|'.join(r'\b' + re.escape(k) + r'\b' for k in kws), 
                           lambda m: KEYWORD_START + PYTHON_KEYWORDS.index(kw_lower.get(m.group(0).lower(), m.group(0)))))
        
        # 2. English words (case-insensitive)
        eng = sorted(ENGLISH_WORDS, key=len, reverse=True)
        el = {w.lower(): w for w in ENGLISH_WORDS}
        self._rules.append(('|'.join(r'\b' + re.escape(w) + r'\b' for w in eng),
                           lambda m: ENGLISH_START + ENGLISH_WORDS.index(el.get(m.group(0).lower(), m.group(0)))))
        
        # 3. Operators (sorted by length descending)
        ops = sorted(OPERATORS + DELIMITERS, key=len, reverse=True)
        self._rules.append(('|'.join(re.escape(o) for o in ops), self._op_id))
        
        # 4. Numbers (integers)
        self._rules.append((r'\b\d+\b', self._num_id))
        
        # 5. Builtins (case-insensitive)
        builtins_sorted = sorted(PYTHON_BUILTINS, key=len, reverse=True)
        bl = {b.lower(): b for b in PYTHON_BUILTINS}
        self._rules.append(('|'.join(r'\b' + re.escape(b) + r'\b' for b in builtins_sorted),
                           lambda m: BUILTIN_START + PYTHON_BUILTINS.index(bl.get(m.group(0).lower(), m.group(0)))))
        
        # 6. Identifiers → VAR slots or byte fallback
        self._rules.append((r'[a-zA-Z_]\w*', self._ident_id))
        
        # 7. Common ngrams (for English text)
        ngrams = sorted(COMMON_NGRAMS, key=len, reverse=True)
        self._rules.append(('|'.join(re.escape(n) for n in ngrams),
                           lambda m: NGRAM_START + COMMON_NGRAMS.index(m.group(0).lower())))
        
        # 8. Whitespace (spaces, tabs)
        self._rules.append((r'[ \t]+', lambda m: BYTE_START + 32))  # space
        
        # 9. Any other character → byte fallback
        self._rules.append((r'.', self._byte_id))
        
        # Compile all patterns into one master regex (case-insensitive)
        pattern = '|'.join(f'({p})' for p, _ in self._rules)
        self._master_re = re.compile(pattern, re.IGNORECASE)
        # Rebuild without inline (?i) flags
        self._rules = [(p.replace('(?i)', ''), h) for p, h in self._rules]
    
    def _op_id(self, m):
        s = m.group(0)
        if s in OPERATORS:
            return OP_START + OPERATORS.index(s)
        if s in DELIMITERS:
            return DELIM_START + DELIMITERS.index(s)
        return self._byte_id(m)
    
    def _num_id(self, m):
        n = int(m.group(0))
        return NUM_START + min(n % 100, 99)
    
    def _ident_id(self, m):
        # Unknown identifier → encode each char as byte token
        word = m.group(0)
        # Return list of byte tokens for each character
        ids = []
        for ch in word:
            b = ch.encode('utf-8', errors='replace')[0]
            ids.append(BYTE_START + (b % 119))
        return ids[0] if len(ids) == 1 else ids  # single token path
    
    def _byte_id(self, m):
        b = m.group(0).encode('utf-8', errors='replace')[0]
        return BYTE_START + (b % 119)
    
    def encode(self, text: str) -> List[int]:
        """Encode with BOS/EOS."""
        tokens = [BOS_ID]
        tokens.extend(self.encode_ordinary(text))
        tokens.append(EOS_ID)
        return tokens
    
    def encode_ordinary(self, text: str) -> List[int]:
        """Encode without BOS/EOS."""
        tokens = []
        for m in self._master_re.finditer(text):
            for i, (_, handler) in enumerate(self._rules):
                if m.group(i + 1) is not None:
                    result = handler(m)
                    if isinstance(result, list):
                        tokens.extend(result)
                    else:
                        tokens.append(result)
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
            if tid == NL_ID:
                parts.append('\n')
                continue
            if tid == INDENT_ID:
                parts.append('    ')
                continue
            if tid == SEP_ID:
                parts.append('|')
                continue
            if tid in TOKEN_NAMES:
                w = TOKEN_NAMES[tid]
                # Add space before words that aren't symbols
                if w.isalpha() and parts and parts[-1].isalpha():
                    parts.append(' ' + w)
                else:
                    parts.append(w)
            elif BYTE_START <= tid < VOCAB_SIZE:
                b = tid - BYTE_START
                if b == 32:
                    parts.append(' ')
                else:
                    parts.append(chr(b) if 32 <= b < 127 else '')
            else:
                parts.append('')
        return ''.join(parts)


# ---------------------------------------------------------------------------
# Variable normalizer
# ---------------------------------------------------------------------------

def normalize_variables(code: str) -> Tuple[str, list]:
    """
    Replace all user-defined identifiers with VAR_0, VAR_1, ... slots.
    Returns (normalized_code, list_of_original_names).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    
    # Collect all user-defined names
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            names.update(a.arg for a in node.args.args)
            if node.args.vararg: names.add(node.args.vararg.arg)
            if node.args.kwarg: names.add(node.args.kwarg.arg)
            for a in node.args.kwonlyargs: names.add(a.arg)
            for a in node.args.posonlyargs: names.add(a.arg)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
    
    # Filter out builtins, keywords
    reserved = set(PYTHON_KEYWORDS) | set(PYTHON_BUILTINS) | {'self', 'cls'}
    user_names = sorted(n for n in names if n not in reserved)
    
    # Replace with VAR_0..VAR_N
    norm = code
    for i, orig in enumerate(user_names):
        if i >= 100:
            break
        # Only replace whole words
        norm = re.sub(r'\b' + re.escape(orig) + r'\b', f'VAR_{i}', norm)
    
    return norm, user_names
