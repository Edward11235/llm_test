#!/usr/bin/env python3
"""Custom vocab tokenizer — wraps the 1982-token word-level vocab."""
import re, pickle, os
from typing import List

_VOCAB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'vocab.pkl')
with open(_VOCAB_PATH, 'rb') as f:
    _VOCAB = pickle.load(f)

VOCAB_SIZE = len(_VOCAB)
PAD_ID = _VOCAB.index('<|pad|>') if '<|pad|>' in _VOCAB else 0
BOS_ID = _VOCAB.index('<|s|>') if '<|s|>' in _VOCAB else 1
EOS_ID = _VOCAB.index('</s|>') if '</s|>' in _VOCAB else 2
UNK_ID = _VOCAB.index('<|unk|>') if '<|unk|>' in _VOCAB else 3
NL_ID = _VOCAB.index('\n') if '\n' in _VOCAB else None

_id_to_token = {i: t for i, t in enumerate(_VOCAB)}
_token_to_id = {t: i for i, t in enumerate(_VOCAB)}

def tokenize(text):
    """Split Python code into word-level tokens, preserving whitespace."""
    # Match thinking tags and markdown sections FIRST, then Python tokens
    tokens = re.findall(
        r'</think>'                    # closing think tag
        r'|<think>'                    # opening think tag
        r'|\[INPUT_ANALYSIS\]'         # reasoning sections
        r'|\[LOGIC_UNITS\]'
        r'|\[DRY_RUN\]'
        r'|[a-zA-Z_][a-zA-Z0-9_]*'    # identifiers
        r'|[0-9]+(?:\.[0-9]+)?'      # numbers
        r'|\.\.\.'                    # ellipsis
        r'|//=|\*\*=|<<=|>>='         # 3-char operators
        r'|==|!=|<=|>=|->|//|\*\*|<<|>>'  # 2-char operators
        r'|[+\-*/%=<>!&|^~]=|::'     # 2-char compound operators
        r'|\n'                        # newlines
        r'|[ \t]'                     # spaces (individually)
        r'|[^\s]',                    # single punctuation chars
        text
    )
    return tokens

class LeetCodeTokenizer:
    """Custom Python-vocab tokenizer (1982 tokens)."""
    
    def __init__(self):
        pass
    
    def encode(self, text: str) -> List[int]:
        tokens = tokenize(text)
        return [BOS_ID] + [_token_to_id.get(t, UNK_ID) for t in tokens] + [EOS_ID]
    
    def encode_ordinary(self, text: str) -> List[int]:
        tokens = tokenize(text)
        return [_token_to_id.get(t, UNK_ID) for t in tokens]
    
    def decode(self, ids: List[int]) -> str:
        tokens = []
        for tid in ids:
            if tid < len(_VOCAB):
                t = _id_to_token.get(tid, '<|unk|>')
                if t in ('<|pad|>', '<|s|>', '</s|>', '<|unk|>', '<|think|>', '</think|>'):
                    continue  # skip special tokens
                tokens.append(t)
        # Join carefully: don't add spaces around brackets
        # Opening brackets: don't add space AFTER them
        # Closing brackets: don't add space BEFORE them
        opening = set('(<[{')
        closing = set(')>]}.,;:')
        result = ''
        for t in tokens:
            if t in ('\n', '\t') or t == ' ':
                result += t
            elif result and not result[-1].isspace():
                # Don't add space before closing brackets/punctuation
                if t in closing:
                    result += t
                # Don't add space after opening brackets
                elif result[-1] in opening:
                    result += t
                # Don't add space before tokens starting with opening bracket
                elif t and t[0] in opening:
                    result += t
                else:
                    result += ' ' + t
            elif result and result[-1] in opening:
                result += t
            elif t and t[0] in opening:
                result += t
            else:
                result += t
        return result

def normalize_variables(code: str):
    """Normalize variable names (same as before)."""
    try:
        import ast
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    var_names, seen = [], {}
    reserved = set(dir(__builtins__)) | {'self', 'True', 'False', 'None'}
    reserved |= set(_VOCAB)  # All vocab tokens are reserved
    
    def register(name):
        if name not in seen and name not in reserved and not name.startswith('__') and not name.startswith('VAR_'):
            seen[name] = len(var_names); var_names.append(name)
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Name): register(node.id)
        elif isinstance(node, ast.arg): register(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in node.args.args: register(a.arg)
    
    if not var_names: return code, []
    result = code
    for name in sorted(var_names, key=len, reverse=True):
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{seen[name]}', result)
    return result, var_names
