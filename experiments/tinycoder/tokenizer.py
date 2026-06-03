"""
TinyCoder — Python-optimized BPE tokenizer (8K vocab)
Trains on Python files from the system to build a code-aware vocabulary.
"""
import os, json, glob
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders

VOCAB_SIZE = 8192
SPECIAL_TOKENS = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|fim_prefix|>": 3,
    "<|fim_middle|>": 4,
    "<|fim_suffix|>": 5,
    "<|mask|>": 6,
    "<|unk|>": 7,
}
TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.json")


def find_python_files():
    """Find .py files on the system for tokenizer training."""
    paths = []
    # User's own projects
    for base in [
        os.path.expanduser("~/Desktop/ternary_liquid_LLM_research"),
        os.path.expanduser("~"),
    ]:
        if os.path.exists(base):
            for root, dirs, files in os.walk(base):
                # Skip hidden dirs and venvs
                dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', '__pycache__', 'node_modules')]
                for f in files:
                    if f.endswith('.py'):
                        paths.append(os.path.join(root, f))
    # Also sample from system Python lib
    stdlib = os.path.dirname(os.__file__)
    if os.path.exists(stdlib):
        for root, dirs, files in os.walk(stdlib):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']
            for f in files:
                if f.endswith('.py'):
                    paths.append(os.path.join(root, f))
                    if len(paths) >= 2000:
                        break
            if len(paths) >= 2000:
                break
    print(f"Found {len(paths)} Python files for tokenizer training")
    return paths


def train_tokenizer(save_path=TOKENIZER_PATH):
    """Train a BPE tokenizer on Python files."""
    # Start with a byte-level BPE
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Replace(r"\s+", " "),
        normalizers.NFKD(),
    ])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=list(SPECIAL_TOKENS.keys()),
        min_frequency=2,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    
    files = find_python_files()
    print(f"Training tokenizer on {len(files)} files...")
    tokenizer.train(files, trainer)
    tokenizer.save(save_path)
    print(f"Tokenizer saved to {save_path}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    return tokenizer


def get_tokenizer(path=TOKENIZER_PATH):
    """Load trained tokenizer or train if not found."""
    if os.path.exists(path):
        tokenizer = Tokenizer.from_file(path)
        print(f"Loaded tokenizer from {path} (vocab={tokenizer.get_vocab_size()})")
        return tokenizer
    print(f"Tokenizer not found at {path}, training...")
    return train_tokenizer(path)


class TinyCoderTokenizer:
    """Wrapper around HuggingFace tokenizer for TinyCoder training."""
    def __init__(self, tokenizer=None, path=TOKENIZER_PATH):
        if tokenizer is None:
            tokenizer = get_tokenizer(path)
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.get_vocab_size()
        self.bos_id = SPECIAL_TOKENS["<|bos|>"]
        self.eos_id = SPECIAL_TOKENS["<|eos|>"]
        self.pad_id = SPECIAL_TOKENS["<|pad|>"]
        self.fim_prefix_id = SPECIAL_TOKENS["<|fim_prefix|>"]
        self.fim_middle_id = SPECIAL_TOKENS["<|fim_middle|>"]
        self.fim_suffix_id = SPECIAL_TOKENS["<|fim_suffix|>"]

    def encode(self, text, add_bos=True, add_eos=False):
        ids = self.tokenizer.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def encode_batch(self, texts, add_bos=True, add_eos=False):
        return [self.encode(t, add_bos, add_eos) for t in texts]


if __name__ == '__main__':
    tok = TinyCoderTokenizer()
    # Test
    test = "def hello():\n    print('hello world')\n    return 42"
    ids = tok.encode(test, add_bos=True)
    print(f"Test encode: {len(ids)} tokens")
    print(f"  IDs: {ids[:20]}...")
    decoded = tok.decode(ids)
    print(f"  Decoded: {decoded[:80]}...")
    print(f"Vocab size: {tok.vocab_size}")
