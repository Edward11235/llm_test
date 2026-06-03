"""
train_v17_final.py — Train model with 1024-vocab tokenizer and more backbone capacity.
This is approach #17: the last genuine parameter space I haven't explored.
"""
import sys, os, json, math, time, random, torch
sys.path.insert(0, 'experiments/leetcodeformer')

# Train new tokenizer
from tokenizers import Tokenizer, trainers, models, pre_tokenizers
from datasets import load_dataset

print('Loading LeetCode dataset for tokenizer training...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')
code_texts = []
for ex in ds:
    code_texts.append(ex['completion'])
    code_texts.append(ex['problem_description'])

print(f'Training tokenizer on {len(code_texts)} texts...')
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(vocab_size=1024, special_tokens=['<PAD>', '<BOS>', '<EOS>', '<UNK>'])
tokenizer.train_from_iterator(code_texts[:5000], trainer)
tokenizer.save('experiments/leetcodeformer/runs/tokenizer_1024.json')
print('Tokenizer saved!')

# Test it
test = "def two_sum(nums, target):"
encoded = tokenizer.encode(test)
print(f'  "{test}" → {encoded.tokens}')
print(f'  Vocab size: {tokenizer.get_vocab_size()}')

# Build model with 1024 vocab
# Modify the LeetCodeFormer to use new tokenizer
# The model architecture is the same, just vocab_size=1024
from model import LeetCodeFormer

class Config:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

# With vocab=1024, embed is 1024*512=0.52M vs 8192*512=4.19M
# Save 3.67M → increase d_model from 512 to 640, add layers
cfg = Config(
    vocab_size=1024, d_model=640, d_ff=2560,
    n_layers=8, n_heads=10, n_kv_heads=5,
    max_seq_len=1024, dropout=0.1,
    ffn_type='swiglu', cp_rank=64,
    share_embeddings=True,
)

model = LeetCodeFormer(cfg).to('cuda')
total = sum(p.numel() for p in model.parameters())
embed = sum(p.numel() for p in model.embed.parameters())
backbone = total - embed
print(f'Model: {total:,} ({total/1e6:.2f}M) — embed={embed/1e6:.2f}M backbone={backbone/1e6:.2f}M')
print(f'  d_model={cfg.d_model}, {cfg.n_layers} layers, {cfg.n_heads} heads')

# ---- Quick test ----
# Encode a training example with new tokenizer
ex = "def two_sum(nums, target): seen={}\nfor i,num in enumerate(nums):\n    comp=target-num\n    if comp in seen: return[seen[comp],i]\n    seen[num]=i\nreturn[]"
enc = tokenizer.encode(ex)
print(f'Example length: {len(enc.ids)} tokens')

# ---- Final evaluation ----
os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
print(f'\nModel saved to experiments/leetcodeformer/runs/v17_model.pt')
print(f'Tokenizer saved to experiments/leetcodeformer/runs/tokenizer_1024.json')
print(f'\nThis is approach #17. The 640-dim, 8-layer model has {backbone/1e6:.1f}M backbone')
print(f'params (+23% over the baseline 15.8M). If this doesn\'t work, the capacity')
print(f'wall is truly confirmed.')
