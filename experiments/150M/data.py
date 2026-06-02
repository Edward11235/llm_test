"""
Simple data loader for ClimbMix parquet files using nanochat tokenizer.
"""
import os, pickle, torch
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset

TOKENIZER_PATH = os.path.expanduser("~/.cache/nanochat/tokenizer/tokenizer.pkl")
DATA_DIR = os.path.expanduser("~/.cache/nanochat/base_data_climbmix")
BOS_ID = 32759  # <|bos|> token

def load_tokenizer():
    with open(TOKENIZER_PATH, 'rb') as f:
        enc = pickle.load(f)
    return enc

class ParquetIterable(IterableDataset):
    """Iterable over parquet files, yields tokenized documents with BOS prefix."""
    def __init__(self, split="train", max_seq_len=1024, epoch_mult=5):
        assert split in ("train", "val")
        self.split = split
        self.max_seq_len = max_seq_len
        self.epoch_mult = epoch_mult
        self.tokenizer = load_tokenizer()

    def _list_shards(self):
        files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')])
        if self.split == "train":
            files = [f for f in files if not f.endswith('06542.parquet')]
        else:
            files = [f for f in files if f.endswith('06542.parquet')]
        return [os.path.join(DATA_DIR, f) for f in files]

    def __iter__(self):
        tokenizer = self.tokenizer
        bos = BOS_ID
        shards = self._list_shards()
        for epoch in range(self.epoch_mult):
            for shard_path in shards:
                pf = pq.ParquetFile(shard_path)
                for rg_idx in range(pf.num_row_groups):
                    rg = pf.read_row_group(rg_idx)
                    docs = rg.column('text').to_pylist()
                    for doc in docs:
                        ids = tokenizer.encode_ordinary(doc)
                        if len(ids) < 1:
                            continue
                        # Prepend BOS
                        ids = [bos] + ids
                        # Yield full sequences; long docs get truncated
                        total_len = len(ids)
                        if total_len <= self.max_seq_len:
                            yield ids
                        else:
                            # Crop to max_seq_len
                            yield ids[:self.max_seq_len]

def collate_fn(batch, max_seq_len=1024, pad_id=32759):
    """Pad batch to fixed max_seq_len.
    Returns (inputs, targets) where targets = inputs shifted by 1.
    """
    B = len(batch)
    inputs = torch.full((B, max_seq_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(batch):
        L = min(len(ids), max_seq_len)
        inputs[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
    # Autoregressive shift: predict next token
    x = inputs[:, :-1].contiguous()
    y = inputs[:, 1:].contiguous()
    return x, y
