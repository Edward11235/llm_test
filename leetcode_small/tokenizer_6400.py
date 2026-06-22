#!/usr/bin/env python3
"""tokenizer_6400.py — Wrapper around MiniMind's 6400-vocab BPE tokenizer."""
from transformers import AutoTokenizer

class LeetCodeTokenizer6400:
    """6400-vocab tokenizer using MiniMind's BPE model."""
    
    def __init__(self):
        self._tok = AutoTokenizer.from_pretrained(
            '/home/edward/桌面/minimind/model/', trust_remote_code=True)
        self.vocab_size = 6400
        self.PAD_ID = 0   # <|endoftext|>
        self.BOS_ID = 1   # <|im_start|>
        self.EOS_ID = 2   # <|im_end|>
        self.UNK_ID = 0
    
    def encode(self, text):
        """Encode with BOS/EOS."""
        return [self.BOS_ID] + self._tok.encode(text) + [self.EOS_ID]
    
    def encode_ordinary(self, text):
        """Encode without BOS/EOS."""
        return self._tok.encode(text)
    
    def decode(self, ids):
        """Decode token IDs to text."""
        return self._tok.decode(ids)
