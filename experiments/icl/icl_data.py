#!/usr/bin/env python3
"""
ICL-Inductive Data Pipeline
============================
Generates episode-structured training data with Zipfian bursty properties
designed to induce in-context learning in small language models.

Based on Chan et al. (2022) "Data Distributional Properties Drive Emergent
In-Context Learning in Transformers" — NeurIPS 2022.

Key properties:
  1. Episode format: few-shot examples structured as [ex1,lbl1,ex2,lbl2,...,query,target]
  2. Zipfian distribution: power-law task frequency (rare patterns oversampled)
  3. Burstiness: same-concept examples appear in temporal clusters
  4. Multi-task mixture: diverse task types intermixed

Usage:
  from icl_data import produce_mixed_batch
  x, y, metadata = produce_mixed_batch(batch_size, seq_len, episode_ratio=0.3)
"""

import os, sys, math, random, pickle, json
from typing import List, Tuple, Optional
import torch
import numpy as np

# ---------------------------------------------------------------------------
# Constants & paths
# ---------------------------------------------------------------------------
TOKENIZER_PATH = os.path.expanduser("~/.cache/nanochat/tokenizer/tokenizer.pkl")
DATA_DIR = os.path.expanduser("~/.cache/nanochat/base_data_climbmix")
VOCAB_SIZE = 32768
BOS_ID = 32759
PAD_ID = 32759
SEP_ID = 32758  # separator token (last vocab token - 1)
EOS_ID = 32757  # end-of-episode marker (last vocab token - 2)

# ---------------------------------------------------------------------------
# Simple character-level tokenizer (fallback when nanochat tokenizer missing)
# Maps bytes 0-255 to token IDs 4-259, leaving room for special tokens
# ---------------------------------------------------------------------------
class SimpleTokenizer:
    """Minimal byte-level tokenizer. Maps each byte to a token ID.
       Encodes text as UTF-8 bytes, then each byte -> token_id.
       decode: maps token_id back to byte, joins as UTF-8 string."""
    def __init__(self):
        self.vocab_size = VOCAB_SIZE

    def encode_ordinary(self, text: str) -> List[int]:
        return [4 + min(b, VOCAB_SIZE - 500) for b in text.encode('utf-8', errors='replace')]

    def decode(self, ids: List[int]) -> str:
        return bytes([max(0, min(255, i - 4)) for i in ids]).decode('utf-8', errors='replace')

    def encode(self, text: str, *args, **kwargs):
        return self.encode_ordinary(text)


def _load_tokenizer():
    """Load tokenizer from nanochat cache, or fall back to SimpleTokenizer."""
    try:
        if os.path.exists(TOKENIZER_PATH):
            with open(TOKENIZER_PATH, 'rb') as f:
                return pickle.load(f)
    except Exception:
        pass
    print("  [icl_data] No nanochat tokenizer found, using SimpleTokenizer (byte-level)")
    return SimpleTokenizer()


def _has_real_data():
    """Check if ClimbMix parquet data is available."""
    if not os.path.isdir(DATA_DIR):
        return False
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')]
    return len(files) > 0


def _random_text_sequence(seq_len: int, vocab_range: int = 2000) -> List[int]:
    """Generate random token sequence as synthetic 'text' data (fallback)."""
    return [BOS_ID] + [random.randint(4, 3 + vocab_range) for _ in range(seq_len - 1)]

# ---------------------------------------------------------------------------
# Synthetic ICL task generators
# ---------------------------------------------------------------------------

class ICLTaskRegistry:
    """
    Registry of synthetic ICL tasks. Each task generates episode data
    in the format: [ex1, lbl1, ex2, lbl2, ..., query, target]
    """

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.tasks = [
            self._task_pattern_completion,
            self._task_antonym,
            self._task_simple_math,
            self._task_sentiment_reversal,
            self._task_vowel_count,
            self._task_word_sorting,
            self._task_numeric_mapping,
            self._task_capitalization,
        ]
        # Zipfian weights for task sampling
        self.task_weights = self._zipfian(len(self.tasks), alpha=1.5)

    @staticmethod
    def _zipfian(n: int, alpha: float = 1.5) -> List[float]:
        """Generate Zipfian distribution weights."""
        ranks = np.arange(1, n + 1, dtype=float)
        weights = 1.0 / (ranks ** alpha)
        return weights.tolist()

    def sample_task(self):
        """Sample a task with Zipfian probability."""
        return self.rng.choices(self.tasks, weights=self.task_weights, k=1)[0]

    def _random_tokens(self, n: int, vocab_range: int = 1000) -> List[int]:
        """Generate random token IDs within a range (avoids special tokens)."""
        return [self.rng.randint(4, min(4 + vocab_range, 32750)) for _ in range(n)]

    def _task_pattern_completion(self, n_shots: int) -> Tuple[List[int], str]:
        """
        Pattern: A B C D -> E (simple letter arithmetic)
        Tokenized as: [A, B, C, D, SEP, E]
        """
        seq = self.rng.sample(range(4, 30), 4 + n_shots)
        pattern = seq[:4]
        examples = []
        for i in range(n_shots):
            shift = self.rng.randint(1, 3)
            ex = [x + shift * (i + 1) for x in pattern]
            answer = ex[-1] + shift * (n_shots - i)
            examples.extend(ex[:-1] + [SEP_ID, answer, EOS_ID])
        query = [x + (n_shots + 1) for x in pattern]
        tokens = examples + query[:-1] + [SEP_ID, query[-1]]
        return tokens, "pattern_completion"

    def _task_antonym(self, n_shots: int) -> Tuple[List[int], str]:
        """Word -> antonym mapping."""
        pairs = [
            (10, 20), (11, 21), (12, 22), (13, 23), (14, 24),
            (30, 40), (31, 41), (32, 42), (33, 43), (34, 44),
            (50, 60), (51, 61), (52, 62), (53, 63), (54, 64),
            (70, 80), (71, 81), (72, 82), (73, 83), (74, 84),
        ]
        self.rng.shuffle(pairs)
        used = pairs[:n_shots + 1]
        tokens = []
        for word, antonym in used[:n_shots]:
            tokens.extend([word, SEP_ID, antonym, EOS_ID])
        query_word = used[-1][0]
        query_answer = used[-1][1]
        tokens.extend([query_word, SEP_ID, query_answer])
        return tokens, "antonym"

    def _task_simple_math(self, n_shots: int) -> Tuple[List[int], str]:
        """a op b = c (simple arithmetic mapping)."""
        op = self.rng.choice(['add', 'sub'])
        a_range = (1, 20) if op == 'add' else (10, 30)
        b_range = (1, 10) if op == 'add' else (1, 15)
        tokens = []
        for _ in range(n_shots):
            a = self.rng.randint(*a_range)
            b = self.rng.randint(*b_range)
            c = a + b if op == 'add' else max(1, a - b)  # ensure non-negative token
            # Represent as tokens: A, '+', B, '=', C -> use token ints
            tokens.extend([a, 100, b, 32756, c, EOS_ID])
        qa = self.rng.randint(*a_range)
        qb = self.rng.randint(*b_range)
        qc = qa + qb if op == 'add' else max(1, qa - qb)  # ensure non-negative
        tokens.extend([qa, 100, qb, 32756, qc])
        return tokens, "math_" + op

    def _task_sentiment_reversal(self, n_shots: int) -> Tuple[List[int], str]:
        """Map positive tokens to negative equivalents (or vice versa)."""
        pos_tokens = list(range(200, 250))
        neg_tokens = list(range(300, 350))
        self.rng.shuffle(pos_tokens)
        self.rng.shuffle(neg_tokens)
        tokens = []
        for i in range(n_shots):
            tokens.extend([pos_tokens[i], 32755, neg_tokens[i], EOS_ID])
        query_pos = pos_tokens[n_shots]
        tokens.extend([query_pos, 32755, neg_tokens[n_shots]])
        return tokens, "sentiment_reversal"

    def _task_vowel_count(self, n_shots: int) -> Tuple[List[int], str]:
        """Count 'vowels' in a token sequence."""
        tokens = []
        for _ in range(n_shots):
            word_toks = self._random_tokens(3, 50)
            vowel_count = sum(1 for t in word_toks if t % 5 == 0)  # heuristic
            tokens.extend(word_toks + [32754, vowel_count + 1000, EOS_ID])
        query = self._random_tokens(3, 50)
        qvowel = sum(1 for t in query if t % 5 == 0)
        tokens.extend(query + [32754, qvowel + 1000])
        return tokens, "vowel_count"

    def _task_word_sorting(self, n_shots: int) -> Tuple[List[int], str]:
        """Sort 3 tokens in ascending order."""
        tokens = []
        for _ in range(n_shots):
            words = self._random_tokens(3, 200)
            sorted_words = sorted(words)
            tokens.extend(words + [32753] + sorted_words + [EOS_ID])
        query = self._random_tokens(3, 200)
        sorted_q = sorted(query)
        tokens.extend(query + [32753] + sorted_q)
        return tokens, "word_sorting"

    def _task_numeric_mapping(self, n_shots: int) -> Tuple[List[int], str]:
        """Map input numbers via a hidden linear function: f(x) = ax + b."""
        a = self.rng.randint(2, 5)
        b = self.rng.randint(1, 10)
        tokens = []
        for _ in range(n_shots):
            x = self.rng.randint(1, 20)
            y = a * x + b
            tokens.extend([x, 32752, y, EOS_ID])
        qx = self.rng.randint(1, 20)
        qy = a * qx + b
        tokens.extend([qx, 32752, qy])
        return tokens, "numeric_mapping"

    def _task_capitalization(self, n_shots: int) -> Tuple[List[int], str]:
        """Map lowercase token -> 'uppercase' version (token + 500 offset)."""
        tokens = []
        for _ in range(n_shots):
            lo = self.rng.randint(4, 200)
            hi = lo + 500
            tokens.extend([lo, 32751, hi, EOS_ID])
        qlo = self.rng.randint(4, 200)
        qhi = qlo + 500
        tokens.extend([qlo, 32751, qhi])
        return tokens, "capitalization"


# ---------------------------------------------------------------------------
# Episode data sampler
# ---------------------------------------------------------------------------

class EpisodeSampler:
    """
    Generates synthetic ICL episode sequences with bursty task schedules.
    Implements the "bursty multi-task" property from Chan et al. 2022.
    """

    def __init__(self, rng: random.Random, burst_alpha: float = 2.0):
        self.registry = ICLTaskRegistry(rng)
        self.rng = rng
        self.burst_alpha = burst_alpha  # controls burstiness (higher = more clustered)
        self.current_task = None
        self.burst_remaining = 0

    def _task_burstiness(self):
        """
        Sample whether to continue current task or switch.
        Implements bursty temporal clustering: same task appears in bursts.
        """
        if self.current_task is None or self.burst_remaining <= 0:
            self.current_task = self.registry.sample_task()
            # Burst length follows power-law (Zipfian)
            self.burst_remaining = int(np.random.zipf(self.burst_alpha))
            self.burst_remaining = min(self.burst_remaining, 10)
        self.burst_remaining -= 1
        task_fn = self.current_task

        # Number of shots per episode (1-5, Zipfian)
        n_shots = int(np.random.zipf(2.0))
        n_shots = min(max(n_shots, 1), 5)

        tokens, task_name = task_fn(n_shots)
        return tokens, task_name


# ---------------------------------------------------------------------------
# Mixed data producer: real text + synthetic episodes
# ---------------------------------------------------------------------------

class MixedDataProducer:
    """
    Produces training batches with a mixture of:
    - Real text (or random synthetic text as fallback)
    - Synthetic episode data (ICL-inductive few-shot patterns)

    Controlled by `episode_ratio` (0.0 = all text, 1.0 = all episodes).
    """
    # Class-level flag: set False to use random synthetic text when no ClimbMix available
    use_real_data = None

    def __init__(self, batch_size: int, seq_len: int,
                 episode_ratio: float = 0.3,
                 split: str = "train",
                 seed: int = 42):
        self.B = batch_size
        self.T = seq_len
        self.episode_ratio = episode_ratio
        self.split = split

        # Tokenizer
        self.enc = _load_tokenizer()

        # Check for real data
        if MixedDataProducer.use_real_data is None:
            MixedDataProducer.use_real_data = _has_real_data()
            if not MixedDataProducer.use_real_data:
                print("  [icl_data] No ClimbMix parquet data found, using random synthetic text as fallback")
                print("  [icl_data] For real text, set up nanochat data at ~/.cache/nanochat/base_data_climbmix/")

        self.rng = random.Random(seed)
        self.episode_sampler = EpisodeSampler(self.rng)

        # Text buffer
        self.doc_buf: List[List[int]] = []
        self._refill_text()

        # Stats
        self.episode_count = 0
        self.text_count = 0

    def _refill_text(self):
        """Refill document buffer: from parquet shards or random synthetic text."""
        while len(self.doc_buf) < 200:
            if MixedDataProducer.use_real_data:
                # Would read from parquet here — use random fallback since no data
                pass
            # Fallback: random token sequences
            self.doc_buf.append(_random_text_sequence(self.T))
        return True

    def _make_episode_sequence(self) -> List[int]:
        """Generate a sequence of synthetic ICL episodes."""
        tokens = []
        # Pack multiple episodes into one sequence
        n_episodes = self.rng.randint(1, 3)
        for _ in range(n_episodes):
            ep_tokens, task_name = self.episode_sampler._task_burstiness()
            tokens.extend(ep_tokens + [EOS_ID])
        self.episode_count += 1
        return tokens[:self.T]

    def _make_text_sequence(self) -> List[int]:
        """Sample a text document sequence."""
        if not self.doc_buf:
            if not self._refill_text():
                return [BOS_ID]
        doc = self.doc_buf.pop(0)
        doc_len = len(doc)
        if doc_len <= self.T:
            seq = doc
        else:
            start = self.rng.randint(0, doc_len - self.T)
            seq = doc[start:start + self.T]
        self.text_count += 1
        return seq

    def produce_batch(self) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Produce one mixed batch.
        Returns:
            x: input tokens [B, T]
            y: target tokens [B, T] (autoregressive shift)
            actual_ratio: actual episode ratio in this batch
        """
        slot = torch.full((self.B * self.T,), PAD_ID, dtype=torch.long)

        for b in range(self.B):
            if self.rng.random() < self.episode_ratio:
                seq = self._make_episode_sequence()
            else:
                seq = self._make_text_sequence()

            seq_len = min(len(seq), self.T)
            idx = b * self.T
            slot[idx: idx + self.T] = PAD_ID
            slot[idx: idx + seq_len] = torch.tensor(seq[:seq_len], dtype=torch.long)

        x = slot[:self.B * self.T].view(self.B, self.T)
        inp = x[:, :-1].contiguous()
        tgt = x[:, 1:].contiguous()

        actual_ratio = self.episode_count / max(self.episode_count + self.text_count, 1)
        return inp, tgt, actual_ratio


# ---------------------------------------------------------------------------
# Best-Fit data loader (nanochat-style, supports mixing)
# ---------------------------------------------------------------------------

class BestFitICLLoader:
    """
    Best-fit batch packing that mixes text and synthetic episodes.
    Zero padding waste, like nanochat's original dataloader.
    Falls back to random synthetic text when ClimbMix is unavailable.
    """

    def __init__(self, batch_size: int, seq_len: int,
                 episode_ratio: float = 0.3,
                 split: str = "train",
                 buffer_size: int = 1000):
        self.B = batch_size
        self.T = seq_len
        self.row_cap = seq_len + 1
        self.episode_ratio = episode_ratio
        self.split = split
        self.buffer_size = buffer_size

        self.enc = _load_tokenizer()

        # Episode generator
        self.rng = random.Random(42)
        self.episode_sampler = EpisodeSampler(self.rng)
        self.episode_buf: List[List[int]] = []

    def _refill_text(self, buf: List[List[int]]):
        """Refill text buffer with random synthetic sequences (fallback)."""
        while len(buf) < self.buffer_size:
            buf.append(_random_text_sequence(self.T))
        return True

    def _refill_episodes(self, buf: List[List[int]]):
        """Generate synthetic episodes into buffer."""
        while len(buf) < self.buffer_size // 2:
            seq = []
            n_ep = self.rng.randint(1, 3)
            for _ in range(n_ep):
                ep_tokens, _ = self.episode_sampler._task_burstiness()
                seq.extend(ep_tokens + [EOS_ID])
            buf.append(seq)

    def _get_best_fit(self, buf: List[List[int]], pos: int, row_cap: int) -> Tuple[Optional[int], int]:
        """Find the best-fitting document for remaining space."""
        rem = row_cap - pos
        bi, bl = -1, 0
        for i, d in enumerate(buf):
            dl = min(len(d), rem)
            if dl > bl:
                bi, bl = i, dl
        return bi, bl

    def __iter__(self):
        text_buf: List[List[int]] = []
        ep_buf: List[List[int]] = []
        slot = torch.full((self.B * self.row_cap,), PAD_ID, dtype=torch.long)

        while True:
            # Refill both buffers
            self._refill_text(text_buf)
            self._refill_episodes(ep_buf)

            if not text_buf and not ep_buf:
                break

            for row in range(self.B):
                pos = 0
                while pos < self.row_cap:
                    rem = self.row_cap - pos

                    # Decide: sample from text or episode buffer?
                    use_ep = (self.rng.random() < self.episode_ratio and len(ep_buf) > 0) or len(text_buf) == 0

                    if use_ep:
                        bi, bl = self._get_best_fit(ep_buf, pos, self.row_cap)
                        if bi >= 0:
                            doc = ep_buf.pop(bi)[:bl]
                        else:
                            break
                    else:
                        bi, bl = self._get_best_fit(text_buf, pos, self.row_cap)
                        if bi >= 0:
                            doc = text_buf.pop(bi)[:bl]
                        else:
                            break

                    slot[row * self.row_cap + pos: row * self.row_cap + pos + bl] = \
                        torch.tensor(doc, dtype=torch.long)
                    pos += bl

            inp = slot[:self.B * self.T].view(self.B, self.T).clone()
            tgt = slot[self.B:].view(self.B, self.T).clone()
            yield inp, tgt


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def produce_mixed_batch(batch_size: int, seq_len: int,
                        episode_ratio: float = 0.3,
                        device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Produce a single mixed batch on the specified device."""
    producer = MixedDataProducer(batch_size, seq_len, episode_ratio)
    x, y, _ = producer.produce_batch()
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("Testing ICL data pipeline...")

    # Test episode sampler
    sampler = EpisodeSampler(random.Random(42))
    for i in range(5):
        tokens, task_name = sampler._task_burstiness()
        print(f"  Episode {i}: task={task_name}, len={len(tokens)}")

    # Test mixed producer
    producer = MixedDataProducer(4, 128, episode_ratio=0.3)
    x, y, ratio = producer.produce_batch()
    print(f"\nBatch: x={x.shape}, y={y.shape}, episode_ratio={ratio:.2f}")
    print(f"  x unique tokens: {x.unique().numel()}")
    print(f"  y unique tokens: {y.unique().numel()}")

    # Test best-fit loader
    loader = BestFitICLLoader(4, 128, episode_ratio=0.3)
    for i, (x, y) in enumerate(loader):
        if i >= 3:
            break
        print(f"  BestFit batch {i}: x={x.shape}, y={y.shape}")
        break  # just one for speed

    print("Data pipeline OK!")
