#!/usr/bin/env python3
"""
icl_eval.py — ICL Evaluation Suite
=====================================
Comprehensive battery of in-context learning benchmarks for small LMs.

Tests whether a trained model can:
1. Learn patterns from in-context examples (pattern completion)
2. Perform symbolic mapping from examples (antonyms, translation)
3. Solve regression from few examples (linear function fitting)
4. Classify novel labels from demonstrations
5. Complete analogies from examples

Usage:
    python icl_eval.py --model PATH_TO_MODEL.pt [--preset 100M]
    python icl_eval.py --model-dir ../models/exp001/ [--compare]
"""

import os, sys, math, random, json, argparse
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn.functional as F
import numpy as np

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, 'lib'))
from model import GPT, GPTConfig

# ---------------------------------------------------------------------------
# ICL Test Tasks
# ---------------------------------------------------------------------------

class ICLBenchmark:
    """
    Collection of ICL evaluation tasks.
    Each task provides few-shot episodes and checks if the model
    can infer the correct answer from in-context examples.
    """

    def __init__(self, model, tokenizer_enc, device="cuda", rng_seed=42):
        self.model = model
        self.enc = tokenizer_enc
        self.device = device
        self.rng = random.Random(rng_seed)
        self.results = {}

    def _tokenize(self, text: str) -> List[int]:
        return self.enc.encode_ordinary(text)

    def _decode(self, token_ids) -> str:
        return self.enc.decode(token_ids)

    def _run_episode(self, context_tokens: List[int],
                     answer_tokens: List[int],
                     n_shots: int = 3) -> bool:
        """
        Run a single few-shot episode.
        Format: [ex1, lbl1, ex2, lbl2, ..., query]
        Model must predict the answer.
        """
        # Build episode
        episode = context_tokens[:]
        # Add separator before answer
        inp = torch.tensor(episode, dtype=torch.long, device=self.device).unsqueeze(0)
        if inp.size(1) > self.model.config.n_positions:
            inp = inp[:, -self.model.config.n_positions:]

        with torch.no_grad():
            logits, _ = self.model(inp)
            pred_token = logits[0, -1].argmax().item()

        return pred_token in answer_tokens

    # ---- Task 1: Pattern Copying ----
    def eval_pattern_copy(self, n_trials=50, n_shots=3) -> Dict:
        """Copy a pattern of digits. Tests basic pattern recognition."""
        correct = 0
        for _ in range(n_trials):
            # Generate a rule: map input digits to output digits
            mapping = {}
            digits = list(range(10))
            self.rng.shuffle(digits)
            for i in range(5):
                mapping[digits[i]] = digits[i + 5]

            tokens = []
            for _ in range(n_shots):
                k = self.rng.choice(list(mapping.keys()))
                v = mapping[k]
                tokens.extend([k + 100, v + 200])  # separate token ranges

            query = self.rng.choice(list(mapping.keys()))
            expected = mapping[query]
            tokens.append(query + 100)

            inp = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = self.model(inp)
                pred = logits[0, -1].argmax().item()
            if pred == expected + 200:
                correct += 1

        acc = correct / max(n_trials, 1)
        return {"pattern_copy_acc": acc, "pattern_copy_trials": n_trials}

    # ---- Task 2: Linear Regression ----
    def eval_linear_regression(self, n_trials=50, n_shots=4) -> Dict:
        """
        Learn f(x) = ax + b from examples and predict on new x.
        Uses token ranges: inputs 1000-2000, outputs 3000-4000.
        """
        correct = 0
        for _ in range(n_trials):
            a = self.rng.randint(1, 5)
            b = self.rng.randint(1, 10)
            tokens = []
            for _ in range(n_shots):
                x = self.rng.randint(1, 20)
                y = a * x + b
                tokens.extend([1000 + x, 3000 + y])

            qx = self.rng.randint(1, 20)
            qy = a * qx + b
            tokens.append(1000 + qx)

            inp = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
            if inp.size(1) > self.model.config.n_positions:
                inp = inp[:, -self.model.config.n_positions:]

            with torch.no_grad():
                logits, _ = self.model(inp)
                pred = logits[0, -1].argmax().item()

            if pred == 3000 + qy:
                correct += 1

        acc = correct / max(n_trials, 1)
        return {"linear_regression_acc": acc, "linear_regression_trials": n_trials}

    # ---- Task 3: Few-shot Classification ----
    def eval_few_shot_classification(self, n_trials=50, n_shots=5) -> Dict:
        """
        Classify inputs into novel categories from examples.
        Token ranges: features 4000-4500, labels 5000-5009.
        """
        correct = 0
        for _ in range(n_trials):
            # Random partition of feature space
            boundary = self.rng.randint(10, 20)
            tokens = []
            for _ in range(n_shots):
                feat = self.rng.randint(1, 40)
                label = 5000 if feat <= boundary else 5001
                tokens.extend([4000 + feat, label])

            qf = self.rng.randint(1, 40)
            expected = 5000 if qf <= boundary else 5001
            tokens.append(4000 + qf)

            inp = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
            if inp.size(1) > self.model.config.n_positions:
                inp = inp[:, -self.model.config.n_positions:]

            with torch.no_grad():
                logits, _ = self.model(inp)
                pred = logits[0, -1].argmax().item()

            if pred == expected:
                correct += 1

        acc = correct / max(n_trials, 1)
        return {"few_shot_classification_acc": acc, "few_shot_classification_trials": n_trials}

    # ---- Task 4: Word Analogy ----
    def eval_word_analogy(self, n_trials=50, n_shots=2) -> Dict:
        """
        A:B :: C:D analogies from token mappings.
        E.g., 10:20 :: 30:?  (where mapping is +10)
        """
        correct = 0
        for _ in range(n_trials):
            op = self.rng.choice(['add', 'multiply'])
            if op == 'add':
                delta = self.rng.randint(1, 10)
                tokens = []
                for _ in range(n_shots):
                    a = self.rng.randint(10, 50)
                    b = a + delta
                    tokens.extend([a, b])
                c = self.rng.randint(10, 50)
                d = c + delta
                tokens.append(c)
            else:
                mult = self.rng.randint(2, 4)
                tokens = []
                for _ in range(n_shots):
                    a = self.rng.randint(2, 10)
                    b = a * mult
                    tokens.extend([a + 100, b + 200])
                c = self.rng.randint(2, 10)
                d = c * mult
                tokens.append(c + 100)

            expected = d + 200 if op == 'multiply' else d

            inp = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
            if inp.size(1) > self.model.config.n_positions:
                inp = inp[:, -self.model.config.n_positions:]

            with torch.no_grad():
                logits, _ = self.model(inp)
                pred = logits[0, -1].argmax().item()

            if pred == expected:
                correct += 1

        acc = correct / max(n_trials, 1)
        return {"word_analogy_acc": acc, "word_analogy_trials": n_trials}

    # ---- Task 5: String Reversal ----
    def eval_string_reversal(self, n_trials=50, n_shots=3) -> Dict:
        """
        Given a sequence, predict its reverse.
        Tests ability to learn a new structural rule from examples.
        Token ranges: inputs 6000-6030.
        """
        correct = 0
        for _ in range(n_trials):
            tokens = []
            for _ in range(n_shots):
                length = self.rng.randint(2, 4)
                seq = [6000 + self.rng.randint(1, 20) for _ in range(length)]
                rev = list(reversed(seq))
                tokens.extend(seq + rev)

            qlen = self.rng.randint(2, 4)
            qseq = [6000 + self.rng.randint(1, 20) for _ in range(qlen)]
            qrev = list(reversed(qseq))
            qinp = qseq + [32750]  # marker token

            inp = torch.tensor(tokens + qinp, dtype=torch.long, device=self.device).unsqueeze(0)
            if inp.size(1) > self.model.config.n_positions:
                inp = inp[:, -self.model.config.n_positions:]

            with torch.no_grad():
                logits, _ = self.model(inp)
                # Check all reversal tokens
                pred_all_correct = True
                for i in range(qlen):
                    pred = logits[0, -(qlen - i)].argmax().item()
                    if pred != qrev[i]:
                        pred_all_correct = False
                        break

            if pred_all_correct:
                correct += 1

        acc = correct / max(n_trials, 1)
        return {"string_reversal_acc": acc, "string_reversal_trials": n_trials}

    # ---- Run all tasks ----
    def evaluate_all(self, n_trials=50) -> Dict:
        """Run all ICL evaluation tasks and aggregate results."""
        print("  Running ICL evaluation...")
        self.results = {}

        tasks = [
            ("Pattern Copy", self.eval_pattern_copy),
            ("Linear Regression", self.eval_linear_regression),
            ("Few-shot Classification", self.eval_few_shot_classification),
            ("Word Analogy", self.eval_word_analogy),
            ("String Reversal", self.eval_string_reversal),
        ]

        for name, task_fn in tasks:
            print(f"    {name}...", end=" ", flush=True)
            try:
                result = task_fn(n_trials=n_trials)
                self.results.update(result)
                acc_key = [k for k in result if k.endswith('_acc')][0]
                print(f"{result[acc_key]*100:.1f}%")
            except Exception as e:
                print(f"ERROR: {e}")
                self.results[name.lower().replace(" ", "_") + "_acc"] = 0.0

        # Compute mean ICL score
        acc_keys = [k for k in self.results if k.endswith('_acc')]
        if acc_keys:
            self.results["icl_mean_score"] = np.mean([self.results[k] for k in acc_keys])
            self.results["icl_median_score"] = np.median([self.results[k] for k in acc_keys])

        return self.results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_model(model_path: str, config_preset: str = "100M", device="cuda"):
    """Load a trained model from checkpoint."""
    # Model config matching presets
    PRESETS = {
        "50M":  {"n_embd": 288, "n_layer": 6,  "n_head": 6,  "n_kv_head": 2, "n_inner": 1152},
        "100M": {"n_embd": 512, "n_layer": 8,  "n_head": 8,  "n_kv_head": 2, "n_inner": 2048},
        "200M": {"n_embd": 768, "n_layer": 12, "n_head": 12, "n_kv_head": 3, "n_inner": 3072},
        "400M": {"n_embd": 1024,"n_layer": 16, "n_head": 16, "n_kv_head": 4, "n_inner": 4096},
    }
    p = PRESETS.get(config_preset, PRESETS["100M"])
    config = GPTConfig(
        vocab_size=32768, n_positions=2048,
        n_embd=p["n_embd"], n_layer=p["n_layer"],
        n_head=p["n_head"], n_kv_head=p["n_kv_head"],
        n_inner=p["n_inner"],
    )
    model = GPT(config).to(device)

    # Load weights
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    elif isinstance(state, dict) and 'module' in state:
        state = state['module']

    # Handle wrapped keys
    if any(k.startswith('_orig_mod.') for k in state.keys()):
        state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}

    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def compare_models(model_dir: str, config_preset: str = "100M", device="cuda"):
    """Compare multiple checkpoints in a directory."""
    import glob
    models = sorted(glob.glob(os.path.join(model_dir, "*.pt")))
    if not models:
        print(f"  No .pt files found in {model_dir}")
        return

    from icl_data import BestFitICLLoader
    import pickle
    tokenizer_path = os.path.expanduser("~/.cache/nanochat/tokenizer/tokenizer.pkl")
    with open(tokenizer_path, 'rb') as f:
        enc = pickle.load(f)

    print(f"\n  {'Checkpoint':<40} {'Params':>8} {'ICL Mean':>10}")
    print(f"  {'-'*58}")
    for mp in models:
        model = load_model(mp, config_preset, device)
        params = sum(p.numel() for p in model.parameters())
        benchmark = ICLBenchmark(model, enc, device)
        results = benchmark.evaluate_all(n_trials=50)
        icl_mean = results.get("icl_mean_score", 0)
        print(f"  {os.path.basename(mp):<40} {params/1e6:>7.1f}M {icl_mean*100:>9.1f}%")


def main():
    parser = argparse.ArgumentParser(description="ICL Evaluation Suite")
    parser.add_argument("--model", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--model-dir", type=str, default=None, help="Dir with checkpoints")
    parser.add_argument("--preset", type=str, default="100M",
                        choices=["50M", "100M", "200M", "400M"])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--compare", action="store_true",
                        help="Compare all models in directory")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Tokenizer
    tokenizer_path = os.path.expanduser("~/.cache/nanochat/tokenizer/tokenizer.pkl")
    if not os.path.exists(tokenizer_path):
        print(f"Tokenizer not found at {tokenizer_path}")
        print("Run nanochat setup first or specify custom tokenizer")
        return
    import pickle
    with open(tokenizer_path, 'rb') as f:
        enc = pickle.load(f)

    if args.compare and args.model_dir:
        compare_models(args.model_dir, args.preset, device)
        return

    if args.model:
        print(f"Loading model from {args.model}...")
        model = load_model(args.model, args.preset, device)
        params = sum(p.numel() for p in model.parameters())
        print(f"Model: {params/1e6:.1f}M parameters")

        benchmark = ICLBenchmark(model, enc, device)
        results = benchmark.evaluate_all(n_trials=args.trials)

        print(f"\n  === ICL EVALUATION RESULTS ===")
        acc_keys = sorted([k for k in results if k.endswith('_acc')])
        for k in acc_keys:
            print(f"  {k:<35} {results[k]*100:>6.1f}%")
        print(f"  {'icl_mean_score':<35} {results.get('icl_mean_score', 0)*100:>6.1f}%")
        print(f"  {'icl_median_score':<35} {results.get('icl_median_score', 0)*100:>6.1f}%")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n  Results saved to {args.output}")

        # Interpretation
        mean = results.get("icl_mean_score", 0)
        if mean < 0.15:
            print("\n  Interpretation: No significant ICL (near chance)")
        elif mean < 0.3:
            print("\n  Interpretation: Weak ICL emerging")
        elif mean < 0.5:
            print("\n  Interpretation: Moderate ICL ability")
        elif mean < 0.7:
            print("\n  Interpretation: Strong ICL ability")
        else:
            print("\n  Interpretation: Very strong ICL — publishable!")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
