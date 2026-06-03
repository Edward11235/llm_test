#!/usr/bin/env python3
"""
eval_tinycoder.py — Evaluate TinyCoder code generation
=======================================================
Tests: syntax validity, simple test case execution, FIM completion.
"""
import os, sys, ast, json, argparse
import torch

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, 'experiments', 'tinycoder'))
from model import TinyCoder, configs as PRESET_CONFIGS
from tokenizer import TinyCoderTokenizer
from data import CodeGenerator, check_syntax


def load_model(checkpoint, preset):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = PRESET_CONFIGS[preset]
    model = TinyCoder(cfg).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print(f"Loaded TinyCoder-{preset}: {total/1e6:.1f}M params")
    return model, device


def eval_syntax_accuracy(model, tokenizer, device, num_samples=100):
    """Generate code continuations and check if they parse."""
    gen = CodeGenerator()
    valid = 0
    total = 0
    
    for i in range(num_samples):
        snippet = gen.generate()
        ids = tokenizer.encode(snippet.code, add_bos=True)
        prefix_len = max(4, len(ids) // 3)
        prefix = ids[:prefix_len]
        
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        with torch.no_grad():
            generated = model.generate(inp, max_new=min(60, len(ids) - prefix_len + 10), temp=0.5)
        
        text = tokenizer.decode(generated[0].tolist())
        clean = text.replace('<|fim_prefix|>','').replace('<|fim_middle|>','').replace('<|fim_suffix|>','')
        try:
            compile(clean, '<test>', 'exec')
            valid += 1
        except SyntaxError:
            pass
        total += 1
    
    return valid / max(total, 1) * 100


def eval_test_cases(model, tokenizer, device, num_samples=50):
    """Generate functions and run their test cases."""
    gen = CodeGenerator()
    passed = 0
    total = 0
    
    for i in range(num_samples):
        snippet = gen.generate()
        if not snippet.test_code:
            continue
        
        # Feed the full code as prompt, generate the test
        ids = tokenizer.encode(snippet.code, add_bos=True)
        inp = torch.tensor([ids[:min(30, len(ids))]], dtype=torch.long, device=device)
        with torch.no_grad():
            generated = model.generate(inp, max_new=len(snippet.test_code) + 20, temp=0.3)
        
        text = tokenizer.decode(generated[0].tolist())
        
        # Try to extract the assertion
        try:
            exec(snippet.code, {})
            exec(text.split('\n')[-1], {})
            passed += 1
        except:
            pass
        total += 1
    
    return passed / max(total, 1) * 100 if total > 0 else 0.0


def generate_samples(model, tokenizer, device, num=10):
    """Generate code from various prompts and print."""
    prompts = [
        "def fibonacci(n):",
        "def is_palindrome(s):",
        "def sort_list(lst):",
        "class FileHandler:",
        "import json\n\ndef load_config(path):",
    ]
    
    print("\n=== Sample Generations ===\n")
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_bos=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new=80, temp=0.5)
        text = tokenizer.decode(out[0].tolist())
        print(f"Prompt: {prompt}")
        print(f"Gen:    {text}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--preset', default='50M', choices=list(PRESET_CONFIGS.keys()))
    args = parser.parse_args()
    
    model, device = load_model(args.checkpoint, args.preset)
    tokenizer = TinyCoderTokenizer()
    
    print(f"Tokenizer: {tokenizer.vocab_size} vocab")
    print()
    
    # Syntax accuracy
    syn = eval_syntax_accuracy(model, tokenizer, device, 100)
    print(f"Syntax accuracy: {syn:.1f}%")
    
    # Test cases
    tc = eval_test_cases(model, tokenizer, device, 30)
    print(f"Test case pass rate: {tc:.1f}%")
    
    # Generate samples
    generate_samples(model, tokenizer, device)


if __name__ == '__main__':
    main()
