"""
Tokenizer setup - using GPT-2 tokenizer for simplicity
"""

import tiktoken
from transformers import GPT2Tokenizer
import os


def setup_tokenizer(save_path="tokenizer"):
    """
    Initialize and save GPT-2 tokenizer
    """
    # Use GPT-2 tokenizer (50,257 vocab)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Save for later use
    os.makedirs(save_path, exist_ok=True)
    tokenizer.save_pretrained(save_path)
    
    print(f"Tokenizer saved to {save_path}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Special tokens: PAD={tokenizer.pad_token_id}, EOS={tokenizer.eos_token_id}")
    
    return tokenizer


def load_tokenizer(path="tokenizer"):
    """
    Load saved tokenizer
    """
    return GPT2Tokenizer.from_pretrained(path)


if __name__ == "__main__":
    tokenizer = setup_tokenizer()
    
    # Test tokenization
    test_text = "Hello, world! This is a test."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    
    print(f"\nTest: '{test_text}'")
    print(f"Tokens: {tokens}")
    print(f"Decoded: '{decoded}'")