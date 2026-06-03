"""
LiquidTron — Multi-task Data Generator (Code + Conversation)
=============================================================
Generates synthetic training data combining:
1. Python code snippets (from tinycoder's generator)
2. Coding Q&A conversations (synthetic)
3. Simple instruction-following examples
"""
import os, sys, json, random

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, 'experiments', 'tinycoder'))
import importlib
code_gen_module = importlib.import_module('data')
CodeGenerator = code_gen_module.CodeGenerator

random.seed(42)


class MultiTaskGenerator:
    """Generates mixed code + conversation training data."""

    def __init__(self):
        self.code_gen = CodeGenerator()
        self.code_gen.rng = random.Random(42)
        
        # QA templates
        self.qa_pairs = [
            ("What is a list comprehension?", "A list comprehension is a concise way to create lists in Python. For example:\n\nsquares = [x**2 for x in range(10)]\n\nThis creates a list of squares from 0 to 81."),
            ("How do I read a file?", "You can read a file using the open() function:\n\nwith open('file.txt', 'r') as f:\n    content = f.read()\n\nThis is the recommended way as it automatically closes the file."),
            ("What is a decorator?", "A decorator is a function that takes another function and extends its behavior. Example:\n\ndef timer(func):\n    def wrapper(*args, **kwargs):\n        import time\n        start = time.time()\n        result = func(*args, **kwargs)\n        print(f'Time: {time.time()-start:.2f}s')\n        return result\n    return wrapper\n\n@timer\ndef slow_function():\n    import time\n    time.sleep(1)"),
            ("How do I handle exceptions?", "Use try/except blocks:\n\ntry:\n    result = risky_operation()\n    print(result)\nexcept ValueError as e:\n    print(f'Value error: {e}')\nexcept Exception as e:\n    print(f'Other error: {e}')\nelse:\n    print('No error occurred')\nfinally:\n    print('This always runs')"),
            ("What is a lambda function?", "A lambda is a small anonymous function. Example:\n\nadd = lambda x, y: x + y\nprint(add(3, 5))  # 8\n\nThey're commonly used with map, filter, and sorted."),
            ("How do I sort a dictionary by value?", "You can sort a dictionary by value using sorted() with a key:\n\nmy_dict = {'a': 3, 'b': 1, 'c': 2}\nsorted_dict = dict(sorted(my_dict.items(), key=lambda x: x[1]))\nprint(sorted_dict)  # {'b': 1, 'c': 2, 'a': 3}"),
            ("What's the difference between list and tuple?", "Lists are mutable (can be changed) while tuples are immutable (cannot be changed).\n\nmy_list = [1, 2, 3]  # list - can modify\nmy_tuple = (1, 2, 3)  # tuple - cannot modify\n\nLists use [] syntax, tuples use (). Tuples are faster and can be used as dictionary keys."),
            ("How do I use argparse?", "Argparse handles command-line arguments:\n\nimport argparse\n\nparser = argparse.ArgumentParser()\nparser.add_argument('--input', required=True, help='Input file')\nparser.add_argument('--verbose', action='store_true')\nargs = parser.parse_args()\n\nprint(f'Input: {args.input}')\nif args.verbose:\n    print('Verbose mode enabled')"),
            ("Explain list slicing", "List slicing extracts parts of a list:\n\nmy_list = [0, 1, 2, 3, 4, 5]\nprint(my_list[1:4])    # [1, 2, 3]\nprint(my_list[:3])     # [0, 1, 2]\nprint(my_list[::2])    # [0, 2, 4]\nprint(my_list[::-1])   # [5, 4, 3, 2, 1, 0] (reverse)"),
            ("How do I write a unit test?", "Using the unittest module:\n\nimport unittest\n\ndef add(a, b):\n    return a + b\n\nclass TestMath(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n        self.assertEqual(add(-1, 1), 0)\n\nif __name__ == '__main__':\n    unittest.main()"),
            ("What is __init__.py?", "The __init__.py file makes a directory a Python package. It can be empty or contain initialization code. In Python 3.3+, it's optional for namespace packages but still commonly used."),
            ("How do I use virtual environments?", "Create and use virtual environments:\n\npython -m venv myenv\nsource myenv/bin/activate  # Linux/Mac\n# or myenv\\Scripts\\activate  # Windows\npip install package_name\ndeactivate"),
        ]
        
        # Simple instruction examples
        self.instructions = [
            ("Write a function that checks if a number is even", "def is_even(n):\n    return n % 2 == 0"),
            ("Write a function that returns the maximum of three numbers", "def max_of_three(a, b, c):\n    return max(a, b, c)"),
            ("Write a function to count vowels in a string", "def count_vowels(s):\n    vowels = 'aeiou'\n    return sum(1 for c in s.lower() if c in vowels)"),
            ("Write a function to generate a random password", "import random\nimport string\n\ndef random_password(length=12):\n    chars = string.ascii_letters + string.digits\n    return ''.join(random.choice(chars) for _ in range(length))"),
            ("Write a function to flatten a nested list", "def flatten(lst):\n    return [item for sublist in lst for item in sublist]"),
            ("Write a function to find all duplicates in a list", "def find_duplicates(lst):\n    seen = set()\n    duplicates = set()\n    for item in lst:\n        if item in seen:\n            duplicates.add(item)\n        seen.add(item)\n    return list(duplicates)"),
        ]
        
    def generate_code(self):
        """Generate a code-only example."""
        return self.code_gen.generate()
    
    def generate_qa(self):
        """Generate a Q&A conversation pair."""
        question, answer = random.choice(self.qa_pairs)
        return f"Q: {question}\nA: {answer}"
    
    def generate_instruction(self):
        """Generate instruction + code response."""
        instruction, code = random.choice(self.instructions)
        return f"Instruction: {instruction}\nCode:\n{code}"
    
    def generate_batch(self, batch_size):
        """Generate a batch of mixed examples."""
        examples = []
        for _ in range(batch_size):
            r = random.random()
            if r < 0.5:
                ex = self.generate_code().code
            elif r < 0.8:
                ex = self.generate_qa()
            else:
                ex = self.generate_instruction()
            examples.append(ex)
        return examples


if __name__ == '__main__':
    gen = MultiTaskGenerator()
    print("=== Sample data ===")
    for i, ex in enumerate(gen.generate_batch(5)):
        print(f"\n--- Example {i+1} ---")
        print(ex[:200])
