"""
TinyCoder — Synthetic Python Code Generator
=============================================
Generates diverse Python code snippets for training a 50M code model.
Covers: functions, classes, control flow, stdlib usage, docstrings, tests.
"""
import os, sys, json, random, textwrap, ast
from typing import List, Tuple

random.seed(42)

# ---------------------------------------------------------------------------
# Python code templates
# ---------------------------------------------------------------------------

class CodeSnippet:
    """A generated Python code snippet with metadata."""
    def __init__(self, code: str, category: str, complexity: int, 
                 docstring: str = "", test_code: str = ""):
        self.code = code
        self.category = category
        self.complexity = complexity  # 1-5
        self.docstring = docstring
        self.test_code = test_code

class CodeGenerator:
    """Generates synthetic Python code examples for training."""

    def __init__(self):
        self.rng = random.Random(42)
        self.categories = [
            self._gen_function, self._gen_class, self._gen_control_flow,
            self._gen_stdlib, self._gen_algo, self._gen_file_io,
            self._gen_string_ops, self._gen_math_ops, self._gen_list_ops,
            self._gen_dict_ops, self._gen_error_handling, self._gen_fim_example,
        ]
        # Variable name pools — much bigger diversity
        self.nouns = ["data", "items", "values", "result", "output", "count",
                      "index", "key", "value", "total", "sum", "avg", "max_val",
                      "min_val", "first", "last", "current", "prev", "next",
                      "temp", "acc", "buf", "tmp", "res", "lst", "dct", "num",
                      "arr", "elems", "seq", "collection", "params", "args",
                      "inp", "out", "src", "dst", "cfg", "val", "calc"]
        self.verbs = ["process", "compute", "calculate", "find", "get", "set",
                      "update", "merge", "split", "filter", "map", "reduce",
                      "sort", "search", "validate", "format", "parse", "convert",
                      "generate", "extract", "transform", "load", "save", "run",
                      "build", "create", "handle", "check", "test", "apply"]
        self.adjs = ["sorted", "unique", "merged", "filtered", "nested",
                     "flattened", "grouped", "chunked", "padded", "capped",
                     "active", "pending", "complete", "empty", "full"]
        self.letters = list("abcdefghijklmnopqrstuvwxyz")

    def _random_name(self, prefix=""):
        name = self.rng.choice(self.nouns)
        # 30% chance: use a single-letter name instead
        if self.rng.random() < 0.3:
            name = self.rng.choice(self.letters)
        return prefix + name

    def _random_func_name(self):
        return f"{self.rng.choice(self.verbs)}_{self.rng.choice(self.nouns)}"

    # ---- Function generation ----
    def _gen_function(self) -> CodeSnippet:
        patterns = [
            self._simple_math_func,
            self._string_transform_func,
            self._list_process_func,
            self._filter_func,
            self._accumulator_func,
            self._multi_param_func,
            self._typed_func,
            self._docstring_func,
        ]
        return self.rng.choice(patterns)()

    def _simple_math_func(self) -> CodeSnippet:
        a = self._random_name("a_")
        b = self._random_name("b_")
        ops = [("+", "sum"), ("*", "product"), ("-", "difference"), ("max", "maximum")]
        op, op_name = self.rng.choice(ops)
        func_name = f"compute_{op_name}"
        if op == "max":
            code = f"def {func_name}({a}, {b}):\n    return max({a}, {b})"
            doc = f"Return the {op_name} of {a} and {b}."
        else:
            code = f"def {func_name}({a}, {b}):\n    return {a} {op} {b}"
            doc = f"Return the {op_name} of {a} and {b}."
        test = f"assert {func_name}(3, 5) == {3+5 if op=='+' else 3*5 if op=='*' else 5-3 if op=='-' else 5}"
        return CodeSnippet(code, "function", 1, doc, test)

    def _string_transform_func(self) -> CodeSnippet:
        s = self._random_name("s_")
        func_name = f"{self.rng.choice(self.verbs)}_{self.rng.choice(self.adjs)}"
        tasks = [
            (f"def {func_name}({s}):\n    return {s}.strip().lower()", "strip and lowercase a string"),
            (f"def {func_name}({s}):\n    return {s}.replace(' ', '_')", "replace spaces with underscores"),
            (f"def {func_name}({s}):\n    words = {s}.split()\n    return ' '.join(w.capitalize() for w in words)", "title-case each word"),
            (f"def {func_name}({s}):\n    return len({s})", "return string length"),
            (f"def {func_name}({s}):\n    vowels = 'aeiou'\n    return sum(1 for c in {s}.lower() if c in vowels)", "count vowels"),
        ]
        code, doc = self.rng.choice(tasks)
        return CodeSnippet(code, "function", 1, doc)

    def _list_process_func(self) -> CodeSnippet:
        lst = self._random_name("lst_")
        func_name = self._random_func_name()
        tasks = [
            (f"def {func_name}({lst}):\n    return [x * 2 for x in {lst}]", "double each element"),
            (f"def {func_name}({lst}):\n    return [x for x in {lst} if x > 0]", "filter positive numbers"),
            (f"def {func_name}({lst}):\n    return list(set({lst}))", "deduplicate a list"),
            (f"def {func_name}({lst}):\n    return sorted({lst}, reverse=True)", "sort in descending order"),
            (f"def {func_name}({lst}):\n    return sum({lst}) / len({lst}) if {lst} else 0", "compute average"),
        ]
        code, doc = self.rng.choice(tasks)
        return CodeSnippet(code, "function", 1, doc)

    def _filter_func(self) -> CodeSnippet:
        lst = self._random_name("lst_")
        func_name = self._random_func_name()
        thresh = self.rng.randint(5, 20)
        code = f"def {func_name}({lst}, threshold={thresh}):\n    return [x for x in {lst} if x > threshold]"
        doc = f"Filter values above {thresh}."
        test = f"assert {func_name}([1, 10, 3, {thresh+5}], {thresh}) == [{thresh+5}]"
        return CodeSnippet(code, "function", 2, doc, test)

    def _accumulator_func(self) -> CodeSnippet:
        lst = self._random_name("lst_")
        func_name = self._random_func_name()
        code = f"def {func_name}({lst}):\n    total = 0\n    for x in {lst}:\n        total += x\n    return total"
        doc = "Accumulate all values."
        test = f"assert {func_name}([1, 2, 3, 4]) == 10"
        return CodeSnippet(code, "function", 2, doc, test)

    def _multi_param_func(self) -> CodeSnippet:
        a = self._random_name()
        b = self._random_name()
        c = self._random_name()
        func_name = self._random_func_name()
        templates = [
            f"def {func_name}({a}, {b}, {c}):\n    return ({a} + {b}) * {c}",
            f"def {func_name}({a}, {b}, {c}=1):\n    return {a} * {b} + {c}",
            f"def {func_name}({a}, {b}, *{c}):\n    return [{a}] + list({c}) + [{b}]",
            f"def {func_name}(*args, **kwargs):\n    return {{'args': args, 'kwargs': kwargs}}",
        ]
        return CodeSnippet(self.rng.choice(templates), "function", 2)

    def _typed_func(self) -> CodeSnippet:
        func_name = self._random_func_name()
        templates = [
            f"def {func_name}(x: int) -> bool:\n    return x > 0",
            f"def {func_name}(items: list) -> int:\n    return len(items)",
            f"def {func_name}(name: str, age: int) -> dict:\n    return {{'name': name, 'age': age}}",
            f"def {func_name}(n: int) -> list:\n    return list(range(n))",
        ]
        return CodeSnippet(self.rng.choice(templates), "function", 1)

    def _docstring_func(self) -> CodeSnippet:
        func_name = self._random_func_name()
        x = self._random_name()
        templates = [
            (f"def {func_name}({x}):\n    \"\"\"Process {x} and return result.\"\"\"\n    return {x}", "docstring function"),
            (f"def {func_name}({x}):\n    \"\"\"\n    Compute something useful from {x}.\n    \n    Args:\n        {x}: Input value\n    \n    Returns:\n        Processed result\n    \"\"\"\n    return {x}", "docstring function"),
            (f"def {func_name}(a, b):\n    \"\"\"Add two numbers together.\"\"\"\n    return a + b", "docstring function"),
        ]
        code, doc = self.rng.choice(templates)
        return CodeSnippet(code, "function", 1, doc)

    # ---- Class generation ----
    def _gen_class(self) -> CodeSnippet:
        class_name = f"{self.rng.choice(self.nouns).capitalize()}{self.rng.choice(['Handler', 'Manager', 'Processor', 'Helper', 'Builder', 'Parser', 'Reader', 'Writer'])}"
        attr = self._random_name("_")
        class_templates = [
            f"class {class_name}:\n    def __init__(self, {attr}=None):\n        self.{attr} = {attr}\n\n    def process(self, x):\n        return x * 2 if x else 0",
            f"class {class_name}:\n    def __init__(self, {attr}):\n        self.{attr} = {attr}\n\n    def get_{attr}(self):\n        return self.{attr}\n\n    def set_{attr}(self, val):\n        self.{attr} = val",
            f"class {class_name}:\n    def __init__(self, items):\n        self.items = list(items)\n\n    def add(self, item):\n        self.items.append(item)\n\n    def count(self):\n        return len(self.items)",
            f"class {class_name}:\n    def __init__(self, path):\n        self.path = path\n        self.data = {{}}\n\n    def load(self):\n        import json\n        with open(self.path) as f:\n            self.data = json.load(f)\n\n    def save(self):\n        import json\n        with open(self.path, 'w') as f:\n            json.dump(self.data, f, indent=2)",
            f"class {class_name}:\n    def __init__(self):\n        self.count = 0\n\n    def increment(self):\n        self.count += 1\n        return self.count\n\n    def reset(self):\n        self.count = 0",
        f"class {class_name}:\n    def __init__(self, value):\n        self._value = value\n\n    @property\n    def value(self):\n        return self._value\n\n    @value.setter\n    def value(self, v):\n        self._value = v",
        f"class {class_name}:\n    def __init__(self, n):\n        self.n = n\n\n    def __iter__(self):\n        self.i = 0\n        return self\n\n    def __next__(self):\n        if self.i >= self.n:\n            raise StopIteration\n        self.i += 1\n        return self.i",
        f"class {class_name}:\n    @staticmethod\n    def create(*, {attr}=None):\n        return {class_name}({attr})\n\n    def __init__(self, {attr}=None):\n        self.{attr} = {attr}",
        f"class {class_name}:\n    def __init__(self):\n        self.data = []\n\n    def add(self, item):\n        if item not in self.data:\n            self.data.append(item)\n\n    def __contains__(self, item):\n        return item in self.data",
        f"class {class_name}:\n    def __init__(self, items=None):\n        self.items = items or []\n\n    def __len__(self):\n        return len(self.items)\n\n    def __getitem__(self, i):\n        return self.items[i]",
        f"class {class_name}:\n    \"\"\"A simple {class_name.lower()} for demonstration purposes.\"\"\"\n    def __init__(self, {attr}=0):\n        self.{attr} = {attr}\n\n    def update(self, **kwargs):\n        for k, v in kwargs.items():\n            setattr(self, k, v)",
        f"class {class_name}:\n    def __init__(self, *, debug=False):\n        self.debug = debug\n\n    def log(self, msg):\n        if self.debug:\n            print(str(msg))",
        f"class {class_name}:\n    instances = 0\n\n    def __init__(self):\n        type(self).instances += 1\n\n    @classmethod\n    def count(cls):\n        return cls.instances",
    ]
        code = self.rng.choice(class_templates)
        doc = "A Python class with methods."
        return CodeSnippet(code, "class", 2, doc)

    # ---- Control flow ----
    def _gen_control_flow(self) -> CodeSnippet:
        x = self._random_name("x_")
        patterns = [
            f"def check_{x}({x}):\n    if {x} > 0:\n        return 'positive'\n    elif {x} < 0:\n        return 'negative'\n    else:\n        return 'zero'",
            f"def process_items({x}):\n    result = []\n    for i, item in enumerate({x}):\n        if i % 2 == 0:\n            result.append(item)\n    return result",
            f"def find_{x}({x}, target):\n    for i, val in enumerate({x}):\n        if val == target:\n            return i\n    return -1",
            f"def nested_loop({x}):\n    for i in range(len({x})):\n        for j in range(i + 1, len({x})):\n            if {x}[i] == {x}[j]:\n                return True\n    return False",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "control_flow", 2)

    # ---- Stdlib ----
    def _gen_stdlib(self) -> CodeSnippet:
        modules = {
            "json": ('import json\n\ndef save_json(data, path):\n    with open(path, "w") as f:\n        json.dump(data, f, indent=2)\n\ndef load_json(path):\n    with open(path, "r") as f:\n        return json.load(f)', "JSON serialization"),
            "math": ('import math\n\ndef circle_area(radius):\n    return math.pi * radius ** 2\n\ndef factorial(n):\n    return math.factorial(n)', "Math utilities"),
            "random": ('import random\n\ndef roll_dice(n=6):\n    return random.randint(1, n)\n\ndef shuffle(items):\n    random.shuffle(items)\n    return items', "Random utilities"),
            "datetime": ('from datetime import datetime, timedelta\n\ndef days_between(d1, d2):\n    fmt = "%Y-%m-%d"\n    a = datetime.strptime(d1, fmt)\n    b = datetime.strptime(d2, fmt)\n    return abs((b - a).days)', "Date utilities"),
            "os_path": ('import os\n\ndef get_file_ext(path):\n    _, ext = os.path.splitext(path)\n    return ext\n\ndef list_py_files(directory):\n    return [f for f in os.listdir(directory) if f.endswith(".py")]', "File system utilities"),
            "collections": ('from collections import Counter, defaultdict\n\ndef most_common(items, n=3):\n    return Counter(items).most_common(n)', "Collection utilities"),
        }
        mod = self.rng.choice(list(modules.keys()))
        code, doc = modules[mod]
        return CodeSnippet(code, "stdlib", 3, doc)

    # ---- Algorithmic ----
    def _gen_algo(self) -> CodeSnippet:
        patterns = [
            ("bubble sort", f"def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if arr[j] > arr[j + 1]:\n                arr[j], arr[j + 1] = arr[j + 1], arr[j]\n    return arr"),
            ("is palindrome", f"def is_palindrome(s):\n    s = s.lower().replace(' ', '')\n    return s == s[::-1]"),
            ("fibonacci", f"def fibonacci(n):\n    a, b = 0, 1\n    result = []\n    for _ in range(n):\n        result.append(a)\n        a, b = b, a + b\n    return result"),
            ("binary search", f"def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1"),
        ]
        name, code = self.rng.choice(patterns)
        return CodeSnippet(code, "algorithm", 3, f"Implementation of {name}.")

    # ---- File I/O ----
    def _gen_file_io(self) -> CodeSnippet:
        patterns = [
            f"def read_file(path):\n    with open(path, 'r') as f:\n        return f.read()",
            f"def write_file(path, content):\n    with open(path, 'w') as f:\n        f.write(content)",
            f"def read_lines(path):\n    with open(path, 'r') as f:\n        return [line.strip() for line in f if line.strip()]",
            f"def count_lines(path):\n    with open(path, 'r') as f:\n        return sum(1 for _ in f)",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "file_io", 1)

    # ---- String operations ----
    def _gen_string_ops(self) -> CodeSnippet:
        s = self._random_name("s_")
        patterns = [
            f"def reverse_{s}({s}):\n    return {s}[::-1]",
            f"def count_words({s}):\n    return len({s}.split())",
            f"def is_anagram({s}, t):\n    return sorted({s}) == sorted(t)",
            f"def remove_duplicates({s}):\n    return ''.join(dict.fromkeys({s}))",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "string_ops", 1)

    # ---- Math operations ----
    def _gen_math_ops(self) -> CodeSnippet:
        patterns = [
            f"def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
            f"def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
            f"def is_even(n):\n    return n % 2 == 0",
            f"def clamp(value, low, high):\n    return max(low, min(value, high))",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "math", 2)

    # ---- List operations ----
    def _gen_list_ops(self) -> CodeSnippet:
        lst = self._random_name("lst_")
        patterns = [
            f"def flatten({lst}):\n    return [item for sublist in {lst} for item in sublist]",
            f"def chunk({lst}, size):\n    return [{lst}[i:i + size] for i in range(0, len({lst}), size)]",
            f"def rotate({lst}, k):\n    k = k % len({lst})\n    return {lst}[-k:] + {lst}[:-k]",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "list_ops", 2)

    # ---- Dict operations ----
    def _gen_dict_ops(self) -> CodeSnippet:
        d = self._random_name("dct_")
        patterns = [
            f"def merge_dicts({d}1, {d}2):\n    result = {d}1.copy()\n    result.update({d}2)\n    return result",
            f"def invert_dict({d}):\n    return {{v: k for k, v in {d}.items()}}",
            f"def group_by_key(items):\n    result = {{}}\n    for item in items:\n        key = item.get('category')\n        if key not in result:\n            result[key] = []\n        result[key].append(item)\n    return result",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "dict_ops", 2)

    # ---- Error handling ----
    def _gen_error_handling(self) -> CodeSnippet:
        patterns = [
            f"def safe_divide(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None",
            f"def safe_int(value):\n    try:\n        return int(value)\n    except (ValueError, TypeError):\n        return 0",
            f"def read_file_safe(path):\n    try:\n        with open(path, 'r') as f:\n            return f.read()\n    except FileNotFoundError:\n        return ''",
        ]
        code = self.rng.choice(patterns)
        return CodeSnippet(code, "error_handling", 2)

    # ---- FIM (Fill-in-the-Middle) examples ----
    def _gen_fim_example(self) -> CodeSnippet:
        """Generate a code snippet with FIM markers for FIM training."""
        snippet = self.generate()
        code = snippet.code
        lines = code.split('\n')
        if len(lines) < 4:
            return self._gen_function()
        idx = self.rng.randint(1, len(lines) - 2)
        prefix = '\n'.join(lines[:idx])
        middle = '\n'.join(lines[idx:idx+1]) if idx + 1 < len(lines) else lines[idx]
        suffix = '\n'.join(lines[idx+1:]) if idx + 1 < len(lines) else ''
        
        fim_code = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}"
        return CodeSnippet(fim_code, "fim", 3)

    def generate(self, category=None) -> CodeSnippet:
        if category == 'fim':
            return self._gen_fim_example()
        gen = self.rng.choice(self.categories)
        return gen()

    def generate_batch(self, n: int) -> List[CodeSnippet]:
        return [self.generate() for _ in range(n)]

    def generate_dataset(self, n: int, output_path: str):
        """Generate a dataset and save to JSONL."""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        count = 0
        with open(output_path, 'w') as f:
            for i in range(n):
                snippet = self.generate()
                record = {
                    'code': snippet.code,
                    'category': snippet.category,
                    'complexity': snippet.complexity,
                    'docstring': snippet.docstring,
                    'test_code': snippet.test_code,
                }
                f.write(json.dumps(record) + '\n')
                count += 1
                if (i + 1) % 1000 == 0:
                    print(f"  Generated {i+1}/{n}")
        print(f"Saved {count} examples to {output_path}")
        return count


# ---- Python syntax validation ----
def check_syntax(code: str) -> bool:
    """Check if Python code has valid syntax."""
    try:
        # Remove FIM markers for syntax check
        clean = code.replace('<|fim_prefix|>', '').replace('<|fim_middle|>', '').replace('<|fim_suffix|>', '')
        ast.parse(clean)
        return True
    except SyntaxError:
        return False


if __name__ == '__main__':
    gen = CodeGenerator()
    print("Testing code generator...")
    for i in range(10):
        s = gen.generate()
        valid = check_syntax(s.code.replace('<|fim_prefix|>', '').replace('<|fim_middle|>', '').replace('<|fim_suffix|>', ''))
        print(f"  [{s.category:15s}] c={s.complexity} valid={valid}")
        if i < 3:
            print(f"    {s.code[:100]}")
    
    # Generate dataset
    gen.generate_dataset(500, 'data/train.jsonl')
    gen.generate_dataset(50, 'data/val.jsonl')
    print("\nTest dataset generated!")
