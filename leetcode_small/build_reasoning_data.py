#!/usr/bin/env python3
"""build_reasoning_data.py — Add <think> reasoning traces to LeetCode solutions."""
import re, os, sys, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, NL_ID

DATA_DIR = '/home/edward/Desktop/python_dataset'
OUT_DIR = '/home/edward/桌面/llm_test/leetcode_small/data'
OUT_FILE = os.path.join(OUT_DIR, 'sequences_sft_reason.pkl')
os.makedirs(OUT_DIR, exist_ok=True)
tokenizer = LeetCodeTokenizer()
random.seed(42)

REASONING = {
    'two_sum': 'We need to find two numbers that add to target. Use a hash map to store each number\'s index. For each number, compute the complement (target - num). If complement exists in the map, return both indices.',
    'contains_duplicate': 'Check if any value appears at least twice. Use a set to track seen numbers. Iterate through array, if number already in set return True. Otherwise add to set.',
    'missing_number': 'Find the missing number from 0 to n. Use the formula n * (n + 1) / 2 - sum(nums) which gives the missing number in O(1) space.',
    'max_subarray': 'Use Kadane\'s algorithm. Keep current sum and max sum. For each number, update current sum as max(num, current_sum + num). Update max sum if current sum is larger.',
    'merge_sorted': 'Merge two sorted arrays using two pointers. Compare elements at both pointers, add the smaller one to result, advance that pointer. Append remaining elements from the non-exhausted array.',
    'remove_duplicates': 'Use two pointers - one slow pointer tracking unique elements, one fast pointer scanning. When nums[fast] != nums[slow], advance slow and copy nums[fast] to nums[slow].',
    'reverse_string': 'Use two pointers - one at start, one at end. Swap characters and move pointers inward until they meet. Simple O(n) in-place reversal.',
    'single_number': 'Use XOR operation. a XOR a = 0, a XOR 0 = a. XOR all numbers together - duplicates cancel out, leaving the single number.',
    'valid_palindrome': 'Use two pointers from both ends, skipping non-alphanumeric characters. Compare characters after lowercasing. If mismatch, return False.',
    'move_zeroes': 'Use two-pointer technique. One pointer tracks position to place next non-zero. Iterate through array; when non-zero found, swap with position pointer and advance both.',
    'plus_one': 'Add one to the number represented by digits array. Start from last digit, add one. If digit becomes 10, set to 0 and carry. If carry propagates through all digits, prepend 1.',
    'first_unique_char': 'Count character frequencies in first pass using hash map or array of size 26. In second pass, find first character with count 1 and return its index.',
    'valid_anagram': 'Use array of size 26 to count character frequencies. Increment for s, decrement for t. If all counts are zero, strings are anagrams.',
    'str_str': 'Use KMP algorithm or simple sliding window. For each position in haystack, check if needle matches. Return first match index or -1.',
    'length_of_last_word': 'Trim trailing spaces, then find last space. Return length of substring after last space. Simple string traversal from end.',
    'longest_common_prefix': 'Start with first string as prefix. Compare with each subsequent string, shortening prefix until it matches the start of each string.',
    'majority_element': 'Use Boyer-Moore voting algorithm. Keep candidate and count. For each number, if count is 0, set candidate to number. If number equals candidate, increment count, else decrement.',
    'intersection_of_two_arrays': 'Use sets to find common elements. Convert both arrays to sets, then compute intersection using set intersection operator.',
    'word_pattern': 'Use two hash maps - one mapping pattern chars to words, another mapping words to pattern chars. Ensure consistent bidirectional mapping.',
    'two_sum_sorted': 'Use two pointers - one at start, one at end. If sum is too large, move end left. If too small, move start right. When sum equals target, return both indices.',
    'is_subsequence': 'Use two pointers - one for s, one for t. Iterate through t, matching characters of s in order. If all s characters matched, return True.',
    'fizzbuzz': 'Iterate from 1 to n. If divisible by 15, add FizzBuzz. If by 3, add Fizz. If by 5, add Buzz. Otherwise add the number as string.',
    'power_of_three': 'Check if n is a power of three. Use loop: while n > 1 and n % 3 == 0, divide n by 3. Return n == 1.',
    'sqrt': 'Use binary search between 1 and x. While left <= right, check if mid*mid <= x < (mid+1)*(mid+1). Return floor sqrt.',
    'count_primes': 'Use Sieve of Eratosthenes. Create boolean array of size n, mark multiples of each prime starting from 2. Count remaining true entries.',
    'roman_to_int': 'Process string from left to right. Map each Roman character to its value. If current value < next value, subtract it, otherwise add it.',
    'climb_stairs': 'This is the Fibonacci sequence. Number of ways to reach step n = ways to step n-1 + ways to step n-2. Use DP with O(1) space.',
    'hamming_weight': 'Count 1 bits in binary representation. Use n & (n-1) to clear the lowest set bit in each iteration. Count iterations until n becomes 0.',
    'reverse_list': 'Reverse linked list iteratively. Maintain prev, curr, next pointers. Set curr.next = prev, advance all pointers.',
    'fibonacci': 'Use iterative DP. Start with a=0, b=1. For n iterations, compute next=a+b, shift a=b, b=next. Return a.',
    'factorial': 'Use iterative multiplication. Start result=1. For i in range(2, n+1): result *= i. Return result.',
    'is_prime_fn': 'Check divisibility up to sqrt(n). If n <= 1, return False. For i from 2 to sqrt(n), if n % i == 0, return False.',
    'gcd_fn': 'Use Euclidean algorithm. While b != 0: a, b = b, a % b. Return a. This computes greatest common divisor efficiently.',
    'is_palindrome_number': 'Reverse half of the number. Compare reversed half with remaining half. Handle negative numbers (False) and numbers ending with 0.',
}

def strip_class_solution(code):
    lines = code.split('\n')
    def_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('class '): continue
        if stripped.startswith('def '): def_line_idx = i; break
    if def_line_idx is None: return code
    def_line = lines[def_line_idx]
    def_indent = len(def_line) - len(def_line.lstrip())
    sig_lines = [def_line]
    body_start = None
    for k in range(def_line_idx + 1, len(lines)):
        line = lines[k]
        if not line.strip(): continue
        indent = len(line) - len(line.lstrip())
        if indent > def_indent: body_start = k; break
        else:
            if line.rstrip().endswith(')') or line.rstrip().endswith(':'):
                sig_lines.append(line); continue
            break
    sig_text = ' '.join(l.strip() for l in sig_lines)
    sig_text = re.sub(r'\s+', ' ', sig_text)
    body_lines = []
    if body_start is not None:
        for line in lines[body_start:]:
            if not line.strip(): body_lines.append(line); continue
            indent = len(line) - len(line.lstrip())
            if indent > def_indent:
                body_lines.append(line[4:] if line.startswith('    ') else line)
            else: break
    body = '\n'.join(body_lines).rstrip()
    m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', sig_text) or re.match(r'def\s+(\w+)\(([^)]*)\)', sig_text)
    if not m: return code
    func_name, params = m.group(1), m.group(2)
    snake_name = re.sub(r'([A-Z])', r'_\1', func_name).lower().lstrip('_')
    params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
    params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
    return f'def {snake_name}({params_clean}):\n{body}'

def normalize_fully(code):
    """Full normalization — function names too."""
    try:
        import ast
        tree = ast.parse(code)
    except SyntaxError: return code, []
    var_names, seen = [], {}
    reserved = {'False','None','True','and','as','assert','async','await','break',
        'class','continue','def','del','elif','else','except','finally','for',
        'from','global','if','import','in','is','lambda','nonlocal','not','or',
        'pass','raise','return','try','while','with','yield','self'}
    def register(name):
        if name not in seen and name not in reserved and not name.startswith('__') and not name.startswith('VAR_'):
            if name == 'self': return
            if name in dir(__builtins__): return
            seen[name] = len(var_names); var_names.append(name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name): register(node.id)
        elif isinstance(node, ast.arg): register(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            register(node.name)
            for a in node.args.args: register(a.arg)
    if not var_names: return code, []
    result = code
    for name in sorted(var_names, key=len, reverse=True):
        result = re.sub(r'\b' + re.escape(name) + r'\b', f'VAR_{seen[name]}', result)
    return result, var_names

# Load LeetCode
print('Loading LeetCode...')
sequences = []
with open(os.path.join(DATA_DIR, 'leetcode', 'data.jsonl')) as f:
    for line in f:
        ex = json.loads(line)
        code = ex.get('code', '')
        if not code or len(code) < 20 or 'def ' not in code: continue
        stripped = strip_class_solution(code)
        if re.search(r'\bself\.', stripped): continue
        if len(stripped) < 15: continue
        
        # Get snake_case name BEFORE normalization
        name_match = re.match(r'def\s+(\w+)\(', stripped)
        fn_name = name_match.group(1) if name_match else ''
        reasoning = ''
        for key, val in REASONING.items():
            if fn_name == key or fn_name.startswith(key):
                reasoning = val; break
            # Also try matching with common suffixes/prefixes stripped
            for suffix in ['_v2', '_v3', '_my', '_solution', '_fast', '_clean']:
                if fn_name == key + suffix:
                    reasoning = val; break
            if reasoning: break
        
        if not reasoning: continue  # skip unmatchable
        
        norm, _ = normalize_fully(stripped)
        lines = norm.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        full_text = sig + '\n<think>' + reasoning + '</think>\n' + body
        ids = tokenizer.encode(full_text)
        if len(ids) <= 1024 and len(ids) >= 10:
            sequences.append(ids)

print(f'  {len(sequences)} reasoning sequences')

# Augment
augmented = list(sequences)
for seq in sequences:
    for _ in range(3):
        ns = [BOS_ID]
        for tid in seq[1:-1]:
            if 79 <= tid < 179:
                ns.append(79 + ((tid - 79) + random.randint(1, 50)) % 100)
            else: ns.append(tid)
        ns.append(EOS_ID)
        if len(ns) <= 1024: augmented.append(ns)

with open(OUT_FILE, 'wb') as f:
    pickle.dump(augmented, f)

total_tokens = sum(len(s) for s in augmented)
print(f'\nSaved: {OUT_FILE}')
print(f'Total: {len(augmented)} sequences, {total_tokens:,} tokens')
for i in range(min(3, len(sequences))):
    dec = tokenizer.decode(sequences[i])
    print(f'\nSample {i}:')
    print(dec[:250])
