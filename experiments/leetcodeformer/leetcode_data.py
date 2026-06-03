"""
leetcode_data.py — Synthetic LeetCode Easy problem-solution data generator.

Generates training data in format:
  Problem: {description}
  Solution:
  ```python
  {code}
  ```

Each problem type has multiple variants (different names, values, wording)
to prevent surface-form memorization.
"""
import random

random.seed(42)

# ---------------------------------------------------------------------------
# Problem Templates
# ---------------------------------------------------------------------------

PROBLEM_TEMPLATES = [
    # ====== Arrays ======
    {
        "name": "two_sum",
        "desc_templates": [
            "Given an array of integers {nums} and an integer {target}, return indices of the two numbers that add up to {target}.",
            "Find two numbers in {nums} that sum to {target}. Return their indices.",
            "Given {nums} and target {target}, find indices of the two numbers that add up to {target}.",
            "Return indices of two elements in {nums} whose sum equals {target}.",
        ],
        "solution": """def two_sum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        comp = target - num
        if comp in seen:
            return [seen[comp], i]
        seen[num] = i
    return []""",
        "test": lambda: {"nums": random.sample(range(-20, 40), random.randint(4, 8)),
                         "target": random.randint(-5, 20)},
        "fn_name": "two_sum",
    },
    {
        "name": "contains_duplicate",
        "desc_templates": [
            "Given an array {nums}, return true if any value appears at least twice.",
            "Check if {nums} contains any duplicate elements.",
            "Return True if there are any duplicate values in {nums}.",
            "Does {nums} have any repeated numbers?",
        ],
        "solution": """def contains_duplicate(nums):
    seen = set()
    for n in nums:
        if n in seen:
            return True
        seen.add(n)
    return False""",
        "test": lambda: {"nums": random.sample(range(-10, 30), random.randint(4, 8))},
        "fn_name": "contains_duplicate",
    },
    {
        "name": "missing_number",
        "desc_templates": [
            "Given an array {nums} containing n distinct numbers from 0 to n, find the missing number.",
            "Find the missing number in {nums}. The array has numbers from 0 to n with one missing.",
            "Return the only number missing from the range 0 to n in {nums}.",
        ],
        "solution": """def missing_number(nums):
    n = len(nums)
    return n * (n + 1) // 2 - sum(nums)""",
        "test": lambda: {"nums": (lambda n: (lambda m: [x for x in range(n+1) if x != m][:n])(random.randint(0, n)))(random.randint(3, 8))},
        "fn_name": "missing_number",
    },
    {
        "name": "max_subarray",
        "desc_templates": [
            "Given an array {nums}, find the contiguous subarray with the largest sum. Return the sum.",
            "Find the maximum subarray sum in {nums} (Kadane's algorithm).",
            "Return the largest possible sum of a contiguous subarray within {nums}.",
        ],
        "solution": """def max_subarray(nums):
    max_sum = nums[0]
    cur_sum = nums[0]
    for n in nums[1:]:
        cur_sum = max(n, cur_sum + n)
        max_sum = max(max_sum, cur_sum)
    return max_sum""",
        "test": lambda: {"nums": [random.randint(-10, 20) for _ in range(random.randint(3, 8))]},
        "fn_name": "max_subarray",
    },
    {
        "name": "merge_sorted",
        "desc_templates": [
            "Merge two sorted arrays {a} and {b} into one sorted array.",
            "Given two sorted lists {a} and {b}, return a merged sorted list.",
            "Combine sorted arrays {a} and {b} into a single sorted array.",
        ],
        "solution": """def merge_sorted(a, b):
    i = j = 0
    res = []
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            res.append(a[i])
            i += 1
        else:
            res.append(b[j])
            j += 1
    res.extend(a[i:])
    res.extend(b[j:])
    return res""",
        "test": lambda: {"a": sorted(random.sample(range(-10, 30), random.randint(2, 5))),
                         "b": sorted(random.sample(range(-10, 30), random.randint(2, 5)))},
        "fn_name": "merge_sorted",
    },
    {
        "name": "remove_duplicates",
        "desc_templates": [
            "Remove duplicates from sorted array {nums} and return the new length.",
            "Given a sorted array {nums}, remove duplicates in-place and return the count of unique elements.",
            "Return the number of unique elements in sorted array {nums}.",
        ],
        "solution": """def remove_duplicates(nums):
    if not nums:
        return 0
    i = 0
    for j in range(1, len(nums)):
        if nums[j] != nums[i]:
            i += 1
            nums[i] = nums[j]
    return i + 1""",
        "test": lambda: {"nums": sorted([random.randint(0, 5) for _ in range(random.randint(4, 8))])},
        "fn_name": "remove_duplicates",
    },
    {
        "name": "plus_one",
        "desc_templates": [
            "Given an array {digits} representing a large integer, add one and return the result as an array.",
            "Increment the large integer represented by array {digits} by one.",
            "Add one to the number represented by digits in {digits}.",
        ],
        "solution": """def plus_one(digits):
    for i in range(len(digits) - 1, -1, -1):
        if digits[i] < 9:
            digits[i] += 1
            return digits
        digits[i] = 0
    return [1] + digits""",
        "test": lambda: {"digits": [random.randint(0, 9) for _ in range(random.randint(2, 6))]},
        "fn_name": "plus_one",
    },
    {
        "name": "single_number",
        "desc_templates": [
            "In array {nums}, every element appears twice except one. Find that single one.",
            "Find the element in {nums} that appears only once. All others appear twice.",
            "Return the unique element in {nums} where every other element is repeated.",
        ],
        "solution": """def single_number(nums):
    res = 0
    for n in nums:
        res ^= n
    return res""",
        "test": lambda: {"nums": (lambda x: [x] + [random.randint(1, 20) for _ in range(random.randint(3, 6))] * 2)(random.randint(1, 30))},
        "fn_name": "single_number",
    },
    {
        "name": "move_zeroes",
        "desc_templates": [
            "Move all zeroes in {nums} to the end while maintaining relative order of non-zero elements.",
            "Shift all zeros in {nums} to the right without changing the order of other numbers.",
            "Rearrange {nums} so all zeros are at the end, preserving non-zero order.",
        ],
        "solution": """def move_zeroes(nums):
    pos = 0
    for i in range(len(nums)):
        if nums[i] != 0:
            nums[pos], nums[i] = nums[i], nums[pos]
            pos += 1
    return nums""",
        "test": lambda: {"nums": [random.choice([0, random.randint(1, 15)]) for _ in range(random.randint(4, 8))]},
        "fn_name": "move_zeroes",
    },

    # ====== Strings ======
    {
        "name": "reverse_string",
        "desc_templates": [
            "Reverse the string {s} and return it.",
            "Given a string {s}, return it reversed.",
            "Write a function that reverses string {s}.",
        ],
        "solution": """def reverse_string(s):
    return s[::-1]""",
        "test": lambda: {"s": random.choice(["hello", "Python", "racecar", "leetcode", "world", "algorithm", "data", "code", "abc", "xyz"])},
        "fn_name": "reverse_string",
    },
    {
        "name": "valid_palindrome",
        "desc_templates": [
            "Check if {s} is a palindrome, considering only alphanumeric chars and ignoring case.",
            "Return True if {s} reads the same forwards and backwards (ignoring case and non-alphanumeric).",
            "Is {s} a valid palindrome? Ignore spaces, punctuation, and case.",
        ],
        "solution": """def is_palindrome(s):
    i, j = 0, len(s) - 1
    while i < j:
        while i < j and not s[i].isalnum():
            i += 1
        while i < j and not s[j].isalnum():
            j -= 1
        if s[i].lower() != s[j].lower():
            return False
        i += 1
        j -= 1
    return True""",
        "test": lambda: {"s": random.choice(["race a car", "A man, a plan, a canal: Panama", "hello", "Was it a car or a cat I saw?", "No lemon, no melon", "abcba", "abca"])},
        "fn_name": "is_palindrome",
    },
    {
        "name": "first_unique_char",
        "desc_templates": [
            "Find the first non-repeating character in {s} and return its index. Return -1 if none.",
            "Return index of first unique character in {s}, or -1 if all repeat.",
            "Given {s}, find the first character that doesn't repeat. Return its position.",
        ],
        "solution": """def first_unique_char(s):
    count = {}
    for c in s:
        count[c] = count.get(c, 0) + 1
    for i, c in enumerate(s):
        if count[c] == 1:
            return i
    return -1""",
        "test": lambda: {"s": random.choice(["leetcode", "loveleetcode", "aabb", "character", "unique", "aadadaad", "codeforces", "abcabc", "ddd"])},
        "fn_name": "first_unique_char",
    },
    {
        "name": "valid_anagram",
        "desc_templates": [
            "Check if {s} and {t} are anagrams of each other.",
            "Return True if {s} is an anagram of {t}.",
            "Are strings {s} and {t} anagrams (same letters, different order)?",
        ],
        "solution": """def is_anagram(s, t):
    if len(s) != len(t):
        return False
    counts = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    for c in t:
        if c not in counts or counts[c] == 0:
            return False
        counts[c] -= 1
    return True""",
        "test": lambda: random.choice([
            {"s": "anagram", "t": "nagaram"},
            {"s": "rat", "t": "car"},
            {"s": "listen", "t": "silent"},
            {"s": "hello", "t": "olleh"},
            {"s": "abc", "t": "cba"},
            {"s": "test", "t": "sett"},
        ]),
        "fn_name": "is_anagram",
    },
    {
        "name": "str_str",
        "desc_templates": [
            "Return the index of first occurrence of {needle} in {haystack}, or -1 if not found.",
            "Find where {needle} first appears in {haystack}. Return -1 if absent.",
            "Given {haystack} and {needle}, return the starting index of {needle} in {haystack}.",
        ],
        "solution": """def str_str(haystack, needle):
    if not needle:
        return 0
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i+len(needle)] == needle:
            return i
    return -1""",
        "test": lambda: random.choice([
            {"haystack": "sadbutsad", "needle": "sad"},
            {"haystack": "leetcode", "needle": "leeto"},
            {"haystack": "hello", "needle": "ll"},
            {"haystack": "abcdef", "needle": "cde"},
            {"haystack": "aaaaa", "needle": "bba"},
        ]),
        "fn_name": "str_str",
    },
    {
        "name": "length_of_last_word",
        "desc_templates": [
            "Return the length of the last word in string {s}.",
            "Given {s} consisting of words and spaces, find the length of the last word.",
            "How long is the last word in {s}?",
        ],
        "solution": """def length_of_last_word(s):
    return len(s.strip().split()[-1])""",
        "test": lambda: {"s": random.choice(["Hello World", "   fly me   to   the moon  ", "luffy is still joyboy", "Python programming", "a ", "", "day"])},
        "fn_name": "length_of_last_word",
    },
    {
        "name": "longest_common_prefix",
        "desc_templates": [
            "Find the longest common prefix among strings {strs}.",
            "Return the longest string that is a prefix of all strings in {strs}.",
            "Given array {strs}, find the common prefix shared by all strings.",
        ],
        "solution": """def longest_common_prefix(strs):
    if not strs:
        return ""
    prefix = strs[0]
    for s in strs[1:]:
        while not s.startswith(prefix):
            prefix = prefix[:-1]
            if not prefix:
                return ""
    return prefix""",
        "test": lambda: {"strs": random.choice([
            ["flower", "flow", "flight"],
            ["dog", "racecar", "car"],
            ["python", "pyramid", "py"],
            ["common", "comedy", "comet"],
            ["a"],
            ["", "b"],
        ])},
        "fn_name": "longest_common_prefix",
    },

    # ====== Hash Maps ======
    {
        "name": "majority_element",
        "desc_templates": [
            "Find the element that appears more than n/2 times in array {nums}.",
            "Return the majority element in {nums} (appears more than half the time).",
            "The majority element in {nums} appears more than n/2 times. Find it.",
        ],
        "solution": """def majority_element(nums):
    count = 0
    candidate = None
    for n in nums:
        if count == 0:
            candidate = n
        count += 1 if n == candidate else -1
    return candidate""",
        "test": lambda: {"nums": (lambda m: [m] * (random.randint(3, 6)) + [random.randint(0, 20) for _ in range(random.randint(1, 4))])(random.randint(1, 15))},
        "fn_name": "majority_element",
    },
    {
        "name": "intersection_of_two_arrays",
        "desc_templates": [
            "Return the intersection of arrays {a} and {b} (unique elements appearing in both).",
            "Find elements that appear in both {a} and {b}. Return unique ones.",
            "Given {a} and {b}, return their intersection (elements in both).",
        ],
        "solution": """def intersection(a, b):
    return list(set(a) & set(b))""",
        "test": lambda: {"a": random.sample(range(0, 20), random.randint(4, 7)),
                         "b": random.sample(range(0, 20), random.randint(4, 7))},
        "fn_name": "intersection",
    },
    {
        "name": "word_pattern",
        "desc_templates": [
            "Check if {pattern} follows the same pattern in string {s}. Each letter maps to a unique word.",
            "Does {pattern} match the pattern of words in {s}? Bijection between letters and words.",
            "Return True if {pattern} and words in {s} follow the same pattern.",
        ],
        "solution": """def word_pattern(pattern, s):
    words = s.split()
    if len(pattern) != len(words):
        return False
    p2w, w2p = {}, {}
    for p, w in zip(pattern, words):
        if p in p2w:
            if p2w[p] != w:
                return False
        else:
            if w in w2p:
                return False
            p2w[p] = w
            w2p[w] = p
    return True""",
        "test": lambda: random.choice([
            {"pattern": "abba", "s": "dog cat cat dog"},
            {"pattern": "abba", "s": "dog cat cat fish"},
            {"pattern": "aaaa", "s": "dog cat cat dog"},
            {"pattern": "abc", "s": "one two three"},
            {"pattern": "abb", "s": "car bike bike"},
        ]),
        "fn_name": "word_pattern",
    },

    # ====== Two Pointers ======
    {
        "name": "two_sum_sorted",
        "desc_templates": [
            "Given sorted array {nums} and target {target}, return indices (1-indexed) of two numbers that sum to target.",
            "In sorted array {nums}, find two numbers that add up to {target}. Return their 1-based indices.",
            "Find pair in sorted {nums} that sums to {target}. Return indices (starting from 1).",
        ],
        "solution": """def two_sum_sorted(nums, target):
    i, j = 0, len(nums) - 1
    while i < j:
        s = nums[i] + nums[j]
        if s == target:
            return [i + 1, j + 1]
        elif s < target:
            i += 1
        else:
            j -= 1
    return []""",
        "test": lambda: {"nums": sorted(random.sample(range(-10, 30), random.randint(4, 8))),
                         "target": random.randint(0, 20)},
        "fn_name": "two_sum_sorted",
    },
    {
        "name": "is_subsequence",
        "desc_templates": [
            "Check if {s} is a subsequence of {t}.",
            "Return True if {s} can be derived from {t} by deleting some characters without reordering.",
            "Is {s} a subsequence of {t}? (Characters appear in order in {t})",
        ],
        "solution": """def is_subsequence(s, t):
    i = j = 0
    while i < len(s) and j < len(t):
        if s[i] == t[j]:
            i += 1
        j += 1
    return i == len(s)""",
        "test": lambda: random.choice([
            {"s": "abc", "t": "ahbgdc"},
            {"s": "axc", "t": "ahbgdc"},
            {"s": "", "t": "anything"},
            {"s": "hello", "t": "hxexlxlxo"},
            {"s": "code", "t": "cookiedeck"},
        ]),
        "fn_name": "is_subsequence",
    },

    # ====== Math ======
    {
        "name": "fizzbuzz",
        "desc_templates": [
            "Return an array of strings from 1 to {n} where multiples of 3 are Fizz, 5 are Buzz, both are FizzBuzz.",
            "FizzBuzz for {n}: for 1 to {n}, return Fizz for multiples of 3, Buzz for 5, FizzBuzz for both.",
            "Generate FizzBuzz sequence up to {n}.",
        ],
        "solution": """def fizzbuzz(n):
    res = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            res.append("FizzBuzz")
        elif i % 3 == 0:
            res.append("Fizz")
        elif i % 5 == 0:
            res.append("Buzz")
        else:
            res.append(str(i))
    return res""",
        "test": lambda: {"n": random.randint(3, 15)},
        "fn_name": "fizzbuzz",
    },
    {
        "name": "power_of_three",
        "desc_templates": [
            "Check if {n} is a power of three.",
            "Return True if {n} can be written as 3^k for some integer k.",
            "Is {n} a power of three?",
        ],
        "solution": """def is_power_of_three(n):
    if n <= 0:
        return False
    while n % 3 == 0:
        n //= 3
    return n == 1""",
        "test": lambda: {"n": random.choice([1, 3, 9, 27, 81, 2, 4, 10, 15, 45, 243, 0, -3])},
        "fn_name": "is_power_of_three",
    },
    {
        "name": "sqrt",
        "desc_templates": [
            "Return the integer square root of {x} (floor of sqrt(x)).",
            "Compute sqrt({x}) rounded down to the nearest integer.",
            "Given {x}, find the largest integer n such that n*n <= {x}.",
        ],
        "solution": """def my_sqrt(x):
    if x < 2:
        return x
    lo, hi = 1, x // 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid * mid == x:
            return mid
        elif mid * mid < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi""",
        "test": lambda: {"x": random.randint(0, 100)},
        "fn_name": "my_sqrt",
    },
    {
        "name": "count_primes",
        "desc_templates": [
            "Count the number of prime numbers less than {n}.",
            "How many primes are there that are strictly less than {n}?",
            "Return the count of primes below {n}.",
        ],
        "solution": """def count_primes(n):
    if n < 2:
        return 0
    sieve = [True] * n
    sieve[0] = sieve[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n, i):
                sieve[j] = False
    return sum(sieve)""",
        "test": lambda: {"n": random.randint(2, 30)},
        "fn_name": "count_primes",
    },
    {
        "name": "roman_to_int",
        "desc_templates": [
            "Convert Roman numeral {s} to an integer.",
            "Given a Roman numeral {s}, return its integer value.",
            "Translate Roman numeral {s} into an integer.",
        ],
        "solution": """def roman_to_int(s):
    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    total = 0
    prev = 0
    for c in reversed(s):
        cur = vals[c]
        if cur < prev:
            total -= cur
        else:
            total += cur
        prev = cur
    return total""",
        "test": lambda: {"s": random.choice(["III", "IV", "IX", "LVIII", "MCMXCIV", "XII", "XIV", "CXX", "XL", "CDXLIV"])},
        "fn_name": "roman_to_int",
    },
    {
        "name": "climb_stairs",
        "desc_templates": [
            "You are climbing {n} stairs. Each step you can climb 1 or 2 steps. How many distinct ways to reach the top?",
            "Number of ways to climb {n} stairs taking 1 or 2 steps at a time.",
            "Distinct ways to climb a {n}-step staircase (1 or 2 steps per move).",
        ],
        "solution": """def climb_stairs(n):
    if n <= 2:
        return n
    a, b = 1, 2
    for _ in range(3, n + 1):
        a, b = b, a + b
    return b""",
        "test": lambda: {"n": random.randint(1, 15)},
        "fn_name": "climb_stairs",
    },
    {
        "name": "hamming_weight",
        "desc_templates": [
            "Return the number of 1 bits in the binary representation of {n}.",
            "Count the set bits (1s) in integer {n}.",
            "How many 1 bits does the number {n} have in binary?",
        ],
        "solution": """def hamming_weight(n):
    count = 0
    while n:
        count += n & 1
        n >>= 1
    return count""",
        "test": lambda: {"n": random.randint(0, 255)},
        "fn_name": "hamming_weight",
    },

    # ====== Linked List / Recursion ======
    {
        "name": "reverse_list",
        "desc_templates": [
            "Reverse a linked list given as array representation {lst}.",
            "Given list {lst}, return it reversed. (Simulating linked list reversal.)",
            "Reverse the order of elements in {lst}.",
        ],
        "solution": """def reverse_list(lst):
    prev = None
    for val in lst:
        node = val
        node.next = prev  # conceptual
        prev = node
    return lst[::-1]""",
        "test": lambda: {"lst": random.sample(range(0, 30), random.randint(3, 6))},
        "fn_name": "reverse_list",
    },

    # ====== Simple code patterns (from original training) ======
    {
        "name": "fibonacci",
        "desc_templates": [
            "Return the first {n} numbers of the Fibonacci sequence.",
            "Generate Fibonacci sequence up to {n} terms.",
            "Fibonacci series: first {n} numbers starting with 0, 1.",
        ],
        "solution": """def fibonacci(n):
    a, b = 0, 1
    res = []
    for _ in range(n):
        res.append(a)
        a, b = b, a + b
    return res""",
        "test": lambda: {"n": random.randint(1, 10)},
        "fn_name": "fibonacci",
    },
    {
        "name": "factorial",
        "desc_templates": [
            "Return the factorial of {n} (n!).",
            "Compute {n}! (n factorial).",
            "Factorial of {n}: product of 1*2*...*n.",
        ],
        "solution": """def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)""",
        "test": lambda: {"n": random.randint(1, 10)},
        "fn_name": "factorial",
    },
    {
        "name": "is_prime_fn",
        "desc_templates": [
            "Check if {n} is a prime number.",
            "Return True if {n} is prime.",
            "Is {n} a prime number?",
        ],
        "solution": """def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True""",
        "test": lambda: {"n": random.randint(1, 30)},
        "fn_name": "is_prime",
    },
    {
        "name": "gcd_fn",
        "desc_templates": [
            "Find the GCD of {a} and {b}.",
            "Greatest common divisor of {a} and {b}.",
            "Compute gcd({a}, {b}).",
        ],
        "solution": """def gcd(a, b):
    while b:
        a, b = b, a % b
    return a""",
        "test": lambda: {"a": random.randint(1, 50), "b": random.randint(1, 50)},
        "fn_name": "gcd",
    },
    {
        "name": "is_palindrome_number",
        "desc_templates": [
            "Check if integer {x} is a palindrome (reads same forwards and backwards).",
            "Return True if {x} is a palindrome number.",
            "Is {x} a palindrome? (e.g., 121 is, 123 is not)",
        ],
        "solution": """def is_palindrome_number(x):
    if x < 0:
        return False
    s = str(x)
    return s == s[::-1]""",
        "test": lambda: {"x": random.choice([121, -121, 10, 12321, 1221, 123, 0, 1, 1001])},
        "fn_name": "is_palindrome_number",
    },
]


# ---------------------------------------------------------------------------
# Variable name pools (for diversity)
# ---------------------------------------------------------------------------

VAR_NAMES = [
    # nums variants
    ["nums", "arr", "numbers", "lst", "data", "values", "array", "items", "seq", "xs"],
    # target variants
    ["target", "k", "goal", "sum_val", "total", "value", "key", "tgt"],
    # string variants
    ["s", "text", "string", "input_str", "str_val", "st", "word", "txt"],
    # index variants
    ["i", "idx", "index", "pos", "pointer", "ptr", "j", "k"],
]

def random_var(pool_idx):
    return random.choice(VAR_NAMES[pool_idx])


# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------

def format_problem(template, fn_name, params):
    """Fill in problem template with parameter values."""
    desc = random.choice(template["desc_templates"])
    # Replace variable references with formatted values
    for k, v in params.items():
        desc = desc.replace("{" + k + "}", str(v))
    return f"Problem: {desc}\nSolution:\n```python\n{template['solution']}\n```"

def generate_example(template, var_mutate=True):
    """Generate one training example from a template.
    
    Args:
        template: Problem template dict
        var_mutate: If True, randomly rename variables in the solution code
    
    Returns:
        (formatted_string, fn_name)
    """
    test_params = template["test"]()
    fn_name = template["fn_name"]
    solution = template["solution"]
    
    if var_mutate:
        # Randomly rename variables for diversity
        solution = _mutate_vars(solution, fn_name)
    
    desc = random.choice(template["desc_templates"])
    for k, v in test_params.items():
        desc = desc.replace("{" + k + "}", str(v))
    
    formatted = f"Problem: {desc}\nSolution:\n```python\n{solution}\n```"
    return formatted, fn_name

def _mutate_vars(code, fn_name):
    """Randomly rename variables in solution code to increase diversity.
    Uses word-boundary replacement to avoid corrupting keywords and function names."""
    # Don't mutate too often
    if random.random() < 0.4:
        return code
    
    import re
    
    # Variable name mapping (only for standalone identifiers, not substrings)
    var_map = {
        'nums': random.choice(['arr', 'numbers', 'lst', 'values', 'data', 'items']),
        'target': random.choice(['k', 'goal', 'sum_val', 'tgt']),
        'seen': random.choice(['seen', 'visited', 'cache', 'lookup', 'memo', 'hashmap']),
        'count': random.choice(['count', 'cnt', 'freq', 'occ']),
        'res': random.choice(['res', 'result', 'out', 'ans', 'output']),
    }
    
    # Only replace 'i' and 'j' if they appear as standalone identifiers (not part of other words)
    # and only in function bodies, not in 'def' line
    first_line, rest = code.split('\n', 1)
    for old, new in var_map.items():
        if random.random() < 0.5:
            rest = re.sub(r'\b' + old + r'\b', new, rest)
    
    code = first_line + '\n' + rest
    return code

def generate_dataset(templates=None, n_per_template=20, var_mutate=True):
    """Generate a full dataset of problem-solution pairs.
    
    Args:
        templates: List of templates (default: all)
        n_per_template: Number of examples per template
        var_mutate: Variable renaming for diversity
    
    Returns:
        [(formatted_string, fn_name), ...]
    """
    if templates is None:
        templates = PROBLEM_TEMPLATES
    
    dataset = []
    for template in templates:
        for _ in range(n_per_template):
            example, fn_name = generate_example(template, var_mutate)
            dataset.append((example, fn_name))
    
    random.shuffle(dataset)
    return dataset

def generate_split(train_templates=None, test_templates=None, n_per_template=30):
    """Generate train/test split.
    
    test_templates are held out for evaluation.
    """
    if train_templates is None:
        # Use all templates as train
        train_templates = PROBLEM_TEMPLATES
    if test_templates is None:
        # Use last 3 as test by default
        test_templates = PROBLEM_TEMPLATES[-3:]
        train_templates = PROBLEM_TEMPLATES[:-3]
    
    train = generate_dataset(train_templates, n_per_template=n_per_template)
    test = generate_dataset(test_templates, n_per_template=5)
    
    return train, test


# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # Generate and print samples
    train, test = generate_split()
    
    print(f"Train: {len(train)} examples")
    print(f"Test: {len(test)} examples")
    
    print("\n=== Sample training examples ===")
    for i in range(3):
        print(f"\n--- Example {i+1} ---")
        print(train[i][0][:200])
        print("...")
    
    print("\n=== Sample test examples ===")
    for i in range(2):
        print(f"\n--- Example {i+1} ---")
        print(test[i][0][:200])
        print("...")
    
    # List unique problem types
    train_types = set(fn for _, fn in train)
    test_types = set(fn for _, fn in test)
    print(f"\nTrain types ({len(train_types)}): {sorted(train_types)}")
    print(f"Test types ({len(test_types)}): {sorted(test_types)}")
