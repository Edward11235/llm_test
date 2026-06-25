#!/usr/bin/env python3
"""
Concept-based curriculum learning for LeetCode.

Key insight: humans learn concepts first (hash table, two pointers, DP),
then practice on easy problems, then combine concepts for hard problems.

We structure training data as:
  [CONCEPT]: <concept_name>
  [THINK]: <reasoning trace identifying the concept and algorithm>
  <code>

Then test on:
  - 20 easy unseen problems (same concepts as training)
  - 10 hard unseen problems (concept combinations)
"""
import sys, os, json, pickle, random
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID, tokenize, _token_to_id
t = LeetCodeTokenizer()

def to_ids(text):
    tokens = tokenize(text)
    return [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]

# ======================================================================
# 1. CATEGORIZE ALL 34 PROBLEMS BY CONCEPT
# ======================================================================
CONCEPTS = {
    'hash_table': ['two_sum', 'contains_duplicate', 'intersection_of_two_arrays', 'word_pattern'],
    'array_math': ['missing_number', 'max_subarray', 'plus_one', 'single_number', 'move_zeroes'],
    'two_pointers': ['reverse_string', 'valid_palindrome', 'str_str', 'two_sum_sorted', 'remove_duplicates', 'merge_sorted'],
    'string_ops': ['first_unique_char', 'valid_anagram', 'length_of_last_word', 'longest_common_prefix', 'is_subsequence'],
    'sorting': ['majority_element', 'sort_by_parity', 'squares_of_sorted_array'],
    'binary_search': ['sqrt', 'is_perfect_square', 'guess_number'],
    'math': ['power_of_three', 'count_primes', 'climb_stairs', 'fibonacci', 'factorial', 'hamming_weight', 'gcd_fn', 'is_prime_fn', 'is_palindrome_number', 'roman_to_int'],
    'linked_list': ['reverse_list', 'merge_two_sorted_lists'],
    'fizzbuzz': ['fizzbuzz'],
}

# ======================================================================
# 2. CREATE THINKING TRACES FOR EACH PROBLEM
# ======================================================================
THINKING_TRACES = {
    'two_sum': '[CONCEPT]: hash_table\n[THINK]: This problem asks for indices of two numbers that sum to target. Since we need to look up complements quickly as we iterate, a hash map storing number→index is the right approach.\n',
    'contains_duplicate': '[CONCEPT]: hash_table\n[THINK]: To detect duplicates efficiently, a hash set lets us check each element in O(1) average time as we iterate.\n',
    'intersection_of_two_arrays': '[CONCEPT]: hash_table\n[THINK]: We can use a hash set on the first array, then filter elements from the second array that exist in the set.\n',
    'word_pattern': '[CONCEPT]: hash_table\n[THINK]: We need bijective mapping between pattern characters and words. Two hash maps (char→word and word→char) enforce consistency.\n',
    'missing_number': '[CONCEPT]: array_math\n[THINK]: The sum of 0..n is n*(n+1)/2. The missing number is the expected sum minus the actual sum.\n',
    'max_subarray': '[CONCEPT]: array_math\n[THINK]: Kadane\'s algorithm: keep running sum, reset to 0 when negative, track maximum seen.\n',
    'plus_one': '[CONCEPT]: array_math\n[THINK]: Add 1 to the last digit. If it becomes 10, carry to the left. If all digits carry, prepend 1.\n',
    'single_number': '[CONCEPT]: array_math\n[THINK]: XOR of all numbers cancels duplicates (a^a=0, a^0=a), leaving the single number.\n',
    'move_zeroes': '[CONCEPT]: array_math\n[THINK]: Use a non-zero pointer. Iterate, placing non-zero elements at the pointer. Fill rest with zeros.\n',
    'reverse_string': '[CONCEPT]: two_pointers\n[THINK]: Two pointers from both ends swap characters until they meet in the middle.\n',
    'valid_palindrome': '[CONCEPT]: two_pointers\n[THINK]: Two pointers from both ends, skip non-alphanumeric, compare lowercased characters.\n',
    'str_str': '[CONCEPT]: two_pointers\n[THINK]: Sliding window: check haystack[i:i+len(needle)] == needle for each position i.\n',
    'two_sum_sorted': '[CONCEPT]: two_pointers\n[THINK]: Since array is sorted, use left and right pointers. If sum < target, move left up. If sum > target, move right down.\n',
    'remove_duplicates': '[CONCEPT]: two_pointers\n[THINK]: Slow pointer tracks insertion position. Fast pointer scans for next unique element.\n',
    'merge_sorted': '[CONCEPT]: two_pointers\n[THINK]: Two pointers compare elements from each array, adding the smaller to result.\n',
    'first_unique_char': '[CONCEPT]: string_ops\n[THINK]: Count frequencies first, then iterate to find the first character with count == 1.\n',
    'valid_anagram': '[CONCEPT]: string_ops\n[THINK]: Count character frequencies in s, decrement for t. All zero = anagram.\n',
    'length_of_last_word': '[CONCEPT]: string_ops\n[THINK]: Trim trailing spaces, find last space, return length after it.\n',
    'longest_common_prefix': '[CONCEPT]: string_ops\n[THINK]: Start with first string as prefix. For each string, shorten prefix until it matches.\n',
    'is_subsequence': '[CONCEPT]: string_ops\n[THINK]: Two pointers iterate s and t. When s[i]==t[j], advance i. Always advance j. Return i==len(s).\n',
    'majority_element': '[CONCEPT]: sorting\n[THINK]: Boyer-Moore majority vote: candidate survived pairwise eliminations is the majority element.\n',
    'sqrt': '[CONCEPT]: binary_search\n[THINK]: Binary search between 0 and x. Find mid where mid*mid <= x < (mid+1)*(mid+1).\n',
    'power_of_three': '[CONCEPT]: math\n[THINK]: Keep dividing by 3 while divisible. If we end at 1, it is a power of three.\n',
    'count_primes': '[CONCEPT]: math\n[THINK]: Sieve of Eratosthenes: mark multiples of each prime as non-prime, count remaining.\n',
    'climb_stairs': '[CONCEPT]: math\n[THINK]: Fibonacci pattern: f(n) = f(n-1) + f(n-2). Use iterative DP with two variables.\n',
    'fibonacci': '[CONCEPT]: math\n[THINK]: Build sequence iteratively: start with [0,1], each new element is sum of previous two.\n',
    'factorial': '[CONCEPT]: math\n[THINK]: Multiply from 1 to n. Use iterative loop.\n',
    'hamming_weight': '[CONCEPT]: math\n[THINK]: Count 1 bits by shifting right and checking lowest bit, or using n&(n-1) to clear lowest set bit.\n',
    'gcd_fn': '[CONCEPT]: math\n[THINK]: Euclidean algorithm: repeatedly apply a, b = b, a % b until b == 0.\n',
    'is_prime_fn': '[CONCEPT]: math\n[THINK]: Check divisibility up to sqrt(n). Use 6k±1 optimization for efficiency.\n',
    'is_palindrome_number': '[CONCEPT]: math\n[THINK]: Reverse half the number and compare with the other half. Handle negative and trailing zero cases.\n',
    'roman_to_int': '[CONCEPT]: math\n[THINK]: Map characters to values. Process right to left: if current < previous, subtract; otherwise add.\n',
    'reverse_list': '[CONCEPT]: linked_list\n[THINK]: Three pointers: prev=None, curr=head. Save next, point curr.next to prev, advance.\n',
    'fizzbuzz': '[CONCEPT]: fizzbuzz\n[THINK]: Simple iteration with modulo checks for 15, 3, and 5.\n',
}

# ======================================================================
# 3. BUILD CURRICULUM TRAINING DATA
# ======================================================================
sys.path.insert(0, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from leetcode_data import PROBLEM_TEMPLATES

# Build concept → problem list
concept_problems = {}
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    name = prob['name']
    for concept, problems in CONCEPTS.items():
        if name in problems:
            if concept not in concept_problems: concept_problems[concept] = []
            concept_problems[concept].append(prob)

print("Concept curriculum:")
for concept, probs in concept_problems.items():
    print(f"  {concept}: {len(probs)} problems -> {[p['name'] for p in probs]}")

# Build training sequences in curriculum order
# Order: simple concepts first, then complex
concept_order = ['hash_table', 'two_pointers', 'string_ops', 'array_math', 
                 'sorting', 'binary_search', 'math', 'linked_list', 'fizzbuzz']

from tokenizer import normalize_variables

sequences = []
for concept in concept_order:
    if concept not in concept_problems: continue
    for prob in concept_problems[concept]:
        name = prob['name']
        sol = prob['solution']
        think = THINKING_TRACES.get(name, '')
        
        norm, _ = normalize_variables(sol)
        lines = norm.strip().split('\n')
        sig = lines[0]
        body = '\n'.join(lines[1:])
        
        # Format: [CONCEPT]: name\n[THINK]: reasoning\nsig\nbody
        full_text = f"{think}{sig}\n{body}"
        ids = to_ids(full_text)
        if len(ids) <= 2048:
            sequences.append(ids)
            # 10x augmentation for each
            for _ in range(9):
                sequences.append([BOS_ID] + ids[1:-1] + [2])

print(f"\nTotal curriculum sequences: {len(sequences)}")
out_file = '/home/edward/桌面/llm_test/leetcode_small/data/sequences_concept.pkl'
with open(out_file, 'wb') as f:
    pickle.dump(sequences, f)
print(f"Saved: {out_file}")

# ======================================================================
# 4. CREATE 30 UNSEEN TEST PROBLEMS (20 easy + 10 hard)
# ======================================================================
EASY_PROBLEMS = [
    {
        "name": "two_sum_ii",
        "concept": "hash_table",
        "solution": """def two_sum_ii(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        comp = target - n
        if comp in seen:
            return [seen[comp], i]
        seen[n] = i
    return []""",
        "tests": [{"nums": [2,7,11,15], "target": 9}, {"nums": [3,2,4], "target": 6}]
    },
    {
        "name": "count_elements",
        "concept": "hash_table",
        "solution": """def count_elements(arr):
    s = set(arr)
    count = 0
    for n in arr:
        if n + 1 in s:
            count += 1
    return count""",
        "tests": [{"arr": [1,2,3]}, {"arr": [1,1,3,3,5,5,7,7]}]
    },
    {
        "name": "distribute_candies",
        "concept": "hash_table",
        "solution": """def distribute_candies(candy_type):
    return min(len(set(candy_type)), len(candy_type) // 2)""",
        "tests": [{"candy_type": [1,1,2,2,3,3]}, {"candy_type": [1,1,2,3]}]
    },
    {
        "name": "unique_occurrences",
        "concept": "hash_table",
        "solution": """def unique_occurrences(arr):
    from collections import Counter
    c = Counter(arr)
    return len(set(c.values())) == len(c)""",
        "tests": [{"arr": [1,2,2,1,1,3]}, {"arr": [1,2]}]
    },
    {
        "name": "n_repeated_element",
        "concept": "hash_table",
        "solution": """def n_repeated_element(nums):
    seen = set()
    for n in nums:
        if n in seen:
            return n
        seen.add(n)
    return -1""",
        "tests": [{"nums": [1,2,3,3]}, {"nums": [2,1,2,5,3,2]}]
    },
    {
        "name": "sorted_squares",
        "concept": "two_pointers",
        "solution": """def sorted_squares(nums):
    n = len(nums)
    res = [0] * n
    l, r = 0, n - 1
    for i in range(n - 1, -1, -1):
        if abs(nums[l]) > abs(nums[r]):
            res[i] = nums[l] * nums[l]
            l += 1
        else:
            res[i] = nums[r] * nums[r]
            r -= 1
    return res""",
        "tests": [{"nums": [-4,-1,0,3,10]}, {"nums": [-7,-3,2,3,11]}]
    },
    {
        "name": "reverse_vowels",
        "concept": "two_pointers",
        "solution": """def reverse_vowels(s):
    vowels = set('aeiouAEIOU')
    s = list(s)
    l, r = 0, len(s) - 1
    while l < r:
        while l < r and s[l] not in vowels: l += 1
        while l < r and s[r] not in vowels: r -= 1
        s[l], s[r] = s[r], s[l]
        l += 1; r -= 1
    return ''.join(s)""",
        "tests": [{"s": "hello"}, {"s": "leetcode"}]
    },
    {
        "name": "find_pivot_index",
        "concept": "array_math",
        "solution": """def find_pivot_index(nums):
    total = sum(nums)
    left = 0
    for i, n in enumerate(nums):
        if left == total - left - n:
            return i
        left += n
    return -1""",
        "tests": [{"nums": [1,7,3,6,5,6]}, {"nums": [1,2,3]}]
    },
    {
        "name": "largest_altitude",
        "concept": "array_math",
        "solution": """def largest_altitude(gain):
    cur = 0
    max_alt = 0
    for g in gain:
        cur += g
        max_alt = max(max_alt, cur)
    return max_alt""",
        "tests": [{"gain": [-5,1,5,0,-7]}, {"gain": [-4,-3,-2,-1,4,3,2]}]
    },
    {
        "name": "running_sum",
        "concept": "array_math",
        "solution": """def running_sum(nums):
    for i in range(1, len(nums)):
        nums[i] += nums[i-1]
    return nums""",
        "tests": [{"nums": [1,2,3,4]}, {"nums": [1,1,1,1,1]}]
    },
    {
        "name": "merge_alternately",
        "concept": "string_ops",
        "solution": """def merge_alternately(word1, word2):
    res = []
    i = 0
    while i < len(word1) and i < len(word2):
        res.append(word1[i])
        res.append(word2[i])
        i += 1
    res.extend(word1[i:])
    res.extend(word2[i:])
    return ''.join(res)""",
        "tests": [{"word1": "abc", "word2": "pqr"}, {"word1": "ab", "word2": "pqrs"}]
    },
    {
        "name": "gcd_of_strings",
        "concept": "string_ops",
        "solution": """def gcd_of_strings(str1, str2):
        def divides(s, t):
            return s == t * (len(s) // len(t))
        from math import gcd
        g = gcd(len(str1), len(str2))
        candidate = str1[:g]
        if divides(str1, candidate) and divides(str2, candidate):
            return candidate
        return ''""",
        "tests": [{"str1": "ABCABC", "str2": "ABC"}, {"str1": "ABABAB", "str2": "ABAB"}]
    },
    {
        "name": "binary_search",
        "concept": "binary_search",
        "solution": """def binary_search(nums, target):
        left, right = 0, len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            if nums[mid] == target:
                return mid
            elif nums[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        return -1""",
        "tests": [{"nums": [-1,0,3,5,9,12], "target": 9}, {"nums": [-1,0,3,5,9,12], "target": 2}]
    },
    {
        "name": "arranging_coins",
        "concept": "binary_search",
        "solution": """def arranging_coins(n):
        left, right = 0, n
        while left <= right:
            mid = (left + right) // 2
            total = mid * (mid + 1) // 2
            if total == n:
                return mid
            elif total < n:
                left = mid + 1
            else:
                right = mid - 1
        return right""",
        "tests": [{"n": 5}, {"n": 8}]
    },
    {
        "name": "self_dividing_numbers",
        "concept": "math",
        "solution": """def self_dividing_numbers(left, right):
        def is_self_div(n):
            for c in str(n):
                if c == '0' or n % int(c) != 0:
                    return False
            return True
        return [n for n in range(left, right + 1) if is_self_div(n)]""",
        "tests": [{"left": 1, "right": 22}, {"left": 47, "right": 85}]
    },
    {
        "name": "add_digits",
        "concept": "math",
        "solution": """def add_digits(num):
        while num >= 10:
            s = 0
            while num:
                s += num % 10
                num //= 10
            num = s
        return num""",
        "tests": [{"num": 38}, {"num": 0}]
    },
    {
        "name": "ugly_number",
        "concept": "math",
        "solution": """def ugly_number(n):
        if n <= 0: return False
        for p in [2, 3, 5]:
            while n % p == 0:
                n //= p
        return n == 1""",
        "tests": [{"n": 6}, {"n": 14}]
    },
    {
        "name": "happy_number",
        "concept": "math",
        "solution": """def happy_number(n):
        seen = set()
        while n != 1 and n not in seen:
            seen.add(n)
            n = sum(int(c)**2 for c in str(n))
        return n == 1""",
        "tests": [{"n": 19}, {"n": 2}]
    },
    {
        "name": "merge_two_sorted",
        "concept": "linked_list",
        "solution": """def merge_two_sorted(l1, l2):
        res = []
        i = j = 0
        while i < len(l1) and j < len(l2):
            if l1[i] < l2[j]:
                res.append(l1[i]); i += 1
            else:
                res.append(l2[j]); j += 1
        res.extend(l1[i:]); res.extend(l2[j:])
        return res""",
        "tests": [{"l1": [1,2,4], "l2": [1,3,4]}, {"l1": [], "l2": [0]}]
    },
]

HARD_PROBLEMS = [
    {
        "name": "three_sum",
        "concept": "hash_table+two_pointers",
        "solution": """def three_sum(nums):
        nums.sort()
        res = []
        n = len(nums)
        for i in range(n - 2):
            if i > 0 and nums[i] == nums[i - 1]: continue
            l, r = i + 1, n - 1
            while l < r:
                s = nums[i] + nums[l] + nums[r]
                if s < 0: l += 1
                elif s > 0: r -= 1
                else:
                    res.append([nums[i], nums[l], nums[r]])
                    while l < r and nums[l] == nums[l + 1]: l += 1
                    while l < r and nums[r] == nums[r - 1]: r -= 1
                    l += 1; r -= 1
        return res""",
        "tests": [{"nums": [-1,0,1,2,-1,-4]}, {"nums": [0,1,1]}]
    },
    {
        "name": "four_sum",
        "concept": "hash_table+two_pointers",
        "solution": """def four_sum(nums, target):
        nums.sort()
        res = []
        n = len(nums)
        for i in range(n - 3):
            if i > 0 and nums[i] == nums[i - 1]: continue
            for j in range(i + 1, n - 2):
                if j > i + 1 and nums[j] == nums[j - 1]: continue
                l, r = j + 1, n - 1
                while l < r:
                    s = nums[i] + nums[j] + nums[l] + nums[r]
                    if s < target: l += 1
                    elif s > target: r -= 1
                    else:
                        res.append([nums[i], nums[j], nums[l], nums[r]])
                        while l < r and nums[l] == nums[l + 1]: l += 1
                        while l < r and nums[r] == nums[r - 1]: r -= 1
                        l += 1; r -= 1
        return res""",
        "tests": [{"nums": [1,0,-1,0,-2,2], "target": 0}, {"nums": [2,2,2,2,2], "target": 8}]
    },
    {
        "name": "longest_substring_without_repeating",
        "concept": "hash_table+two_pointers",
        "solution": """def longest_substring_without_repeating(s):
        used = {}
        start = max_len = 0
        for i, c in enumerate(s):
            if c in used and used[c] >= start:
                start = used[c] + 1
            else:
                max_len = max(max_len, i - start + 1)
            used[c] = i
        return max_len""",
        "tests": [{"s": "abcabcbb"}, {"s": "bbbbb"}]
    },
    {
        "name": "min_window_substring",
        "concept": "hash_table+two_pointers",
        "solution": """def min_window_substring(s, t):
        from collections import Counter
        need = Counter(t)
        missing = len(t)
        left = start = end = 0
        for right, c in enumerate(s, 1):
            if need[c] > 0: missing -= 1
            need[c] -= 1
            if missing == 0:
                while left < right and need[s[left]] < 0:
                    need[s[left]] += 1
                    left += 1
                if end == 0 or right - left < end - start:
                    start, end = left, right
                need[s[left]] += 1
                left += 1
                missing += 1
        return s[start:end]""",
        "tests": [{"s": "ADOBECODEBANC", "t": "ABC"}, {"s": "a", "t": "a"}]
    },
    {
        "name": "group_anagrams",
        "concept": "hash_table+string_ops",
        "solution": """def group_anagrams(strs):
        from collections import defaultdict
        groups = defaultdict(list)
        for s in strs:
            key = ''.join(sorted(s))
            groups[key].append(s)
        return list(groups.values())""",
        "tests": [{"strs": ["eat","tea","tan","ate","nat","bat"]}, {"strs": [""]}]
    },
    {
        "name": "top_k_frequent",
        "concept": "hash_table+sorting",
        "solution": """def top_k_frequent(nums, k):
        from collections import Counter
        return [n for n, _ in Counter(nums).most_common(k)]""",
        "tests": [{"nums": [1,1,1,2,2,3], "k": 2}, {"nums": [1], "k": 1}]
    },
    {
        "name": "product_of_array_except_self",
        "concept": "array_math+two_pointers",
        "solution": """def product_of_array_except_self(nums):
        n = len(nums)
        res = [1] * n
        left = 1
        for i in range(n):
            res[i] = left
            left *= nums[i]
        right = 1
        for i in range(n - 1, -1, -1):
            res[i] *= right
            right *= nums[i]
        return res""",
        "tests": [{"nums": [1,2,3,4]}, {"nums": [-1,1,0,-3,3]}]
    },
    {
        "name": "longest_palindromic_substring",
        "concept": "two_pointers+string_ops",
        "solution": """def longest_palindromic_substring(s):
        def expand(l, r):
            while l >= 0 and r < len(s) and s[l] == s[r]:
                l -= 1; r += 1
            return s[l+1:r]
        res = ''
        for i in range(len(s)):
            odd = expand(i, i)
            even = expand(i, i + 1)
            res = max(res, odd, even, key=len)
        return res""",
        "tests": [{"s": "babad"}, {"s": "cbbd"}]
    },
    {
        "name": "num_islands",
        "concept": "dfs+array_math",
        "solution": """def num_islands(grid):
        if not grid: return 0
        rows, cols = len(grid), len(grid[0])
        def dfs(r, c):
            if r < 0 or r >= rows or c < 0 or c >= cols or grid[r][c] == '0':
                return
            grid[r][c] = '0'
            dfs(r+1,c); dfs(r-1,c); dfs(r,c+1); dfs(r,c-1)
        count = 0
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == '1':
                    count += 1
                    dfs(r, c)
        return count""",
        "tests": [{"grid": [["1","1","1","1","0"],["1","1","0","1","0"],["1","1","0","0","0"],["0","0","0","0","0"]]}, {"grid": [["1","1","0","0","0"],["1","1","0","0","0"],["0","0","1","0","0"],["0","0","0","1","1"]]}]
    },
    {
        "name": "coin_change",
        "concept": "dp+math",
        "solution": """def coin_change(coins, amount):
        dp = [amount + 1] * (amount + 1)
        dp[0] = 0
        for i in range(1, amount + 1):
            for c in coins:
                if i >= c:
                    dp[i] = min(dp[i], dp[i - c] + 1)
        return dp[amount] if dp[amount] <= amount else -1""",
        "tests": [{"coins": [1,2,5], "amount": 11}, {"coins": [2], "amount": 3}]
    },
]

ALL_UNSEEN = EASY_PROBLEMS + HARD_PROBLEMS
print(f"\nCreated 20 easy + 10 hard = {len(ALL_UNSEEN)} unseen problems")

# Save for testing
with open('/home/edward/桌面/llm_test/unseen_questions/concept_problems.py', 'w') as f:
    f.write('CONCEPT_PROBLEMS = ' + json.dumps(ALL_UNSEEN, indent=2))
print("Saved to unseen_questions/concept_problems.py")
