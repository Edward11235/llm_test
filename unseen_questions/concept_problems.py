CONCEPT_PROBLEMS = [
  {
    "name": "two_sum_ii",
    "concept": "hash_table",
    "solution": "def two_sum_ii(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        comp = target - n\n        if comp in seen:\n            return [seen[comp], i]\n        seen[n] = i\n    return []",
    "tests": [
      {
        "nums": [
          2,
          7,
          11,
          15
        ],
        "target": 9
      },
      {
        "nums": [
          3,
          2,
          4
        ],
        "target": 6
      }
    ]
  },
  {
    "name": "count_elements",
    "concept": "hash_table",
    "solution": "def count_elements(arr):\n    s = set(arr)\n    count = 0\n    for n in arr:\n        if n + 1 in s:\n            count += 1\n    return count",
    "tests": [
      {
        "arr": [
          1,
          2,
          3
        ]
      },
      {
        "arr": [
          1,
          1,
          3,
          3,
          5,
          5,
          7,
          7
        ]
      }
    ]
  },
  {
    "name": "distribute_candies",
    "concept": "hash_table",
    "solution": "def distribute_candies(candy_type):\n    return min(len(set(candy_type)), len(candy_type) // 2)",
    "tests": [
      {
        "candy_type": [
          1,
          1,
          2,
          2,
          3,
          3
        ]
      },
      {
        "candy_type": [
          1,
          1,
          2,
          3
        ]
      }
    ]
  },
  {
    "name": "unique_occurrences",
    "concept": "hash_table",
    "solution": "def unique_occurrences(arr):\n    from collections import Counter\n    c = Counter(arr)\n    return len(set(c.values())) == len(c)",
    "tests": [
      {
        "arr": [
          1,
          2,
          2,
          1,
          1,
          3
        ]
      },
      {
        "arr": [
          1,
          2
        ]
      }
    ]
  },
  {
    "name": "n_repeated_element",
    "concept": "hash_table",
    "solution": "def n_repeated_element(nums):\n    seen = set()\n    for n in nums:\n        if n in seen:\n            return n\n        seen.add(n)\n    return -1",
    "tests": [
      {
        "nums": [
          1,
          2,
          3,
          3
        ]
      },
      {
        "nums": [
          2,
          1,
          2,
          5,
          3,
          2
        ]
      }
    ]
  },
  {
    "name": "sorted_squares",
    "concept": "two_pointers",
    "solution": "def sorted_squares(nums):\n    n = len(nums)\n    res = [0] * n\n    l, r = 0, n - 1\n    for i in range(n - 1, -1, -1):\n        if abs(nums[l]) > abs(nums[r]):\n            res[i] = nums[l] * nums[l]\n            l += 1\n        else:\n            res[i] = nums[r] * nums[r]\n            r -= 1\n    return res",
    "tests": [
      {
        "nums": [
          -4,
          -1,
          0,
          3,
          10
        ]
      },
      {
        "nums": [
          -7,
          -3,
          2,
          3,
          11
        ]
      }
    ]
  },
  {
    "name": "reverse_vowels",
    "concept": "two_pointers",
    "solution": "def reverse_vowels(s):\n    vowels = set('aeiouAEIOU')\n    s = list(s)\n    l, r = 0, len(s) - 1\n    while l < r:\n        while l < r and s[l] not in vowels: l += 1\n        while l < r and s[r] not in vowels: r -= 1\n        s[l], s[r] = s[r], s[l]\n        l += 1; r -= 1\n    return ''.join(s)",
    "tests": [
      {
        "s": "hello"
      },
      {
        "s": "leetcode"
      }
    ]
  },
  {
    "name": "find_pivot_index",
    "concept": "array_math",
    "solution": "def find_pivot_index(nums):\n    total = sum(nums)\n    left = 0\n    for i, n in enumerate(nums):\n        if left == total - left - n:\n            return i\n        left += n\n    return -1",
    "tests": [
      {
        "nums": [
          1,
          7,
          3,
          6,
          5,
          6
        ]
      },
      {
        "nums": [
          1,
          2,
          3
        ]
      }
    ]
  },
  {
    "name": "largest_altitude",
    "concept": "array_math",
    "solution": "def largest_altitude(gain):\n    cur = 0\n    max_alt = 0\n    for g in gain:\n        cur += g\n        max_alt = max(max_alt, cur)\n    return max_alt",
    "tests": [
      {
        "gain": [
          -5,
          1,
          5,
          0,
          -7
        ]
      },
      {
        "gain": [
          -4,
          -3,
          -2,
          -1,
          4,
          3,
          2
        ]
      }
    ]
  },
  {
    "name": "running_sum",
    "concept": "array_math",
    "solution": "def running_sum(nums):\n    for i in range(1, len(nums)):\n        nums[i] += nums[i-1]\n    return nums",
    "tests": [
      {
        "nums": [
          1,
          2,
          3,
          4
        ]
      },
      {
        "nums": [
          1,
          1,
          1,
          1,
          1
        ]
      }
    ]
  },
  {
    "name": "merge_alternately",
    "concept": "string_ops",
    "solution": "def merge_alternately(word1, word2):\n    res = []\n    i = 0\n    while i < len(word1) and i < len(word2):\n        res.append(word1[i])\n        res.append(word2[i])\n        i += 1\n    res.extend(word1[i:])\n    res.extend(word2[i:])\n    return ''.join(res)",
    "tests": [
      {
        "word1": "abc",
        "word2": "pqr"
      },
      {
        "word1": "ab",
        "word2": "pqrs"
      }
    ]
  },
  {
    "name": "gcd_of_strings",
    "concept": "string_ops",
    "solution": "def gcd_of_strings(str1, str2):\n        def divides(s, t):\n            return s == t * (len(s) // len(t))\n        from math import gcd\n        g = gcd(len(str1), len(str2))\n        candidate = str1[:g]\n        if divides(str1, candidate) and divides(str2, candidate):\n            return candidate\n        return ''",
    "tests": [
      {
        "str1": "ABCABC",
        "str2": "ABC"
      },
      {
        "str1": "ABABAB",
        "str2": "ABAB"
      }
    ]
  },
  {
    "name": "binary_search",
    "concept": "binary_search",
    "solution": "def binary_search(nums, target):\n        left, right = 0, len(nums) - 1\n        while left <= right:\n            mid = (left + right) // 2\n            if nums[mid] == target:\n                return mid\n            elif nums[mid] < target:\n                left = mid + 1\n            else:\n                right = mid - 1\n        return -1",
    "tests": [
      {
        "nums": [
          -1,
          0,
          3,
          5,
          9,
          12
        ],
        "target": 9
      },
      {
        "nums": [
          -1,
          0,
          3,
          5,
          9,
          12
        ],
        "target": 2
      }
    ]
  },
  {
    "name": "arranging_coins",
    "concept": "binary_search",
    "solution": "def arranging_coins(n):\n        left, right = 0, n\n        while left <= right:\n            mid = (left + right) // 2\n            total = mid * (mid + 1) // 2\n            if total == n:\n                return mid\n            elif total < n:\n                left = mid + 1\n            else:\n                right = mid - 1\n        return right",
    "tests": [
      {
        "n": 5
      },
      {
        "n": 8
      }
    ]
  },
  {
    "name": "self_dividing_numbers",
    "concept": "math",
    "solution": "def self_dividing_numbers(left, right):\n        def is_self_div(n):\n            for c in str(n):\n                if c == '0' or n % int(c) != 0:\n                    return False\n            return True\n        return [n for n in range(left, right + 1) if is_self_div(n)]",
    "tests": [
      {
        "left": 1,
        "right": 22
      },
      {
        "left": 47,
        "right": 85
      }
    ]
  },
  {
    "name": "add_digits",
    "concept": "math",
    "solution": "def add_digits(num):\n        while num >= 10:\n            s = 0\n            while num:\n                s += num % 10\n                num //= 10\n            num = s\n        return num",
    "tests": [
      {
        "num": 38
      },
      {
        "num": 0
      }
    ]
  },
  {
    "name": "ugly_number",
    "concept": "math",
    "solution": "def ugly_number(n):\n        if n <= 0: return False\n        for p in [2, 3, 5]:\n            while n % p == 0:\n                n //= p\n        return n == 1",
    "tests": [
      {
        "n": 6
      },
      {
        "n": 14
      }
    ]
  },
  {
    "name": "happy_number",
    "concept": "math",
    "solution": "def happy_number(n):\n        seen = set()\n        while n != 1 and n not in seen:\n            seen.add(n)\n            n = sum(int(c)**2 for c in str(n))\n        return n == 1",
    "tests": [
      {
        "n": 19
      },
      {
        "n": 2
      }
    ]
  },
  {
    "name": "merge_two_sorted",
    "concept": "linked_list",
    "solution": "def merge_two_sorted(l1, l2):\n        res = []\n        i = j = 0\n        while i < len(l1) and j < len(l2):\n            if l1[i] < l2[j]:\n                res.append(l1[i]); i += 1\n            else:\n                res.append(l2[j]); j += 1\n        res.extend(l1[i:]); res.extend(l2[j:])\n        return res",
    "tests": [
      {
        "l1": [
          1,
          2,
          4
        ],
        "l2": [
          1,
          3,
          4
        ]
      },
      {
        "l1": [],
        "l2": [
          0
        ]
      }
    ]
  },
  {
    "name": "three_sum",
    "concept": "hash_table+two_pointers",
    "solution": "def three_sum(nums):\n        nums.sort()\n        res = []\n        n = len(nums)\n        for i in range(n - 2):\n            if i > 0 and nums[i] == nums[i - 1]: continue\n            l, r = i + 1, n - 1\n            while l < r:\n                s = nums[i] + nums[l] + nums[r]\n                if s < 0: l += 1\n                elif s > 0: r -= 1\n                else:\n                    res.append([nums[i], nums[l], nums[r]])\n                    while l < r and nums[l] == nums[l + 1]: l += 1\n                    while l < r and nums[r] == nums[r - 1]: r -= 1\n                    l += 1; r -= 1\n        return res",
    "tests": [
      {
        "nums": [
          -1,
          0,
          1,
          2,
          -1,
          -4
        ]
      },
      {
        "nums": [
          0,
          1,
          1
        ]
      }
    ]
  },
  {
    "name": "four_sum",
    "concept": "hash_table+two_pointers",
    "solution": "def four_sum(nums, target):\n        nums.sort()\n        res = []\n        n = len(nums)\n        for i in range(n - 3):\n            if i > 0 and nums[i] == nums[i - 1]: continue\n            for j in range(i + 1, n - 2):\n                if j > i + 1 and nums[j] == nums[j - 1]: continue\n                l, r = j + 1, n - 1\n                while l < r:\n                    s = nums[i] + nums[j] + nums[l] + nums[r]\n                    if s < target: l += 1\n                    elif s > target: r -= 1\n                    else:\n                        res.append([nums[i], nums[j], nums[l], nums[r]])\n                        while l < r and nums[l] == nums[l + 1]: l += 1\n                        while l < r and nums[r] == nums[r - 1]: r -= 1\n                        l += 1; r -= 1\n        return res",
    "tests": [
      {
        "nums": [
          1,
          0,
          -1,
          0,
          -2,
          2
        ],
        "target": 0
      },
      {
        "nums": [
          2,
          2,
          2,
          2,
          2
        ],
        "target": 8
      }
    ]
  },
  {
    "name": "longest_substring_without_repeating",
    "concept": "hash_table+two_pointers",
    "solution": "def longest_substring_without_repeating(s):\n        used = {}\n        start = max_len = 0\n        for i, c in enumerate(s):\n            if c in used and used[c] >= start:\n                start = used[c] + 1\n            else:\n                max_len = max(max_len, i - start + 1)\n            used[c] = i\n        return max_len",
    "tests": [
      {
        "s": "abcabcbb"
      },
      {
        "s": "bbbbb"
      }
    ]
  },
  {
    "name": "min_window_substring",
    "concept": "hash_table+two_pointers",
    "solution": "def min_window_substring(s, t):\n        from collections import Counter\n        need = Counter(t)\n        missing = len(t)\n        left = start = end = 0\n        for right, c in enumerate(s, 1):\n            if need[c] > 0: missing -= 1\n            need[c] -= 1\n            if missing == 0:\n                while left < right and need[s[left]] < 0:\n                    need[s[left]] += 1\n                    left += 1\n                if end == 0 or right - left < end - start:\n                    start, end = left, right\n                need[s[left]] += 1\n                left += 1\n                missing += 1\n        return s[start:end]",
    "tests": [
      {
        "s": "ADOBECODEBANC",
        "t": "ABC"
      },
      {
        "s": "a",
        "t": "a"
      }
    ]
  },
  {
    "name": "group_anagrams",
    "concept": "hash_table+string_ops",
    "solution": "def group_anagrams(strs):\n        from collections import defaultdict\n        groups = defaultdict(list)\n        for s in strs:\n            key = ''.join(sorted(s))\n            groups[key].append(s)\n        return list(groups.values())",
    "tests": [
      {
        "strs": [
          "eat",
          "tea",
          "tan",
          "ate",
          "nat",
          "bat"
        ]
      },
      {
        "strs": [
          ""
        ]
      }
    ]
  },
  {
    "name": "top_k_frequent",
    "concept": "hash_table+sorting",
    "solution": "def top_k_frequent(nums, k):\n        from collections import Counter\n        return [n for n, _ in Counter(nums).most_common(k)]",
    "tests": [
      {
        "nums": [
          1,
          1,
          1,
          2,
          2,
          3
        ],
        "k": 2
      },
      {
        "nums": [
          1
        ],
        "k": 1
      }
    ]
  },
  {
    "name": "product_of_array_except_self",
    "concept": "array_math+two_pointers",
    "solution": "def product_of_array_except_self(nums):\n        n = len(nums)\n        res = [1] * n\n        left = 1\n        for i in range(n):\n            res[i] = left\n            left *= nums[i]\n        right = 1\n        for i in range(n - 1, -1, -1):\n            res[i] *= right\n            right *= nums[i]\n        return res",
    "tests": [
      {
        "nums": [
          1,
          2,
          3,
          4
        ]
      },
      {
        "nums": [
          -1,
          1,
          0,
          -3,
          3
        ]
      }
    ]
  },
  {
    "name": "longest_palindromic_substring",
    "concept": "two_pointers+string_ops",
    "solution": "def longest_palindromic_substring(s):\n        def expand(l, r):\n            while l >= 0 and r < len(s) and s[l] == s[r]:\n                l -= 1; r += 1\n            return s[l+1:r]\n        res = ''\n        for i in range(len(s)):\n            odd = expand(i, i)\n            even = expand(i, i + 1)\n            res = max(res, odd, even, key=len)\n        return res",
    "tests": [
      {
        "s": "babad"
      },
      {
        "s": "cbbd"
      }
    ]
  },
  {
    "name": "num_islands",
    "concept": "dfs+array_math",
    "solution": "def num_islands(grid):\n        if not grid: return 0\n        rows, cols = len(grid), len(grid[0])\n        def dfs(r, c):\n            if r < 0 or r >= rows or c < 0 or c >= cols or grid[r][c] == '0':\n                return\n            grid[r][c] = '0'\n            dfs(r+1,c); dfs(r-1,c); dfs(r,c+1); dfs(r,c-1)\n        count = 0\n        for r in range(rows):\n            for c in range(cols):\n                if grid[r][c] == '1':\n                    count += 1\n                    dfs(r, c)\n        return count",
    "tests": [
      {
        "grid": [
          [
            "1",
            "1",
            "1",
            "1",
            "0"
          ],
          [
            "1",
            "1",
            "0",
            "1",
            "0"
          ],
          [
            "1",
            "1",
            "0",
            "0",
            "0"
          ],
          [
            "0",
            "0",
            "0",
            "0",
            "0"
          ]
        ]
      },
      {
        "grid": [
          [
            "1",
            "1",
            "0",
            "0",
            "0"
          ],
          [
            "1",
            "1",
            "0",
            "0",
            "0"
          ],
          [
            "0",
            "0",
            "1",
            "0",
            "0"
          ],
          [
            "0",
            "0",
            "0",
            "1",
            "1"
          ]
        ]
      }
    ]
  },
  {
    "name": "coin_change",
    "concept": "dp+math",
    "solution": "def coin_change(coins, amount):\n        dp = [amount + 1] * (amount + 1)\n        dp[0] = 0\n        for i in range(1, amount + 1):\n            for c in coins:\n                if i >= c:\n                    dp[i] = min(dp[i], dp[i - c] + 1)\n        return dp[amount] if dp[amount] <= amount else -1",
    "tests": [
      {
        "coins": [
          1,
          2,
          5
        ],
        "amount": 11
      },
      {
        "coins": [
          2
        ],
        "amount": 3
      }
    ]
  }
]