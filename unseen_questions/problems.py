#!/usr/bin/env python3
"""
30 Unseen LeetCode-style problems to test model generalization.
Each problem: name, solution function, test cases.
"""
UNSEEN_PROBLEMS = [
    {
        "name": "array_intersection",
        "solution": """def array_intersection(nums1, nums2):
    seen = set(nums1)
    res = []
    for n in nums2:
        if n in seen:
            res.append(n)
            seen.remove(n)
    return res""",
        "tests": [{"nums1": [1,2,2,1], "nums2": [2,2]}, {"nums1": [4,9,5], "nums2": [9,4,9,8,4]}]
    },
    {
        "name": "find_all_duplicates",
        "solution": """def find_all_duplicates(nums):
    seen = set()
    res = []
    for n in nums:
        if n in seen:
            res.append(n)
        else:
            seen.add(n)
    return res""",
        "tests": [{"nums": [4,3,2,7,8,2,3,1]}, {"nums": [1,1,2]}]
    },
    {
        "name": "third_max",
        "solution": """def third_max(nums):
    uniq = sorted(set(nums), reverse=True)
    if len(uniq) >= 3:
        return uniq[2]
    return max(nums)""",
        "tests": [{"nums": [3,2,1]}, {"nums": [1,2]}, {"nums": [2,2,3,1]}]
    },
    {
        "name": "find_disappeared_numbers",
        "solution": """def find_disappeared_numbers(nums):
    n = len(nums)
    return [i for i in range(1, n+1) if i not in set(nums)]""",
        "tests": [{"nums": [4,3,2,7,8,2,3,1]}, {"nums": [1,1]}]
    },
    {
        "name": "max_product_of_three",
        "solution": """def max_product_of_three(nums):
    nums.sort()
    return max(nums[-1]*nums[-2]*nums[-3], nums[0]*nums[1]*nums[-1])""",
        "tests": [{"nums": [1,2,3]}, {"nums": [1,2,3,4]}, {"nums": [-1,-2,-3]}]
    },
    {
        "name": "kth_missing_positive",
        "solution": """def kth_missing_positive(arr, k):
    missing = []
    i = 1
    while len(missing) < k:
        if i not in set(arr):
            missing.append(i)
        i += 1
    return missing[-1]""",
        "tests": [{"arr": [2,3,4,7,11], "k": 5}, {"arr": [1,2,3,4], "k": 2}]
    },
    {
        "name": "check_if_pangram",
        "solution": """def check_if_pangram(sentence):
    return len(set(sentence.lower())) == 26""",
        "tests": [{"sentence": "thequickbrownfoxjumpsoverthelazydog"}, {"sentence": "leetcode"}]
    },
    {
        "name": "most_common_word",
        "solution": """def most_common_word(paragraph, banned):
    import re
    words = re.findall(r'\\w+', paragraph.lower())
    banned_set = set(banned)
    from collections import Counter
    for word, cnt in Counter(words).most_common():
        if word not in banned_set:
            return word
    return ''""",
        "tests": [{"paragraph": "Bob hit a ball, the hit BALL flew far after it was hit.", "banned": ["hit"]}]
    },
    {
        "name": "longest_uncommon_subsequence",
        "solution": """def longest_uncommon_subsequence(a, b):
    if a != b:
        return max(len(a), len(b))
    return -1""",
        "tests": [{"a": "aba", "b": "cdc"}, {"a": "aaa", "b": "aaa"}]
    },
    {
        "name": "find_restaurant",
        "solution": """def find_restaurant(list1, list2):
    common = set(list1) & set(list2)
    if not common: return []
    idx_sum = {r: list1.index(r) + list2.index(r) for r in common}
    min_sum = min(idx_sum.values())
    return [r for r in common if idx_sum[r] == min_sum]""",
        "tests": [{"list1": ["Shogun","Tapioca Express","Burger King","KFC"], "list2": ["Piatti","The Grill at Torrey Pines","Hungry Hunter Steakhouse","Shogun"]}]
    },
    {
        "name": "largest_triangle_area",
        "solution": """def largest_triangle_area(points):
        max_area = 0
        n = len(points)
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    x1,y1 = points[i]
                    x2,y2 = points[j]
                    x3,y3 = points[k]
                    area = abs(x1*(y2-y3)+x2*(y3-y1)+x3*(y1-y2))/2.0
                    if area > max_area:
                        max_area = area
        return max_area""",
        "tests": [{"points": [[0,0],[0,1],[1,0],[0,2],[2,0]]}]
    },
    {
        "name": "valid_mountain_array",
        "solution": """def valid_mountain_array(arr):
        n = len(arr)
        if n < 3: return False
        i = 0
        while i+1 < n and arr[i] < arr[i+1]:
            i += 1
        if i == 0 or i == n-1:
            return False
        while i+1 < n and arr[i] > arr[i+1]:
            i += 1
        return i == n-1""",
        "tests": [{"arr": [2,1]}, {"arr": [3,5,5]}, {"arr": [0,3,2,1]}]
    },
    {
        "name": "transpose_matrix",
        "solution": """def transpose_matrix(matrix):
        rows = len(matrix)
        cols = len(matrix[0])
        return [[matrix[r][c] for r in range(rows)] for c in range(cols)]""",
        "tests": [{"matrix": [[1,2,3],[4,5,6]]}, {"matrix": [[1,2,3],[4,5,6],[7,8,9]]}]
    },
    {
        "name": "flood_fill",
        "solution": """def flood_fill(image, sr, sc, color):
        old = image[sr][sc]
        if old == color: return image
        rows, cols = len(image), len(image[0])
        def dfs(r, c):
            if r < 0 or r >= rows or c < 0 or c >= cols or image[r][c] != old:
                return
            image[r][c] = color
            dfs(r+1,c); dfs(r-1,c); dfs(r,c+1); dfs(r,c-1)
        dfs(sr, sc)
        return image""",
        "tests": [{"image": [[1,1,1],[1,1,0],[1,0,1]], "sr": 1, "sc": 1, "color": 2}]
    },
    {
        "name": "unique_morse_code_words",
        "solution": """def unique_morse_code_words(words):
        morse = [".-","-...","-.-.","-..",".","..-.","--.","....","..",".---","-.-",".-..","--","-.","---",".--.","--.-",".-.","...","-","..-","...-",".--","-..-","-.--","--.."]
        seen = set()
        for w in words:
            code = ''.join(morse[ord(c)-97] for c in w.lower())
            seen.add(code)
        return len(seen)""",
        "tests": [{"words": ["gin","zen","gig","msg"]}, {"words": ["a"]}]
    },
    {
        "name": "sort_by_parity",
        "solution": """def sort_by_parity(nums):
        return [n for n in nums if n % 2 == 0] + [n for n in nums if n % 2 == 1]""",
        "tests": [{"nums": [3,1,2,4]}, {"nums": [0]}]
    },
    {
        "name": "squares_of_sorted_array",
        "solution": """def squares_of_sorted_array(nums):
        return sorted([n*n for n in nums])""",
        "tests": [{"nums": [-4,-1,0,3,10]}, {"nums": [-7,-3,2,3,11]}]
    },
    {
        "name": "height_checker",
        "solution": """def height_checker(heights):
        expected = sorted(heights)
        return sum(1 for i in range(len(heights)) if heights[i] != expected[i])""",
        "tests": [{"heights": [1,1,4,2,1,3]}, {"heights": [5,1,2,3,4]}]
    },
    {
        "name": "can_place_flowers",
        "solution": """def can_place_flowers(flowerbed, n):
        count = 0
        i = 0
        while i < len(flowerbed):
            if flowerbed[i] == 0 and (i == 0 or flowerbed[i-1] == 0) and (i == len(flowerbed)-1 or flowerbed[i+1] == 0):
                flowerbed[i] = 1
                count += 1
            i += 1
        return count >= n""",
        "tests": [{"flowerbed": [1,0,0,0,1], "n": 1}, {"flowerbed": [1,0,0,0,1], "n": 2}]
    },
    {
        "name": "di_string_match",
        "solution": """def di_string_match(s):
        n = len(s)
        low, high = 0, n
        res = []
        for c in s:
            if c == 'I':
                res.append(low)
                low += 1
            else:
                res.append(high)
                high -= 1
        res.append(low)
        return res""",
        "tests": [{"s": "IDID"}, {"s": "III"}, {"s": "DDI"}]
    },
    {
        "name": "array_partition_sum",
        "solution": """def array_partition_sum(nums):
        nums.sort()
        return sum(nums[i] for i in range(0, len(nums), 2))""",
        "tests": [{"nums": [1,4,3,2]}, {"nums": [6,2,6,5,1,2]}]
    },
    {
        "name": "find_error_nums",
        "solution": """def find_error_nums(nums):
        n = len(nums)
        dup = sum(nums) - sum(set(nums))
        missing = sum(range(1, n+1)) - sum(set(nums))
        return [dup, missing]""",
        "tests": [{"nums": [1,2,2,4]}, {"nums": [1,1]}]
    },
    {
        "name": "num_special_equiv",
        "solution": """def num_special_equiv(words):
        def key(w):
            return (''.join(sorted(w[::2])), ''.join(sorted(w[1::2])))
        return len(set(key(w) for w in words))""",
        "tests": [{"words": ["abcd","cdab","cbad","xyzz","zzxy","zzyx"]}]
    },
    {
        "name": "smaller_numbers_than_current",
        "solution": """def smaller_numbers_than_current(nums):
        sorted_nums = sorted(nums)
        return [sorted_nums.index(n) for n in nums]""",
        "tests": [{"nums": [8,1,2,2,3]}, {"nums": [6,5,4,8]}]
    },
    {
        "name": "number_of_steps",
        "solution": """def number_of_steps(num):
        steps = 0
        while num > 0:
            if num % 2 == 0:
                num //= 2
            else:
                num -= 1
            steps += 1
        return steps""",
        "tests": [{"num": 14}, {"num": 8}]
    },
    {
        "name": "count_bits",
        "solution": """def count_bits(n):
        return [bin(i).count('1') for i in range(n+1)]""",
        "tests": [{"n": 2}, {"n": 5}]
    },
    {
        "name": "maximum_69_number",
        "solution": """def maximum_69_number(num):
        s = list(str(num))
        for i in range(len(s)):
            if s[i] == '6':
                s[i] = '9'
                break
        return int(''.join(s))""",
        "tests": [{"num": 9669}, {"num": 9996}]
    },
    {
        "name": "is_perfect_square",
        "solution": """def is_perfect_square(num):
        if num < 1: return False
        left, right = 1, num
        while left <= right:
            mid = (left + right) // 2
            sq = mid * mid
            if sq == num:
                return True
            elif sq < num:
                left = mid + 1
            else:
                right = mid - 1
        return False""",
        "tests": [{"num": 16}, {"num": 14}]
    },
    {
        "name": "guess_number",
        "solution": """def guess_number(n):
        left, right = 1, n
        while left <= right:
            mid = (left + right) // 2
            res = guess(mid)
            if res == 0:
                return mid
            elif res < 0:
                right = mid - 1
            else:
                left = mid + 1
        return -1""",
        "tests": [{"n": 10}],
        "needs_guess": True
    },
    {
        "name": "license_key_formatting",
        "solution": """def license_key_formatting(s, k):
        s = s.replace('-', '').upper()
        first = len(s) % k
        parts = []
        if first:
            parts.append(s[:first])
        for i in range(first, len(s), k):
            parts.append(s[i:i+k])
        return '-'.join(parts)""",
        "tests": [{"s": "5F3Z-2e-9-w", "k": 4}, {"s": "2-5g-3-J", "k": 2}]
    },
    {
        "name": "reformat_date",
        "solution": """def reformat_date(date):
        months = {"Jan":"01","Feb":"02","Mar":"03","Apr":"04","May":"05","Jun":"06","Jul":"07","Aug":"08","Sep":"09","Oct":"10","Nov":"11","Dec":"12"}
        parts = date.split()
        day = parts[0][:-2].zfill(2)
        month = months[parts[1]]
        year = parts[2]
        return f"{year}-{month}-{day}" """,
        "tests": [{"date": "20th Oct 2052"}, {"date": "6th Jun 1933"}]
    },
]
