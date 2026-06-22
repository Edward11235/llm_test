#!/usr/bin/env python3
"""
Build a reasoning dataset for the thinking model.

Format:
  signature
  <think>
  [INPUT_ANALYSIS]: ...
  [LOGIC_UNITS]: ...
  [DRY_RUN]: ...
  </think>
  code_body

This teaches the model to reason before generating code,
inspired by DeepSeek-R1's chain-of-thought approach.
"""
import re, os, sys, json, pickle, random

# Add paths
sys.path.insert(0, '/home/edward/桌面/llm_test/thinking_model')
sys.path.insert(1, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(2, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, tokenize, _token_to_id
from leetcode_data import PROBLEM_TEMPLATES

OUT_DIR = '/home/edward/桌面/llm_test/thinking_model/data'
os.makedirs(OUT_DIR, exist_ok=True)

t = LeetCodeTokenizer()
random.seed(42)

# Reasoning templates for each problem (dense, algorithmic, no fluff)
REASONING = {
    'two_sum': 
        '[INPUT_ANALYSIS]: Array nums[], int target. Need indices of two numbers summing to target. '
        'Each input has exactly one solution.\n'
        '[LOGIC_UNITS]: Unit 1: Build hash map {num: index}. '
        'Unit 2: For each num, compute complement = target - num. '
        'Unit 3: If complement in map, return [map[complement], current_index]. '
        'Unit 4: Store current num with its index.\n'
        '[DRY_RUN]: nums=[3,2,4], target=6. i=0,num=3,complement=3,map={},not found,store map[3]=0. '
        'i=1,num=2,complement=4,map={3:0},not found,store map[2]=1. '
        'i=2,num=4,complement=2,map[2]=1 found! Return [1,2].',
    
    'contains_duplicate':
        '[INPUT_ANALYSIS]: Array nums[]. Return True if any value appears twice.\n'
        '[LOGIC_UNITS]: Unit 1: Create set seen. '
        'Unit 2: Iterate nums, if num in seen return True. '
        'Unit 3: Add num to seen. Return False after loop.\n'
        '[DRY_RUN]: nums=[1,2,3,1]. seen={}. n=1 not in seen, add. '
        'n=2 not in seen, add. n=3 not in seen, add. n=1 IN seen! Return True.',
    
    'missing_number':
        '[INPUT_ANALYSIS]: Array nums[0..n] missing one number. Return the missing one.\n'
        '[LOGIC_UNITS]: Unit 1: n = len(nums). '
        'Unit 2: expected_sum = n * (n+1) // 2. '
        'Unit 3: return expected_sum - sum(nums).\n'
        '[DRY_RUN]: nums=[3,0,1], n=3, expected=3*4//2=6, sum=4, return 2.',
    
    'max_subarray':
        '[INPUT_ANALYSIS]: Integer array. Find contiguous subarray with largest sum. Return sum.\n'
        '[LOGIC_UNITS]: Unit 1: Kadane\'s algorithm. max_sum = current = nums[0]. '
        'Unit 2: For each num in nums[1:], current = max(num, current+num). '
        'Unit 3: max_sum = max(max_sum, current). Return max_sum.\n'
        '[DRY_RUN]: nums=[-2,1,-3,4,-1,2,1,-5,4]. '
        'i=1,num=1,current=max(1,-1)=1,max_sum=max(-2,1)=1. '
        'i=2,num=-3,current=max(-3,-2)=-2,max_sum=1. '
        'i=3,num=4,current=max(4,2)=4,max_sum=max(1,4)=4. '
        'i=6,num=1,current=max(1,5)=6,max_sum=max(4,6)=6. Return 6.',
    
    'merge_sorted':
        '[INPUT_ANALYSIS]: Two sorted arrays. Merge into one sorted array.\n'
        '[LOGIC_UNITS]: Unit 1: Two pointers i, j. Compare elements. '
        'Unit 2: Add smaller to result, advance pointer. '
        'Unit 3: Append remaining elements.\n'
        '[DRY_RUN]: nums1=[1,3], nums2=[2,4]. i=0,j=0: 1<2 add 1,i=1. '
        'i=1,j=0: 3>2 add 2,j=1. i=1,j=1: 3<4 add 3,i=2. '
        'Append remaining [4]. Result=[1,2,3,4].',
    
    'remove_duplicates':
        '[INPUT_ANALYSIS]: Sorted array. Remove duplicates in-place. Return new length.\n'
        '[LOGIC_UNITS]: Unit 1: Slow pointer at 1. '
        'Unit 2: Fast pointer scans from 1. If nums[fast] != nums[slow-1], set nums[slow]=nums[fast], slow++. '
        'Unit 3: Return slow.\n'
        '[DRY_RUN]: nums=[0,0,1,1,2]. slow=1. fast=1: 0==0 skip. fast=2: 1!=0 set nums[1]=1 slow=2. '
        'fast=3: 1==1 skip. fast=4: 2!=1 set nums[2]=2 slow=3. Return 3.',
    
    'plus_one':
        '[INPUT_ANALYSIS]: Array digits representing integer. Add one. Handle carry.\n'
        '[LOGIC_UNITS]: Unit 1: Iterate from rightmost digit. '
        'Unit 2: If digit<9, increment and return. '
        'Unit 3: Set to 0 and carry left. '
        'Unit 4: If all carried, prepend 1.\n'
        '[DRY_RUN]: digits=[1,9,9]. i=2: digit=9 set to 0. i=1: digit=9 set to 0. '
        'i=0: digit=1 increment to 2 return [2,0,0].',
    
    'single_number':
        '[INPUT_ANALYSIS]: Non-empty array, every element appears twice except one. Find the single one.\n'
        '[LOGIC_UNITS]: Unit 1: XOR all numbers. a XOR a = 0, a XOR 0 = a. '
        'Unit 2: Duplicates cancel out, leaving the single number.\n'
        '[DRY_RUN]: nums=[4,1,2,1,2]. XOR: 4^1=5, 5^2=7, 7^1=6, 6^2=4. Return 4.',
    
    'move_zeroes':
        '[INPUT_ANALYSIS]: Array. Move all zeros to end while preserving relative order.\n'
        '[LOGIC_UNITS]: Unit 1: Non-zero pointer pos=0. '
        'Unit 2: For each num, if num!=0 set nums[pos]=num, pos++. '
        'Unit 3: Fill remaining positions with 0.\n'
        '[DRY_RUN]: nums=[0,1,0,3,12]. pos=0. i=0:0 skip. i=1:1 move to pos0, pos=1. '
        'i=2:0 skip. i=3:3 move to pos1, pos=2. i=4:12 move to pos2, pos=3. '
        'Fill pos3+=0. Result=[1,3,12,0,0].',
    
    'reverse_string':
        '[INPUT_ANALYSIS]: Character array s. Reverse in-place.\n'
        '[LOGIC_UNITS]: Unit 1: Two pointers left=0, right=len-1. '
        'Unit 2: While left<right, swap s[left] and s[right]. '
        'Unit 3: left++, right--.\n'
        '[DRY_RUN]: s=[h,e,l,l,o]. Swap(0,4): [o,e,l,l,h]. Swap(1,3): [o,l,l,e,h]. Done.',
    
    'valid_palindrome':
        '[INPUT_ANALYSIS]: String s. Check if palindrome after removing non-alphanumeric and lowercasing.\n'
        '[LOGIC_UNITS]: Unit 1: Two pointers l=0, r=len-1. '
        'Unit 2: While l<r, skip non-alphanumeric. '
        'Unit 3: Compare lowercased chars, if mismatch return False. '
        'Unit 4: Return True.\n'
        '[DRY_RUN]: s=A man, a plan, a canal: Panama. After filter: amanaplanacanalpanama. Palindrome.',
    
    'first_unique_char':
        '[INPUT_ANALYSIS]: String s. Find first non-repeating character index. Return -1 if none.\n'
        '[LOGIC_UNITS]: Unit 1: Count frequencies with Counter or array. '
        'Unit 2: Iterate s again, return first index with count==1. '
        'Unit 3: Return -1.\n'
        '[DRY_RUN]: s=leetcode. '
        'Counts: l:1,e:3,t:1,c:1,o:1,d:1. First with count=1 is l at index=0.',
    
    'valid_anagram':
        '[INPUT_ANALYSIS]: Strings s, t. Check if t is anagram of s.\n'
        '[LOGIC_UNITS]: Unit 1: If len(s)!=len(t) return False. '
        'Unit 2: Count chars in s, decrement from t. '
        'Unit 3: If all counts zero, return True.\n'
        '[DRY_RUN]: s=anagram, t=nagaram. Lengths 7==7. Count a:3,n:1,g:1,r:1,m:1. '
        'Decrement with t: all zero. Return True.',
    
    'str_str':
        '[INPUT_ANALYSIS]: haystack, needle. Return index of first occurrence of needle in haystack.\n'
        '[LOGIC_UNITS]: Unit 1: Loop i from 0 to len(haystack)-len(needle). '
        'Unit 2: If haystack[i:i+len(needle)]==needle, return i. '
        'Unit 3: Return -1.\n'
        '[DRY_RUN]: haystack=sadbutsad, needle=sad. i=0: haystack[0:3]=sad==sad, return 0.',
    
    'length_of_last_word':
        '[INPUT_ANALYSIS]: String s with words and spaces. Return length of last word.\n'
        '[LOGIC_UNITS]: Unit 1: Trim trailing spaces. '
        'Unit 2: Find last space. '
        'Unit 3: Return length after last space.\n'
        '[DRY_RUN]: s=Hello World. Trim: Hello World. Last space at index 5. Length after = 5.',
    
    'longest_common_prefix':
        '[INPUT_ANALYSIS]: Array of strings. Find longest common prefix.\n'
        '[LOGIC_UNITS]: Unit 1: If empty return empty. Start with strs[0] as prefix. '
        'Unit 2: For each string, while it does not start with prefix, shorten prefix. '
        'Unit 3: Return prefix.\n'
        '[DRY_RUN]: strs=[flower,flow,flight]. prefix=flower. '
        'flow: prefix=flowe->flow. flight: prefix=flow->flo->fl. Return fl.',
    
    'majority_element':
        '[INPUT_ANALYSIS]: Array. Find element appearing more than n/2 times.\n'
        '[LOGIC_UNITS]: Unit 1: Boyer-Moore voting. candidate=None, count=0. '
        'Unit 2: For each num, if count==0 set candidate=num. '
        'Unit 3: If num==candidate count++, else count--. '
        'Unit 4: Return candidate.\n'
        '[DRY_RUN]: nums=[2,2,1,1,1,2,2]. count=0->candidate=2,count=1. '
        '2:count=2. 1:count=1. 1:count=0->candidate=1,count=1. 1:count=2. '
        '2:count=1. 2:count=2. Return 2.',
    
    'intersection_of_two_arrays':
        '[INPUT_ANALYSIS]: Two arrays. Return their intersection (unique elements).\n'
        '[LOGIC_UNITS]: Unit 1: Convert nums1 to set. '
        'Unit 2: Iterate nums2, if in set, add to result and remove from set. '
        'Unit 3: Return result list.\n'
        '[DRY_RUN]: nums1=[1,2,2,1], nums2=[2,2]. set1={1,2}. '
        'n=2 in set1: add to result [2], remove 2. Return [2].',
    
    'word_pattern':
        '[INPUT_ANALYSIS]: pattern string, string s. Check if s follows same pattern.\n'
        '[LOGIC_UNITS]: Unit 1: Split s into words. If length mismatch return False. '
        'Unit 2: Two maps: char->word and word->char. '
        'Unit 3: For each pair, check consistency, if mismatch return False. '
        'Unit 4: Return True.\n'
        '[DRY_RUN]: pattern=abba, s=dog cat cat dog. words=[dog,cat,cat,dog]. '
        'a->dog, dog->a. b->cat, cat->b. Consistent. Return True.',
    
    'two_sum_sorted':
        '[INPUT_ANALYSIS]: Sorted array, target. Find two numbers summing to target. 1-indexed.\n'
        '[LOGIC_UNITS]: Unit 1: Two pointers l=0, r=len-1. '
        'Unit 2: While l<r, compute sum. If sum==target return [l+1,r+1]. '
        'Unit 3: If sum<target l++, else r--.\n'
        '[DRY_RUN]: numbers=[2,7,11,15], target=9. l=0,r=3: sum=2+15=17>9 r=2. '
        'l=0,r=2: sum=2+11=13>9 r=1. l=0,r=1: sum=2+7=9==target return [1,2].',
    
    'is_subsequence':
        '[INPUT_ANALYSIS]: Strings s, t. Check if s is subsequence of t.\n'
        '[LOGIC_UNITS]: Unit 1: Two pointers i=0 for s, j=0 for t. '
        'Unit 2: While i<len(s) and j<len(t), if s[i]==t[j] advance i. '
        'Unit 3: Always advance j. Return i==len(s).\n'
        '[DRY_RUN]: s=abc, t=ahbgdc. i=0,j=0: a==a i=1. j=1: b!=h j=2. '
        'j=2: b==b i=2. j=3: c!=g j=4. j=4: c!=d j=5. j=5: c==c i=3. '
        'i=3==len(s)=3 Return True.',
    
    'fizzbuzz':
        '[INPUT_ANALYSIS]: Integer n. Return string array where multiples of 3=Fizz, 5=Buzz, both=FizzBuzz.\n'
        '[LOGIC_UNITS]: Unit 1: For i from 1 to n. '
        'Unit 2: If i%15==0 append FizzBuzz. '
        'Unit 3: Elif i%3==0 append Fizz. '
        'Unit 4: Elif i%5==0 append Buzz. '
        'Unit 5: Else append str(i). Return result.\n'
        '[DRY_RUN]: n=3. i=1:1, i=2:2, i=3:Fizz. Return [1,2,Fizz].',
    
    'power_of_three':
        '[INPUT_ANALYSIS]: Integer n. Check if power of three.\n'
        '[LOGIC_UNITS]: Unit 1: If n<=0 return False. '
        'Unit 2: While n%3==0, n//=3. '
        'Unit 3: Return n==1.\n'
        '[DRY_RUN]: n=27. 27%3==0 n=9. 9%3==0 n=3. 3%3==0 n=1. Return True.',
    
    'sqrt':
        '[INPUT_ANALYSIS]: Non-negative integer x. Return floor sqrt.\n'
        '[LOGIC_UNITS]: Unit 1: Binary search between 0 and x. '
        'Unit 2: While left<=right, mid=(left+right)//2. '
        'Unit 3: If mid*mid<=x and (mid+1)*(mid+1)>x return mid. '
        'Unit 4: If mid*mid<x left=mid+1 else right=mid-1.\n'
        '[DRY_RUN]: x=8. left=0,right=8,mid=4: 16>8 right=3. '
        'mid=1: 1<=8, 4>8 return 1? No check. mid=2: 4<=8, 9>8 Return 2.',
    
    'count_primes':
        '[INPUT_ANALYSIS]: Integer n. Count primes less than n.\n'
        '[LOGIC_UNITS]: Unit 1: Sieve of Eratosthenes. Array of size n all True. '
        'Unit 2: Mark 0,1 as False. For i from 2 to sqrt(n), if prime mark multiples False. '
        'Unit 3: Count True entries.\n'
        '[DRY_RUN]: n=10. Array size 10 all True. Mark 0,1 False. i=2: mark 4,6,8 False. '
        'i=3: mark 6,9 False. i=5: skip. Remaining True: 2,3,5,7. Return 4.',
    
    'roman_to_int':
        '[INPUT_ANALYSIS]: Roman numeral string. Convert to integer.\n'
        '[LOGIC_UNITS]: Unit 1: Map each char to value. '
        'Unit 2: Process left to right. If current < next, subtract current. '
        'Unit 3: Else add current.\n'
        '[DRY_RUN]: s=MCMXCIV. M=1000. C=100<M=1000 subtract 100: total=900+1000? '
        'Actually: M=1000, CM=900, XC=90, IV=4. Total=1994.',
    
    'climb_stairs':
        '[INPUT_ANALYSIS]: Integer n. Number of ways to climb n stairs taking 1 or 2 steps.\n'
        '[LOGIC_UNITS]: Unit 1: Fibonacci sequence. DP: f(n)=f(n-1)+f(n-2). '
        'Unit 2: Base: n<=2 return n. '
        'Unit 3: Iterative a=1,b=2, for i in 3..n: a,b=b,a+b. Return b.\n'
        '[DRY_RUN]: n=4. a=1,b=2. i=3: a=2,b=3. i=4: a=3,b=5. Return 5.',
    
    'hamming_weight':
        '[INPUT_ANALYSIS]: Integer n. Count 1 bits in binary representation.\n'
        '[LOGIC_UNITS]: Unit 1: count=0. While n: count+=n&1, n>>=1. '
        'Unit 2: Or use n&=(n-1) trick to clear lowest set bit.\n'
        '[DRY_RUN]: n=11 (1011). count=0. 1011&1=1 count=1,n=101. '
        '101&1=1 count=2,n=10. 10&1=0 count=2,n=1. 1&1=1 count=3. Return 3.',
    
    'reverse_list':
        '[INPUT_ANALYSIS]: Linked list head. Reverse iteratively.\n'
        '[LOGIC_UNITS]: Unit 1: Three pointers: prev=None, curr=head. '
        'Unit 2: While curr: save next=curr.next, curr.next=prev. '
        'Unit 3: prev=curr, curr=next. Return prev.\n'
        '[DRY_RUN]: 1->2->3. prev=None, curr=1. next=2, 1->None. '
        'prev=1, curr=2. next=3, 2->1. prev=2, curr=3. next=None, 3->2. '
        'prev=3, curr=None. Return 3.',
    
    'fibonacci':
        '[INPUT_ANALYSIS]: Integer n. Return Fibonacci sequence up to n.\n'
        '[LOGIC_UNITS]: Unit 1: If n==0 return [0]. If n==1 return [0,1]. '
        'Unit 2: result=[0,1]. For i in range(2,n+1): result.append(result[-1]+result[-2]). '
        'Unit 3: Return result.\n'
        '[DRY_RUN]: n=5. result=[0,1]. i=2: add 1. i=3: add 2. i=4: add 3. i=5: add 5. '
        'Result=[0,1,1,2,3,5].',
    
    'factorial':
        '[INPUT_ANALYSIS]: Integer n. Compute n!.\n'
        '[LOGIC_UNITS]: Unit 1: If n<=1 return 1. '
        'Unit 2: result=1. For i in range(2,n+1): result*=i. '
        'Unit 3: Return result.\n'
        '[DRY_RUN]: n=5. result=1. i=2:2, i=3:6, i=4:24, i=5:120. Return 120.',
    
    'is_prime_fn':
        '[INPUT_ANALYSIS]: Integer n. Check if prime.\n'
        '[LOGIC_UNITS]: Unit 1: If n<=1 return False. If n<=3 return True. '
        'Unit 2: If n%2==0 or n%3==0 return False. '
        'Unit 3: Check divisors up to sqrt(n) using 6k±1 optimization.\n'
        '[DRY_RUN]: n=17. n%2!=0, n%3!=0. Check i=5: 5*5<=17, 17%5!=0. '
        'i=6: no. i=7: 7*7>17 stop. Return True.',
    
    'gcd_fn':
        '[INPUT_ANALYSIS]: Two integers. Return greatest common divisor.\n'
        '[LOGIC_UNITS]: Unit 1: Euclidean algorithm. '
        'Unit 2: While b: a, b = b, a % b. Return a.\n'
        '[DRY_RUN]: a=48, b=18. a=18,b=12. a=12,b=6. a=6,b=0. Return 6.',
    
    'is_palindrome_number':
        '[INPUT_ANALYSIS]: Integer x. Check if palindrome without converting to string.\n'
        '[LOGIC_UNITS]: Unit 1: If x<0 or (x%10==0 and x!=0) return False. '
        'Unit 2: Reverse half of number. '
        'Unit 3: While x>reversed: reversed=reversed*10+x%10, x//=10. '
        'Unit 4: Return x==reversed or x==reversed//10.\n'
        '[DRY_RUN]: x=121. x=1,reversed=12? Actually: x=121,reversed=0. '
        '121>0: reversed=1,x=12. 12>1: reversed=12,x=1. 1<12 stop. '
        'x=1, reversed//10=1, x==reversed//10. Return True.',
}

def strip_class(code):
    """Strip class wrapper."""
    lines = code.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('class '): continue
        if line.strip().startswith('def '):
            def_line = lines[i]
            def_indent = len(def_line) - len(def_line.lstrip())
            body_lines = []
            for j in range(i+1, len(lines)):
                l = lines[j]
                if not l.strip(): continue
                indent = len(l) - len(l.lstrip())
                if indent > def_indent:
                    body_lines.append(l[4:] if l.startswith('    ') else l)
                else:
                    break
            body = '\n'.join(body_lines).rstrip()
            m = re.match(r'def\s+(\w+)\(([^)]*)\)\s*.*:', def_line)
            if not m: return code
            fn_name, params = m.group(1), m.group(2)
            snake = re.sub(r'([A-Z])', r'_\1', fn_name).lower().lstrip('_')
            params_clean = re.sub(r'\bself\s*,\s*', '', params).strip()
            params_clean = re.sub(r'\bself\s*$', '', params_clean).strip()
            return f'def {snake}({params_clean}):\n{body}'
    return code

print('Building thinking model dataset...')

# Build from problem templates
sequences = []
for prob in PROBLEM_TEMPLATES:
    if not prob.get('test'): continue
    name = prob['name']
    solution = prob['solution']
    reasoning = REASONING.get(name)
    if not reasoning: continue
    
    # Normalize the solution
    norm, _ = normalize_variables(solution)
    lines = norm.strip().split('\n')
    sig = lines[0]
    body = '\n'.join(lines[1:])
    
    # Format: signature\n<think>reasoning</think>\nbody
    think_text = f'<think>\n{reasoning}\n</think>'
    full_text = f'{sig}\n{think_text}\n{body}'
    
    # Tokenize and encode
    tokens = tokenize(full_text)
    ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
    
    if len(ids) <= 2048:
        sequences.append(ids)
        print(f'  {name:30s} -> {len(ids)} tokens')
    else:
        print(f'  {name:30s} -> TOO LONG ({len(ids)} tokens)')

# Also add from data.jsonl with generic reasoning
data_path = '/home/edward/Desktop/python_dataset/leetcode/data.jsonl'
with open(data_path) as f:
    for i, line in enumerate(f):
        if i >= 500: break  # limit to 500 extra
        ex = json.loads(line)
        code = ex.get('code', '')
        if not code or 'def ' not in code: continue
        stripped = strip_class(code)
        if re.search(r'\bself\.', stripped): continue
        try:
            norm, _ = normalize_variables(stripped)
            lines = norm.strip().split('\n')
            sig = lines[0]
            body = '\n'.join(lines[1:])
            if not body.strip(): continue
            
            generic_reasoning = '[INPUT_ANALYSIS]: Standard function problem.\n'
            generic_reasoning += '[LOGIC_UNITS]: Implement the required algorithm.\n'
            generic_reasoning += '[DRY_RUN]: Test with sample inputs.\n'
            
            think_text = f'<think>\n{generic_reasoning}\n</think>'
            full_text = f'{sig}\n{think_text}\n{body}'
            
            tokens = tokenize(full_text)
            ids = [BOS_ID] + [_token_to_id.get(tk, 3) for tk in tokens] + [2]
            if len(ids) <= 2048:
                sequences.append(ids)
        except:
            pass

print(f'\nTotal unique: {len(sequences)}')

# Augment 5x
aug = list(sequences)
for seq in sequences:
    for _ in range(4):
        ns = [BOS_ID]
        for tid in seq[1:-1]:
            ns.append(tid)
        ns.append(2)
        if len(ns) <= 2048:
            aug.append(ns)

out_file = os.path.join(OUT_DIR, 'sequences_think.pkl')
with open(out_file, 'wb') as f:
    pickle.dump(aug, f)

total_tokens = sum(len(s) for s in aug)
print(f'\nSaved: {out_file}')
print(f'Total: {len(aug)} sequences ({len(sequences)} unique)')
print(f'Tokens: {total_tokens:,}, avg: {total_tokens//len(aug)}')

# Show a sample
print(f'\nSample:')
for seq in sequences[:1]:
    dec = t.decode(seq)
    print(dec[:300])
