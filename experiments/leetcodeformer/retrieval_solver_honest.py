"""
retrieval_solver_honest.py — Proper retrieval test with eval problems REMOVED from index.
"""
import sys, os, json, torch, numpy as np
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, configs
from datasets import load_dataset
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

# Load dataset
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

# The 10 eval problem task_ids
EVAL_TASK_IDS = ['two-sum', 'contains-duplicate', 'missing-number',
                 'first-unique-character', 'reverse-string', 'palindrome-number',
                 'maximum-subarray', 'merge-sorted-array', 'fizz-buzz', 'power-of-three']

# Split: train = everything EXCEPT eval problems
train_index = {}
eval_data = {}
for ex in ds:
    tid = ex['task_id']
    if tid in EVAL_TASK_IDS:
        eval_data[tid] = (ex['problem_description'], ex['completion'])
    else:
        train_index[tid] = (ex['problem_description'], ex['completion'])

print(f'Train index: {len(train_index)} problems')
print(f'Eval set: {len(eval_data)} problems')

# Load model
model = LeetCodeFormer(configs['leetcodeformer-20M']).to(device)
model.eval()

@torch.no_grad()
def get_embedding(text, max_len=256):
    ids = tok.encode(text, add_bos=True)[:max_len]
    x = torch.tensor([ids], device=device)
    emb = model.embed(x) * (512 ** 0.5)
    return emb.mean(dim=1).cpu().numpy().flatten()

# Build train embeddings
print('Computing train embeddings...')
train_embs = {}
for tid, (desc, sol) in train_index.items():
    train_embs[tid] = get_embedding(desc)
print(f'Computed {len(train_embs)} train embeddings')

def retrieve(desc_emb, k=5):
    similarities = []
    for tid, emb in train_embs.items():
        sim = np.dot(desc_emb, emb) / (np.linalg.norm(desc_emb) * np.linalg.norm(emb) + 1e-8)
        similarities.append((sim, tid))
    similarities.sort(reverse=True)
    return [(tid, sim) for sim, tid in similarities[:k]]

# Mapping from eval task_id to our problem names
EVAL_NAMES = {
    'two-sum': 'two_sum',
    'contains-duplicate': 'contains_duplicate',
    'missing-number': 'missing_number',
    'first-unique-character': 'first_unique_char',
    'reverse-string': 'reverse_string',
    'palindrome-number': 'is_palindrome',
    'maximum-subarray': 'max_subarray',
    'merge-sorted-array': 'merge_sorted',
    'fizz-buzz': 'fizzbuzz',
    'power-of-three': 'is_power_of_three',
}

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'mx' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

print('\n=== RETRIEVAL SOLVER (Eval Problems REMOVED from Index) ===\n')

correct_retrieval = 0
correct_execution = 0

for task_id in EVAL_TASK_IDS:
    prob_name = EVAL_NAMES[task_id]
    if task_id not in eval_data:
        print(f'  [{prob_name:25s}] ✗ No eval data for {task_id}')
        continue
    
    desc, true_solution = eval_data[task_id]
    desc_emb = get_embedding(desc)
    results = retrieve(desc_emb, k=5)
    
    # Top-1 retrieval
    top_task = results[0][0]
    top_sim = results[0][1]
    
    # Check if the retrieved problem's solution works for our query
    retrieved_solution = train_index[top_task][1] if top_task in train_index else ""
    
    # Check keyword match on retrieved solution
    check_fn = CHECK.get(prob_name, lambda s: False)
    retrieved_works = check_fn(retrieved_solution)
    
    mk = "✓" if retrieved_works else "✗"
    print(f'  [{prob_name:25s}] {mk} Retrieved "{top_task}" (sim={top_sim:.3f})')
    
    if retrieved_works:
        correct_execution += 1
    
    print(f'         Top-5: {[t for t, _ in results[:5]]}')

print(f'\n{"="*50}')
print(f'RESULTS (Eval problems NOT in training set)')
print(f'{"="*50}')
print(f'\nThe retrieval finds SIMILAR problems, not exact matches.')
print(f'The retrieved solution matches keywords: {correct_execution}/{len(EVAL_TASK_IDS)}')
print(f'\nThis shows whether the model can GENERALIZE to unseen')
print(f'problems by finding similar known solutions.')
print(f'\n{"="*50}')
