import os, json, re
from pathlib import Path
from datasets import load_dataset

out_dir = Path('/home/edward/Desktop/python_dataset/nemotron')
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / 'data.jsonl'
print('[DL] streaming nemotron...', flush=True)

ds = load_dataset('nvidia/Nemotron-SFT-Competitive-Programming-v2', split='competitive_coding_python', streaming=True)
count = 0
with open(out_file, 'w', encoding='utf-8') as f:
    for ex in ds:
        msgs = ex.get('messages', [])
        code_blocks = []
        for msg in msgs:
            if msg.get('role') == 'assistant':
                content = msg.get('content', '')
                pat = re.compile(r'```python\n(.*?)```', re.DOTALL)
                for m in pat.finditer(content):
                    code_blocks.append(m.group(1).strip())
        if code_blocks:
            code = '\n\n'.join(code_blocks)
            rec = {'source': 'nemotron', 'uuid': ex.get('uuid'), 'code': code}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            count += 1
        if count >= 2000:
            break
        if count % 200 == 0:
            print(f'  {count}...', flush=True)

print(f'[DL] nemotron -> {count} records', flush=True)
