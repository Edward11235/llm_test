#!/usr/bin/env python3
"""
download_all.py — Fetch 4 Python+English code datasets into {out_dir}/
1. leetcode/          newfacade/LeetCodeDataset
2. codeexercise/      RaagulQB/CodeExercise-Python-27k-llama-formatted
3. codeparrot/        codeparrot/codeparrot-clean (Python subset)
4. nemotron/          nvidia/Nemotron-SFT-Competitive-Programming-v2 (Python split)

Outputs one data.jsonl per dataset.
"""
import os, sys, json, argparse, re
from pathlib import Path

def download_leetcode(out_dir: Path):
    from datasets import load_dataset
    out_file = out_dir / "leetcode" / "data.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print("[DL] Loading newfacade/LeetCodeDataset ...", flush=True)
    ds = load_dataset("newfacade/LeetCodeDataset", split="train")
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for ex in ds:
            code = ex.get("completion") or ex.get("solution") or ex.get("code") or ""
            if len(code) > 20 and ("def " in code or "class " in code):
                f.write(json.dumps({"source": "leetcode", "code": code}, ensure_ascii=False) + "\n")
                count += 1
    print(f"[DL] leetcode -> {count} records", flush=True)


def download_codeexercise(out_dir: Path):
    from datasets import load_dataset
    out_file = out_dir / "codeexercise" / "data.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print("[DL] Loading CodeExercise-Python-27k (llama-formatted) ...", flush=True)
    ds = load_dataset("RaagulQB/CodeExercise-Python-27k-llama-formatted", split="train")
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for ex in ds:
            text = ex.get("text", "")
            # Extract python code from ```python ... ```
            m = re.search(r"```python\n(.*?)```", text, re.DOTALL)
            if m:
                code = m.group(1).strip()
                if len(code) > 20:
                    rec = {"source": "codeexercise", "instruction": ex.get("Instruction", ""), "code": code}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
    print(f"[DL] codeexercise -> {count} records", flush=True)


def download_codeparrot(out_dir: Path, n=5000):
    from datasets import load_dataset
    out_file = out_dir / "codeparrot" / "data.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DL] Loading codeparrot-clean Python subset (n={n}) ...", flush=True)
    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for ex in ds:
            content = ex.get("content", "") or ex.get("code", "")
            if not content or len(content) < 30:
                continue
            if "def " in content or "import " in content or "class " in content:
                f.write(json.dumps({"source": "codeparrot", "code": content}, ensure_ascii=False) + "\n")
                count += 1
                if count >= n:
                    break
                if count % 1000 == 0:
                    print(f"  {count}...", flush=True)
    print(f"[DL] codeparrot -> {count} records", flush=True)


def download_nemotron(out_dir: Path):
    from datasets import load_dataset
    out_file = out_dir / "nemotron" / "data.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print("[DL] Loading nemotron competitive_coding_python ...", flush=True)
    ds = load_dataset("nvidia/Nemotron-SFT-Competitive-Programming-v2", split="competitive_coding_python")
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for ex in ds:
            msgs = ex.get("messages", [])
            code_blocks = []
            for msg in msgs:
                if msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    # Extract code from markdown blocks
                    for m in re.finditer(r"```python\n(.*?)```", content, re.DOTALL):
                        code_blocks.append(m.group(1).strip())
            if code_blocks:
                code = "\n\n".join(code_blocks)
                rec = {"source": "nemotron", "uuid": ex.get("uuid"), "code": code}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
    print(f"[DL] nemotron -> {count} records", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path.home() / "Desktop" / "python_dataset"))
    parser.add_argument("--dataset", choices=["leetcode", "codeexercise", "codeparrot", "nemotron", "all"], default="all")
    parser.add_argument("--cp-n", type=int, default=5000)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = {
        "leetcode": lambda: download_leetcode(out_dir),
        "codeexercise": lambda: download_codeexercise(out_dir),
        "codeparrot": lambda: download_codeparrot(out_dir, args.cp_n),
        "nemotron": lambda: download_nemotron(out_dir),
    }
    todo = list(tasks.keys()) if args.dataset == "all" else [args.dataset]
    for name in todo:
        try:
            tasks[name]()
        except Exception as e:
            print(f"[DL] ERROR {name}: {e}", flush=True)
    print("\n[DL] Summary:")
    for p in sorted(out_dir.iterdir()):
        if p.is_dir():
            f = p / "data.jsonl"
            if f.exists():
                n = sum(1 for _ in open(f, encoding="utf-8"))
                print(f"  {p.name:20s} {n:6d} records", flush=True)


if __name__ == "__main__":
    main()
