#!/usr/bin/env python3
"""Start the training dashboard monitor and then launch training."""
import sys, os, time, signal, subprocess

SCRIPT_DIR = '/home/edward/桌面/llm_test/leetcode_small'
RUNDIR = os.path.join(SCRIPT_DIR, 'runs', 'pretrain_clean')

print("[setup] Starting monitor on port 8899...")

# Start monitor
monitor_proc = subprocess.Popen(
    [sys.executable, os.path.join(SCRIPT_DIR, 'monitor.py'),
     '--port', '8899', '--rundir', RUNDIR],
    cwd=SCRIPT_DIR,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
)

# Wait for it to start
import urllib.request
for i in range(10):
    try:
        urllib.request.urlopen('http://localhost:8899/api/progress', timeout=2)
        print("[setup] Monitor is live at http://localhost:8899")
        break
    except Exception:
        time.sleep(1)
else:
    print("[setup] Monitor may not have started yet, continuing anyway")

# Launch training
print("[setup] Starting training...")
train_cmd = [
    sys.executable, os.path.join(SCRIPT_DIR, 'train.py'),
    '--data', 'data/sequences_pretrain.pkl',
    '--n-embd', '576',
    '--n-layer', '14',
    '--n-head', '8',
    '--n-kv-head', '2',
    '--n-inner', '2304',
    '--n-steps', '5000',
    '--batch-size', '8',
    '--grad-accum', '4',
    '--lr', '3e-4',
    '--log-every', '100',
    '--eval-every', '500',
    '--out-dir', 'runs/pretrain_clean',
]
train_proc = subprocess.Popen(train_cmd, cwd=SCRIPT_DIR)

print(f"[setup] Training PID: {train_proc.pid}")
print(f"[setup] Monitor PID: {monitor_proc.pid}")
print(f"[setup] Dashboard: http://localhost:8899")

# Keep running and stream output
try:
    train_proc.wait()
except KeyboardInterrupt:
    print("\n[setup] Interrupted, stopping...")
    train_proc.terminate()
    monitor_proc.terminate()
