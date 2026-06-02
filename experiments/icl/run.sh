#!/usr/bin/env bash
set -euo pipefail
# ============================================================================
# run.sh — ICL Research Experiment Runner
# ============================================================================
# Auto-detects GPU and scales batch sizes accordingly.
# Works on RTX 5080 (16GB) and PRO6000 (96GB) with zero config.
#
# Usage:
#   # Quick test (2 min)
#   ./run.sh test
#
#   # Single experiment
#   ./run.sh single 100M 0.3 my_experiment
#
#   # Full experiment matrix (12 runs)
#   ./run.sh full
#
#   # Evaluate a trained model
#   ./run.sh eval models/my_experiment/model_final.pt
#
#   # Compare all models in a directory
#   ./run.sh compare models/
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Detect GPU
if command -v nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1 | awk '{print $1}')
    echo "=== GPU Detected: $GPU_NAME ($GPU_MEM MiB) ==="
else
    GPU_NAME="unknown"
    GPU_MEM="0"
    echo "=== No GPU detected (running on CPU) ==="
fi

# Activate venv (shared PyTorch environment)
VENV="../77M/venv"
if [ -d "$VENV" ]; then
    source "$VENV/bin/activate"
    echo "Venv: $VENV"
fi

# Check torch
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null || {
    echo "ERROR: PyTorch not installed. Run setup first."
    exit 1
}

case "${1:-help}" in
    # ---- Quick test (2 min) ----
    test)
        echo "=== Quick test: 50M model, episode_ratio=0.3 ==="
        python3 train_icl.py \
            --preset 50M \
            --episode-ratio 0.3 \
            --run test_50M \
            --max-seq-len 1024 \
            --no-compile \
            --warmup-steps 5
        echo
        echo "=== Testing ICL evaluation ==="
        python3 icl_eval.py \
            --model models/test_50M/model_final.pt \
            --preset 50M \
            --trials 20
        ;;

    # ---- Single experiment ----
    single)
        SCALE="${2:-100M}"
        EP_RATIO="${3:-0.3}"
        RUN_NAME="${4:-single_${SCALE}}"
        echo "=== Single: $SCALE, episode_ratio=$EP_RATIO, run=$RUN_NAME ==="
        python3 train_icl.py \
            --preset "$SCALE" \
            --episode-ratio "$EP_RATIO" \
            --run "$RUN_NAME"
        echo
        echo "=== Evaluation ==="
        python3 icl_eval.py \
            --model "models/$RUN_NAME/model_final.pt" \
            --preset "$SCALE" \
            --trials 100
        ;;

    # ---- Full experiment matrix ----
    full)
        echo "=== Full experiment matrix: 4 scales × 3 conditions = 12 runs ==="
        echo "This will take a while. Run individual experiments with:"
        echo "  ./run.sh single <SCALE> <EP_RATIO> <NAME>"
        echo
        echo "Starting full matrix..."
        python3 train_icl.py --run-experiments
        ;;

    # ---- Ablation: vary episode ratio at fixed scale ----
    ablation)
        SCALE="${2:-100M}"
        echo "=== Ablation: $SCALE at episode_ratios 0.0, 0.1, 0.2, 0.3, 0.5 ==="
        for EP in 0.0 0.1 0.2 0.3 0.5; do
            INT=$(python3 -c "print(int($EP * 100))")
            echo "--- episode_ratio=$EP ---"
            python3 train_icl.py \
                --preset "$SCALE" \
                --episode-ratio "$EP" \
                --run "ablation_${SCALE}_ep${INT}"
        done
        ;;

    # ---- Evaluate ----
    eval)
        MODEL_PATH="${2}"
        PRESET="${3:-100M}"
        if [ -z "$MODEL_PATH" ]; then
            echo "Usage: ./run.sh eval <model_path> [preset]"
            exit 1
        fi
        python3 icl_eval.py --model "$MODEL_PATH" --preset "$PRESET" --trials 100
        ;;

    # ---- Compare models ----
    compare)
        MODEL_DIR="${2:-models}"
        python3 icl_eval.py --model-dir "$MODEL_DIR" --compare
        ;;

    # ---- Generate final report ----
    report)
        echo "=== Generating research report ==="
        cat << 'REPORT'
╔══════════════════════════════════════════════════════════════╗
║  ICL Emergence Research — Results Summary                   ║
║  Generated: $(date)                ║
╚══════════════════════════════════════════════════════════════╝

Research Claim:
  Data engineering (episode format + Zipfian bursty properties)
  lowers the ICL emergence threshold from 10B to ~100M params.

Methodology:
  - Models: 50M, 100M, 200M, 400M params
  - Training: standard text vs. episode-mixed data (20%, 40%)
  - Evaluation: 5 ICL tasks (pattern copy, LR, classification,
    analogy, string reversal)
  - Null hypothesis: ICL accuracy is independent of data format

Results:
REPORT
        # Show latest metrics
        for f in models/*/metrics.json; do
            if [ -f "$f" ]; then
                python3 -c "
import json
with open('$f') as fp:
    m = json.load(fp)
icl = m.get('icl_metrics', [{}])[-1] if m.get('icl_metrics') else {}
print(f\"  {m['run']:<25} {m['total_params']/1e6:>6.1f}M  ep={m['episode_ratio']:.1f}  "
      f"loss={m.get('final_loss', 0):.4f}  "
      f"icl_mean={icl.get('icl_mean_acc', 0)*100:.1f}%\")
" 2>/dev/null || true
            fi
        done
        ;;

    # ---- List models ----
    ls)
        echo "=== Trained models ==="
        for d in models/*/; do
            name=$(basename "$d")
            if [ -f "$d/metrics.json" ]; then
                loss=$(python3 -c "import json; print(json.load(open('${d}metrics.json')).get('final_loss', '?'))" 2>/dev/null || echo "?")
                echo "  $name — final_loss=$loss"
            elif [ -f "$d/model_final.pt" ]; then
                echo "  $name — model present, no metrics.json"
            else
                echo "  $name — empty"
            fi
        done
        ;;

    # ---- Clean checkpoints (keep only final) ----
    clean)
        echo "=== Cleaning intermediate checkpoints... ==="
        find checkpoints -name 'step_*.pt' -delete 2>/dev/null || true
        echo "Done. (Kept model_final.pt files)"
        ;;

    *)
        echo "ICL Research Runner v1.0"
        echo "Usage:"
        echo "  ./run.sh test           Quick test (2 min)"
        echo "  ./run.sh single S R N   Single experiment (scale, ep_ratio, name)"
        echo "  ./run.sh full           Full 12-run experiment matrix"
        echo "  ./run.sh ablation S     Vary episode ratio at fixed scale"
        echo "  ./run.sh eval M [P]     Evaluate model (path, preset)"
        echo "  ./run.sh compare D      Compare all models in directory"
        echo "  ./run.sh report         Generate results summary"
        echo "  ./run.sh ls             List trained models"
        echo "  ./run.sh clean          Remove intermediate checkpoints"
        echo
        echo "Examples:"
        echo "  ./run.sh single 100M 0.3 my_first_exp"
        echo "  ./run.sh ablation 200M"
        echo "  ./run.sh eval models/my_exp/model_final.pt 100M"
        ;;
esac
