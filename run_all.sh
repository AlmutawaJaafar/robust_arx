#!/bin/bash
# run_all.sh - one-click pipeline for robust ARX experiments
#
# Usage:
#   bash run_all.sh           # quick (about 30 seconds)
#   bash run_all.sh --full    # full paper (about 10 minutes)

set -e  # exit on any error

QUICK_FLAG="--quick"
if [ "$1" = "--full" ]; then
    QUICK_FLAG=""
    echo "=== Running FULL paper experiments (approx 10 minutes) ==="
else
    echo "=== Running QUICK smoke test (approx 30 seconds) ==="
    echo "    Use 'bash run_all.sh --full' for full paper experiments"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "=== Step 1/4: Module self-tests ==="
python3 data_generation.py    > /dev/null 2>&1 && echo "  data_generation.py    OK"
python3 baseline_methods.py   > /dev/null 2>&1 && echo "  baseline_methods.py   OK"
python3 proposed_method.py    > /dev/null 2>&1 && echo "  proposed_method.py    OK"

echo ""
echo "=== Step 2/4: Main synthetic experiments ==="
python3 experiments.py --all $QUICK_FLAG

echo ""
echo "=== Step 3/4: Real-data and theoretical validation ==="
python3 real_data_experiments.py --dataset both $QUICK_FLAG || true
python3 theoretical_validation.py --all $QUICK_FLAG

echo ""
echo "=== Step 4/4: Generating EPS figures ==="
python3 plotting.py --all

echo ""
echo "=== Done ==="
echo "  Results saved to: $SCRIPT_DIR/results/"
echo "  Figures saved to: $SCRIPT_DIR/figures/"
ls -1 "$SCRIPT_DIR/figures/" | grep '\.eps$' | sed 's/^/    /'
