#!/usr/bin/env bash
set -euo pipefail

# Run full hyperparameter + 3-seed sweep across all datasets and all 10 models inside Docker (RTX 5090).
# Usage:
#   ./scripts/run_all_experiments.sh
#   ./scripts/run_all_experiments.sh --datasets corr_neg imbalanced_pr --epochs 15

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p experiments/runs
LOG_FILE="experiments/runs/sweep_$(date +%Y%m%d_%H%M%S).log"

echo "Logging to ${LOG_FILE}"
docker compose run -T --rm --user "$(id -u):$(id -g)" app \
  python -m scripts.run_sweep "$@" 2>&1 | tee "${LOG_FILE}"
