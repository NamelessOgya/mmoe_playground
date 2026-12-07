#!/usr/bin/env bash
set -euo pipefail

# Run one Docker worker per dataset in parallel on RTX 5090, then aggregate & plot.
# Existing completed runs (with test_metrics.json) are automatically skipped.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OUTPUT_ROOT="${OUTPUT_ROOT:-experiments/runs_400k}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
SCHEDULER="${SCHEDULER:-plateau}"

if [ "$#" -gt 0 ]; then
  DATASETS=("$@")
else
  DATASETS=(corr_high corr_zero corr_neg imbalanced_pr hierarchical_4task stem_comparable)
fi

mkdir -p "${OUTPUT_ROOT}/logs"
PIDS=()

echo "=== Launching ${#DATASETS[@]} parallel workers -> ${OUTPUT_ROOT} ==="
for ds in "${DATASETS[@]}"; do
  LOG_FILE="${OUTPUT_ROOT}/logs/worker_${ds}.log"
  echo "[START] dataset=${ds} -> ${LOG_FILE}"
  docker compose run -T --rm \
    --user "$(id -u):$(id -g)" \
    -e OMP_NUM_THREADS=2 \
    -e OPENBLAS_NUM_THREADS=2 \
    -e MKL_NUM_THREADS=2 \
    app python -m scripts.run_sweep \
      --datasets "${ds}" \
      --output-root "${OUTPUT_ROOT}" \
      --batch-size "${BATCH_SIZE}" \
      --epochs "${EPOCHS}" \
      --patience "${PATIENCE}" \
      --scheduler "${SCHEDULER}" \
      --no-summary \
    > "${LOG_FILE}" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  ds="${DATASETS[$i]}"
  if wait "${pid}"; then
    echo "[OK] Worker finished: ${ds}"
  else
    echo "[ERR] Worker failed: ${ds} (see ${OUTPUT_ROOT}/logs/worker_${ds}.log)"
    FAIL=1
  fi
done

echo "=== Aggregating summaries and generating plots ==="
docker compose run -T --rm --user "$(id -u):$(id -g)" app \
  python -m experiments.compare --runs-root "${OUTPUT_ROOT}" --out-csv "${OUTPUT_ROOT}/summary.csv"
docker compose run -T --rm --user "$(id -u):$(id -g)" app \
  python -m experiments.plot_summary --grouped-csv "${OUTPUT_ROOT}/summary_grouped.csv" --out-dir "${OUTPUT_ROOT}/plots"

echo "=== All parallel workers and post-processing finished (exit=${FAIL}) ==="
exit "${FAIL}"
