#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON:-python3}"

STRICT_VALIDATION_RUNS=(
  "Benchmark_Canonical"
  "Rigorous_CanonicalAblation"
  "Benchmark_Paired"
  "Rigorous_AblationOnly"
  "Rigorous_Full"
)
STRICT_VALIDATION_TARGETS=(
  "target_MI"
  "anatomic_MI"
  "injury_pattern_MI"
  "anterior_septal_MI"
  "inferior_MI"
  "lateral_MI"
  "posterior_inferoposterior_MI"
)

REQUIRED_FILES=(
  "ptbxl_database.csv"
  "features/12sl_features.csv"
  "features/unig_features.csv"
  "features/ecgdeli_features.csv"
)

for path in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required project-root data file: $path" >&2
    exit 1
  fi
done

# Create logs and models directory if they don't exist
mkdir -p logs
mkdir -p models
mkdir -p results

export ECG_PIPELINE_JOBS="${ECG_PIPELINE_JOBS:-4}"
export ECG_EBM_N_JOBS="${ECG_EBM_N_JOBS:-$ECG_PIPELINE_JOBS}"
export ECG_GROUPED_STABILITY_SEED_START="${ECG_GROUPED_STABILITY_SEED_START:-42}"
export ECG_GROUPED_STABILITY_SEED_COUNT="${ECG_GROUPED_STABILITY_SEED_COUNT:-10}"

# Generate a timestamp for the log files
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
FULL_LOG="logs/full_pipeline_$TIMESTAMP.log"

echo "=====================================" | tee -a "$FULL_LOG"
echo "  Starting ECG MI Morphology Pipeline" | tee -a "$FULL_LOG"
echo "  Timestamp: $TIMESTAMP              " | tee -a "$FULL_LOG"
echo "  Python: $PYTHON_BIN                " | tee -a "$FULL_LOG"
echo "  ECG_PIPELINE_JOBS: $ECG_PIPELINE_JOBS" | tee -a "$FULL_LOG"
echo "  ECG_EBM_N_JOBS: $ECG_EBM_N_JOBS" | tee -a "$FULL_LOG"
echo "  Grouped Seeds: start=$ECG_GROUPED_STABILITY_SEED_START count=$ECG_GROUPED_STABILITY_SEED_COUNT" | tee -a "$FULL_LOG"
echo "=====================================" | tee -a "$FULL_LOG"

echo "[0/11] Refreshing Run Manifest..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/pipeline_manifest.py" write 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[1/11] Running Zero-Train Audit..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/14_zero_train_audit.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[2/11] Running Preflight Check..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/15_preflight_check.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[3/11] Running Deep Data Audit..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/16_deep_data_audit.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[4/11] Executing Pipeline Master (Training & Evaluation)..." | tee -a "$FULL_LOG"
# Note: pipeline_master.py executes the full sequential training across all targets.
# The internal master logger also saves specific run_master_{timestamp}.log files natively.
"$PYTHON_BIN" "$SCRIPT_DIR/src/pipeline_master.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[5/11] Running Rigorous Ablation Helper..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/12_rigorous_ablation.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[6/11] Running Strict Validation Sweeps..." | tee -a "$FULL_LOG"
for run_name in "${STRICT_VALIDATION_RUNS[@]}"; do
  for target_name in "${STRICT_VALIDATION_TARGETS[@]}"; do
    echo "  - Strict Validation: run=${run_name} target=${target_name}" | tee -a "$FULL_LOG"
    "$PYTHON_BIN" "$SCRIPT_DIR/src/17_strict_validation.py" "$run_name" "$target_name" 2>&1 | tee -a "$FULL_LOG"
  done
done

echo "" | tee -a "$FULL_LOG"
echo "[7/11] Running Grouped Seed Stability Study..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/19_grouped_seed_stability.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[8/11] Running Supplementary Fairness Comparison..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/pipeline_fairness_analysis.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[9/11] Building Supplementary Support Tables..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/compute_support.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[10/11] Generating Defensibility Report..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/18_defensibility_report.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[11/11] Generating Shape-Function Figures..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/20_plot_shape_functions.py" 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "[post] Refreshing Run Manifest..." | tee -a "$FULL_LOG"
"$PYTHON_BIN" "$SCRIPT_DIR/src/pipeline_manifest.py" write 2>&1 | tee -a "$FULL_LOG"

echo "" | tee -a "$FULL_LOG"
echo "=====================================" | tee -a "$FULL_LOG"
echo "  Pipeline Execution Complete!       " | tee -a "$FULL_LOG"
echo "  Full log saved to: $FULL_LOG       " | tee -a "$FULL_LOG"
echo "  Extracted models saved in /models  " | tee -a "$FULL_LOG"
echo "  Primary and supplementary results in /results" | tee -a "$FULL_LOG"
echo "  Shape-function figures in /results/shape_functions" | tee -a "$FULL_LOG"
echo "=====================================" | tee -a "$FULL_LOG"
