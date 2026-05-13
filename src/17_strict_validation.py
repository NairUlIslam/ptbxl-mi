import polars as pl
import sys
import logging
from pathlib import Path
import hashlib
import numpy as np
from sklearn.metrics import roc_auc_score

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import (
    load_data,
    engineer_targets,
    MI_CODES,
    ANATOMIC_MI_CODES,
    INJURY_PATTERN_CODES,
    ANTERIOR_SEPTAL_MI_CODES,
    INFERIOR_MI_CODES,
    LATERAL_MI_CODES,
    POSTERIOR_INFEROPOSTERIOR_MI_CODES,
    parse_scp_codes,
)
from src.pipeline_master import get_current_code_fingerprint, get_current_data_fingerprint

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)
DEFAULT_RUN_NAME = "Benchmark_Canonical"
DEFAULT_TARGET = "target_MI"
CURRENT_CODE_FINGERPRINT = None
CURRENT_DATA_FINGERPRINT = None

TARGET_CODESETS = {
    "target_MI": MI_CODES,
    "anatomic_MI": ANATOMIC_MI_CODES,
    "injury_pattern_MI": INJURY_PATTERN_CODES,
    "anterior_septal_MI": ANTERIOR_SEPTAL_MI_CODES,
    "inferior_MI": INFERIOR_MI_CODES,
    "lateral_MI": LATERAL_MI_CODES,
    "posterior_inferoposterior_MI": POSTERIOR_INFEROPOSTERIOR_MI_CODES,
}

ARTIFACT_METADATA_COLUMNS = [
    "Run",
    "Target",
    "Artifact_Suffix",
    "Code_Fingerprint",
    "Data_Fingerprint",
    "Requested_Split_Strategy",
    "Split_Strategy",
    "Requested_Random_State",
    "Split_Search_Attempts",
    "Split_Selection_Status",
    "Train_Cohort_SHA256",
    "Train_Cohort_N",
    "Val_Cohort_SHA256",
    "Val_Cohort_N",
    "Test_Cohort_SHA256",
    "Test_Cohort_N",
]


def _optional_int_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    text = str(value).strip()
    if text == "" or text.lower() == "none":
        return ""
    try:
        return str(int(float(text)))
    except Exception:
        return text


def _artifact_stem(run_name: str, target_col: str, artifact_suffix: str | None = None) -> str:
    stem = f"{run_name.lower()}_{target_col}"
    if artifact_suffix is None:
        return stem
    suffix = str(artifact_suffix).strip().replace(" ", "_")
    if not suffix:
        return stem
    return f"{stem}_{suffix}"


def get_target_likelihood(scp_str, code_set):
    if scp_str is None:
        return 0.0
    d = parse_scp_codes(scp_str)
    max_like = 0.0
    for k, v in d.items():
        if k in code_set:
            max_like = max(max_like, v)
    return max_like


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return hashlib.sha256("|".join(ecg_ids).encode("utf-8")).hexdigest()


def _current_data_fingerprint() -> str:
    return str(CURRENT_DATA_FINGERPRINT or get_current_data_fingerprint())


def _current_code_fingerprint() -> str:
    return str(CURRENT_CODE_FINGERPRINT or get_current_code_fingerprint())


def _single_metadata_value(df: pl.DataFrame, col: str):
    if col not in df.columns:
        raise ValueError(f"Prediction artifact is missing required metadata column '{col}'.")
    vals = df[col].drop_nulls().unique().to_list()
    if len(vals) != 1:
        raise ValueError(f"Prediction artifact column '{col}' must contain exactly one unique non-null value.")
    return vals[0]


def _validate_prediction_artifact(
    df_pred: pl.DataFrame,
    pred_path: Path,
    run_name: str,
    target_col: str,
    artifact_suffix: str | None = None,
) -> None:
    required_cols = {"ecg_id", f"prob_{target_col}", *ARTIFACT_METADATA_COLUMNS}
    missing = sorted(required_cols - set(df_pred.columns))
    if missing:
        raise ValueError(
            f"Prediction artifact {pred_path.name} is missing required columns: {missing}"
        )

    dup_count = df_pred.group_by("ecg_id").len().filter(pl.col("len") > 1).height
    if dup_count > 0:
        raise ValueError(
            f"Prediction artifact {pred_path.name} has {dup_count} duplicated ecg_id values."
        )

    artifact_run = str(_single_metadata_value(df_pred, "Run"))
    artifact_target = str(_single_metadata_value(df_pred, "Target"))
    artifact_suffix_value = str(_single_metadata_value(df_pred, "Artifact_Suffix"))
    artifact_code_fp = str(_single_metadata_value(df_pred, "Code_Fingerprint"))
    artifact_data_fp = str(_single_metadata_value(df_pred, "Data_Fingerprint"))
    artifact_requested_split = str(_single_metadata_value(df_pred, "Requested_Split_Strategy"))
    artifact_split_strategy = str(_single_metadata_value(df_pred, "Split_Strategy"))
    artifact_requested_random_state = _optional_int_str(_single_metadata_value(df_pred, "Requested_Random_State"))
    artifact_split_search_attempts = int(_single_metadata_value(df_pred, "Split_Search_Attempts"))
    artifact_split_selection_status = str(_single_metadata_value(df_pred, "Split_Selection_Status"))
    artifact_train_sha = str(_single_metadata_value(df_pred, "Train_Cohort_SHA256"))
    artifact_train_n = int(_single_metadata_value(df_pred, "Train_Cohort_N"))
    artifact_val_sha = str(_single_metadata_value(df_pred, "Val_Cohort_SHA256"))
    artifact_val_n = int(_single_metadata_value(df_pred, "Val_Cohort_N"))
    artifact_sha = str(_single_metadata_value(df_pred, "Test_Cohort_SHA256"))
    artifact_n = int(_single_metadata_value(df_pred, "Test_Cohort_N"))

    if artifact_run != run_name:
        raise ValueError(
            f"Prediction artifact run mismatch: expected '{run_name}', found '{artifact_run}'."
        )
    if artifact_target != target_col:
        raise ValueError(
            f"Prediction artifact target mismatch: expected '{target_col}', found '{artifact_target}'."
        )
    expected_suffix = "" if artifact_suffix is None else str(artifact_suffix).strip()
    if artifact_suffix_value != expected_suffix:
        raise ValueError(
            f"Prediction artifact suffix mismatch: expected '{expected_suffix}', found '{artifact_suffix_value}'."
        )
    if not artifact_requested_split:
        raise ValueError("Prediction artifact is missing Requested_Split_Strategy metadata.")
    if not artifact_split_strategy:
        raise ValueError("Prediction artifact is missing Split_Strategy metadata.")
    if artifact_split_strategy == "target_aware_grouped" and not artifact_requested_random_state:
        raise ValueError("Prediction artifact is missing Requested_Random_State for a target-aware grouped split.")
    if artifact_split_search_attempts < 0:
        raise ValueError("Prediction artifact has invalid Split_Search_Attempts metadata.")
    if not artifact_split_selection_status:
        raise ValueError("Prediction artifact is missing Split_Selection_Status metadata.")
    if not artifact_train_sha or artifact_train_n <= 0:
        raise ValueError("Prediction artifact is missing train cohort provenance metadata.")
    if not artifact_val_sha or artifact_val_n <= 0:
        raise ValueError("Prediction artifact is missing validation cohort provenance metadata.")

    actual_sha = _cohort_sha_from_ids(df_pred["ecg_id"].to_list())
    if artifact_sha != actual_sha:
        raise ValueError(
            f"Prediction artifact cohort SHA mismatch: metadata={artifact_sha}, actual={actual_sha}."
        )
    if artifact_n != df_pred.height:
        raise ValueError(
            f"Prediction artifact row-count mismatch: metadata={artifact_n}, actual={df_pred.height}."
        )

    current_code_fingerprint = _current_code_fingerprint()
    if artifact_code_fp != current_code_fingerprint:
        raise ValueError(
            "Prediction artifact was produced by different pipeline code "
            f"(artifact={artifact_code_fp}, current={current_code_fingerprint}). "
            "Strict validation refuses to score stale predictions."
        )
    current_data_fingerprint = _current_data_fingerprint()
    if artifact_data_fp != current_data_fingerprint:
        raise ValueError(
            "Prediction artifact was produced against different input data files "
            f"(artifact={artifact_data_fp}, current={current_data_fingerprint}). "
            "Strict validation refuses to score stale predictions."
        )


def _safe_binary_auc(df_eval: pl.DataFrame, target_col: str, prob_col: str, context: str) -> tuple[float, int, float]:
    y_true = df_eval[target_col].cast(pl.Float64, strict=False).to_numpy()
    y_prob = df_eval[prob_col].cast(pl.Float64, strict=False).to_numpy()
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    valid_n = int(valid.sum())
    coverage = float(valid_n / len(y_true)) if len(y_true) > 0 else np.nan
    if valid_n == 0:
        raise ValueError(f"{context}: no finite label/probability pairs available for AUROC.")

    y_true_valid = y_true[valid].astype(int)
    y_prob_valid = y_prob[valid]
    if np.unique(y_true_valid).size < 2:
        raise ValueError(f"{context}: AUROC undefined because only one class remains after finite-value filtering.")
    return float(roc_auc_score(y_true_valid, y_prob_valid)), valid_n, coverage

def run_strict_validation(
    run_name: str = DEFAULT_RUN_NAME,
    target_col: str = DEFAULT_TARGET,
    artifact_suffix: str | None = None,
):
    logger.info("--- Strict Validation (Defense for IEEE JBHI) ---")
    if target_col not in TARGET_CODESETS:
        raise ValueError(
            f"Strict validation currently supports binary targets only: {sorted(TARGET_CODESETS)}. "
            f"Received {target_col}."
        )
    
    # 1. Load Predictions
    pred_path = project_root / "results" / f"predictions_{_artifact_stem(run_name, target_col, artifact_suffix=artifact_suffix)}.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"No predictions found at {pred_path}. Run pipeline_master.py first.")

    df_pred = pl.read_csv(pred_path)
    logger.info(f"Loaded {df_pred.height} predictions.")
    _validate_prediction_artifact(
        df_pred,
        pred_path=pred_path,
        run_name=run_name,
        target_col=target_col,
        artifact_suffix=artifact_suffix,
    )
    
    # 2. Load Ground Truth & Likelihoods
    df_base = load_data()
    df_base = engineer_targets(df_base)
    
    # Compute likelihoods
    # We only care about the rows in predictions (Test Split)
    # Join on ecg_id
    df_merged = df_pred.join(df_base, on="ecg_id", how="left")
    if df_merged.height != df_pred.height:
        raise ValueError(
            f"Join row-count mismatch after attaching labels: pred={df_pred.height}, merged={df_merged.height}."
        )
    unmatched_n = df_merged.filter(pl.col(target_col).is_null() | pl.col("scp_codes").is_null()).height
    if unmatched_n > 0:
        raise ValueError(
            f"Strict validation could not recover labels/SCP codes for {unmatched_n} prediction rows."
        )
    
    # Extract likelihood map
    # This might be slow in pure python lambda, but fine for 2k rows
    code_set = TARGET_CODESETS[target_col]
    lik_list = [get_target_likelihood(r, code_set) for r in df_merged["scp_codes"].to_list()]
    
    df_merged = df_merged.with_columns(
        pl.Series(name="target_likelihood", values=lik_list)
    )
    
    # 3. Evaluation
    prob_col = f"prob_{target_col}"
    if prob_col not in df_merged.columns:
        raise ValueError(f"Expected probability column '{prob_col}' in {pred_path.name}.")
    
    # Global Metric (Baseline)
    global_auc, global_valid_n, global_coverage = _safe_binary_auc(
        df_merged,
        target_col=target_col,
        prob_col=prob_col,
        context="baseline cohort",
    )
    logger.info(f"\nBaseline AUROC (All Labels): {global_auc:.4f}")
    logger.info(
        f"Baseline finite probability coverage: {global_valid_n}/{df_merged.height} "
        f"({global_coverage:.1%})"
    )
    
    # 4. Strict Subset
    # Definition: Target is 0 OR Target is 1 with high confidence for the
    # active endpoint. This drops only weak positives for the same code set.
    
    mask_strict = (df_merged[target_col] == 0) | (df_merged["target_likelihood"] >= 80)
    
    df_strict = df_merged.filter(mask_strict)
    
    dropped_count = df_merged.height - df_strict.height
    pos_total = int((df_merged[target_col] == 1).sum())
    pos_strict = int((df_strict[target_col] == 1).sum())
    pos_retained = (pos_strict / pos_total) if pos_total > 0 else 0.0

    logger.info(f"Dropped {dropped_count} weak positives (target likelihood < 80).")
    logger.info(f"Positive retention under strict filter: {pos_strict}/{pos_total} ({pos_retained:.1%})")
    
    strict_auc, strict_valid_n, strict_coverage = _safe_binary_auc(
        df_strict,
        target_col=target_col,
        prob_col=prob_col,
        context="strict subset",
    )
    logger.info(f"Strict AUROC (High Confidence): {strict_auc:.4f}")
    logger.info(
        f"Strict finite probability coverage: {strict_valid_n}/{df_strict.height} "
        f"({strict_coverage:.1%})"
    )
    
    # 5. Analysis
    delta = strict_auc - global_auc
    logger.info(f"\nDelta: {delta:+.4f}")
    
    logger.info("\nInterpretation:")
    logger.info("This is a selected-subset stress test, not a like-for-like replacement for the baseline AUROC.")
    logger.info("Filtering out weak positives changes case mix and usually makes the retained task easier.")
    if delta > 0:
        logger.info("A positive delta is consistent with higher separability among high-confidence positives.")
        logger.info("It is not proof that baseline errors are caused only by label ambiguity.")
    elif delta < 0:
        logger.info("A negative delta means performance does not improve on the selected high-confidence subset.")
        logger.info("That weakens any claim that ambiguity alone explains baseline errors.")
    else:
        logger.info("A near-zero delta suggests the strict subset is not materially easier than the baseline cohort.")

if __name__ == "__main__":
    run_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN_NAME
    target_col = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TARGET
    artifact_suffix = sys.argv[3] if len(sys.argv) > 3 else None
    run_strict_validation(run_name=run_name, target_col=target_col, artifact_suffix=artifact_suffix)
