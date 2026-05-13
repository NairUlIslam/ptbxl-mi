import sys
from pathlib import Path
import logging
import datetime
import time
import tempfile
import hashlib
import polars as pl
import numpy as np

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import (
    load_data,
    engineer_targets,
    get_split_with_coverage_details,
    validate_splits,
)
from src.pipeline_trainer import get_feature_lists, train_ebm, impute_morph_absence
from src.pipeline_auditor import calculate_global_metrics, audit_fairness, audit_sex_fpr_gap
from src.pipeline_binary_utils import (
    build_harmonized_selection_frame,
    finalize_binary_decisions,
    harmonize_feature_matrices,
)
from src.pipeline_master import get_current_code_fingerprint, get_current_data_fingerprint

logger = logging.getLogger(__name__)
_LOGGING_CONFIGURED = False
FEATURE_FAMILY_SUFFIXES = {
    "12SL": ("_unig", "_deli"),
    "Uni-G": ("_unig",),
    "ECG-Deli": ("_deli",),
}


def _build_log_file(prefix: str, timestamp: str) -> tuple[logging.FileHandler, Path]:
    candidate_dirs = [
        project_root / "logs",
        Path(tempfile.gettempdir()) / "ECG_Research_logs",
    ]
    last_error: OSError | None = None
    for log_dir in candidate_dirs:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{prefix}_{timestamp}.log"
            return logging.FileHandler(log_file, encoding="utf-8"), log_file
        except OSError as exc:
            last_error = exc
    if last_error is None:
        raise OSError("Unable to initialize log file.")
    raise last_error


def _configure_logging() -> None:
    """
    Configure file-backed logging lazily so importing this module stays read-only.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        root_logger.removeHandler(handler)

    file_handler, log_file = _build_log_file("run_fairness", timestamp)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    _LOGGING_CONFIGURED = True
    logger.info(f"Fairness logger initialized at {log_file}")


def _remove_paced_rows(df: pl.DataFrame, context: str) -> pl.DataFrame:
    if "is_Paced" not in df.columns:
        return df
    paced_n = int(df.filter(pl.col("is_Paced") == 1).height)
    if paced_n > 0:
        logger.info(f"Excluding {paced_n} paced ECGs from {context}.")
    return df.filter(pl.col("is_Paced") == 0)


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return hashlib.sha256("|".join(ecg_ids).encode("utf-8")).hexdigest()


def _cohort_metadata(df: pl.DataFrame, prefix: str) -> dict:
    cohort_sha = ""
    if "ecg_id" in df.columns:
        cohort_sha = _cohort_sha_from_ids(df["ecg_id"].to_list())
    return {
        f"{prefix}_Cohort_SHA256": cohort_sha,
        f"{prefix}_Cohort_N": int(df.height),
    }


def _optional_metadata_int_str(value) -> str:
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


def _fairness_output_paths(timestamp: str | None = None) -> tuple[Path, Path]:
    if timestamp is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    latest_path = project_root / "results" / "feature_fairness_comparison.csv"
    snapshot_path = project_root / "results" / f"feature_fairness_comparison_{timestamp}.csv"
    return latest_path, snapshot_path

def get_sex_fpr_gap(test_df, target_col: str = "target_MI", pred_col: str = "pred_MI"):
    metrics = audit_sex_fpr_gap(test_df, target_col=target_col, pred_col=pred_col)
    return {
        "Sex_FPR_Gap": metrics.get("sex_fpr_gap", np.nan),
        "Sex_FPR_Gap_Conditional": metrics.get("sex_fpr_gap_conditional", np.nan),
        "FPR_Male": metrics.get("fpr_male", np.nan),
        "FPR_Female": metrics.get("fpr_female", np.nan),
        "FPR_Male_Conditional": metrics.get("fpr_male_conditional", np.nan),
        "FPR_Female_Conditional": metrics.get("fpr_female_conditional", np.nan),
        "FPR_Pred_Missing_Male": metrics.get("fpr_pred_missing_male", np.nan),
        "FPR_Pred_Missing_Female": metrics.get("fpr_pred_missing_female", np.nan),
    }


def _candidate_columns_for_family(train_df: pl.DataFrame, fs_name: str, target_col: str) -> list[str]:
    if fs_name not in FEATURE_FAMILY_SUFFIXES:
        raise ValueError(f"Unknown feature family '{fs_name}'. Expected one of {sorted(FEATURE_FAMILY_SUFFIXES)}.")

    suffixes = FEATURE_FAMILY_SUFFIXES[fs_name]
    if fs_name == "12SL":
        return [
            col for col in train_df.columns
            if col != target_col and not any(col.endswith(suffix) for suffix in suffixes)
        ]
    return [
        col for col in train_df.columns
        if col != target_col and any(col.endswith(suffix) for suffix in suffixes)
    ]


def _select_family_features(train_df: pl.DataFrame, fs_name: str, target_col: str = "target_MI") -> list[str]:
    candidate_cols = _candidate_columns_for_family(train_df, fs_name, target_col=target_col)
    selection_df, selection_harm_meta = build_harmonized_selection_frame(train_df, candidate_cols)
    if selection_harm_meta is not None:
        logger.info(
            f"Selecting {fs_name} features on the harmonized train representation "
            f"(basis={selection_harm_meta.get('basis', 'unknown')})."
        )
    features = get_feature_lists(
        selection_df,
        run_ablation=True,
        target_col=target_col,
        candidate_feature_cols=candidate_cols,
    )
    logger.info(
        f"Selected {len(features)} rigorous {fs_name} features independently from "
        f"{len(candidate_cols)} family-specific candidates."
    )
    if len(features) == 0:
        raise ValueError(f"{fs_name}: no usable features survived family-specific selection.")
    return features

def run_feature_set(
    fs_name,
    features,
    train_df,
    val_df,
    test_df,
    target_col: str = "target_MI",
    requested_split_strategy: str = "target_aware_grouped",
    actual_split_strategy: str = "target_aware_grouped",
    split_provenance: dict | None = None,
):
    """
    Runs training and auditing for a specific feature set.
    """
    _configure_logging()
    t0 = time.time()
    logger.info(
        f"--- Analyzing Feature Set: {fs_name} "
        f"({len(features)} features, target={target_col}, split={actual_split_strategy}) ---"
    )
    train_df = _remove_paced_rows(train_df.clone(), f"{fs_name} train split")
    val_df = _remove_paced_rows(val_df.clone(), f"{fs_name} validation split")
    test_df = _remove_paced_rows(test_df.clone(), f"{fs_name} test split")
    code_fingerprint = get_current_code_fingerprint()
    data_fingerprint = get_current_data_fingerprint()
    train_cohort_meta = _cohort_metadata(train_df, "Train")
    val_cohort_meta = _cohort_metadata(val_df, "Val")
    test_cohort_meta = _cohort_metadata(test_df, "Test")
    split_provenance = split_provenance or {}
    if train_df[target_col].n_unique() < 2:
        raise ValueError(f"{fs_name}: training split has single target class.")
    class_count = int(train_df[target_col].drop_nulls().n_unique())
    if class_count != 2:
        raise ValueError(
            f"{fs_name}: pipeline_fairness_analysis currently supports binary targets only; "
            f"{target_col} has {class_count} classes in train."
        )
    unseen_eval = (
        set(val_df[target_col].drop_nulls().unique().to_list()) |
        set(test_df[target_col].drop_nulls().unique().to_list())
    ) - set(train_df[target_col].drop_nulls().unique().to_list())
    if unseen_eval:
        raise ValueError(f"{fs_name}: unseen target classes in evaluation splits: {sorted(unseen_eval)}")
    
    train_df = impute_morph_absence(train_df, features)
    val_df = impute_morph_absence(val_df, features)
    test_df = impute_morph_absence(test_df, features)

    X_train, X_test, _ = harmonize_feature_matrices(train_df, test_df, features)
    _, X_val, _ = harmonize_feature_matrices(train_df, val_df, features)
    y_train = train_df[target_col]
    y_val = val_df[target_col]
    
    model = train_ebm(X_train, y_train, feature_names=features)
    
    # Predict
    test_prob_matrix = np.asarray(model.predict_proba(X_test), dtype=float)
    val_prob_matrix = np.asarray(model.predict_proba(X_val), dtype=float)
    if (
        test_prob_matrix.ndim != 2
        or val_prob_matrix.ndim != 2
        or test_prob_matrix.shape[1] != 2
        or val_prob_matrix.shape[1] != 2
    ):
        raise ValueError(
            f"{fs_name}: expected binary predict_proba outputs with two columns, "
            f"got test={getattr(test_prob_matrix, 'shape', None)}, "
            f"val={getattr(val_prob_matrix, 'shape', None)}."
        )
    binary_eval = finalize_binary_decisions(
        y_val.to_numpy(),
        val_prob_matrix,
        test_prob_matrix,
        target_col=target_col
    )
    probs = binary_eval["prob_target_cal"]
    preds = binary_eval["pred_target"]
    
    test_df_audit = test_df.with_columns([
        pl.Series(f"prob_{target_col}", probs),
        pl.Series(f"pred_{target_col}", preds)
    ])

    g_mets = calculate_global_metrics(
        test_df_audit,
        target_col=target_col,
        prob_col=f"prob_{target_col}",
        pred_col=f"pred_{target_col}",
    )
    
    # Audits
    # 1. Fairness (AUROC Gaps)
    f_mets = audit_fairness(
        test_df_audit,
        target_col=target_col,
        prob_col=f"prob_{target_col}",
        pred_col=f"pred_{target_col}",
    )
    
    # 2. Sex FPR Gap (Critical Addition)
    sex_fpr_mets = get_sex_fpr_gap(
        test_df_audit,
        target_col=target_col,
        pred_col=f"pred_{target_col}",
    )
    
    prob_missing_rate = g_mets.get("Prob_Missing_Rate", np.nan)
    auroc_valid_fraction = (1.0 - prob_missing_rate) if np.isfinite(prob_missing_rate) else np.nan
        
    return {
        'FeatureSet': fs_name,
        'Target': target_col,
        'Num_Features': len(features),
        'Code_Fingerprint': code_fingerprint,
        'Data_Fingerprint': data_fingerprint,
        'Requested_Split_Strategy': requested_split_strategy,
        'Split_Strategy': actual_split_strategy,
        'Requested_Random_State': _optional_metadata_int_str(split_provenance.get("requested_random_state")),
        'Split_Search_Attempts': int(split_provenance.get("split_search_attempts", 0)),
        'Split_Selection_Status': str(split_provenance.get("status", "")),
        'Train_N': int(train_df.height),
        'Val_N': int(val_df.height),
        'Test_N': int(test_df.height),
        **train_cohort_meta,
        **val_cohort_meta,
        **test_cohort_meta,
        'AUROC': g_mets.get('AUROC', np.nan),
        'Coverage_Rate': g_mets.get('Coverage_Rate', np.nan),
        'Abstention_Rate': g_mets.get('Abstention_Rate', np.nan),
        'Prob_Missing_Rate': g_mets.get('Prob_Missing_Rate', np.nan),
        'Pred_Missing_Rate': g_mets.get('Pred_Missing_Rate', np.nan),
        'Sex_AUROC_Gap_Signed': f_mets.get('sex_gap_raw', np.nan),
        'Sex_AUROC_Gap_Abs': f_mets.get('sex_gap_abs', np.nan),
        'Age_AUROC_Gap_Signed': f_mets.get('age_gap_raw', np.nan),
        'Age_AUROC_Gap_Abs': f_mets.get('age_gap_abs', np.nan),
        'Sex_FPR_Gap': sex_fpr_mets.get("Sex_FPR_Gap", np.nan),
        'FPR_Male': sex_fpr_mets.get("FPR_Male", np.nan),
        'FPR_Female': sex_fpr_mets.get("FPR_Female", np.nan),
        'FPR_Pred_Missing_Male': sex_fpr_mets.get("FPR_Pred_Missing_Male", np.nan),
        'FPR_Pred_Missing_Female': sex_fpr_mets.get("FPR_Pred_Missing_Female", np.nan),
        'AUROC_Valid_Fraction': auroc_valid_fraction,
        'Elapsed_Minutes': float((time.time() - t0) / 60.0)
    }

if __name__ == "__main__":
    try:
        _configure_logging()
        logger.info("Initializing Fairness Analysis...")
        
        df = load_data()
        df = engineer_targets(df)
        df = _remove_paced_rows(df, "fairness analysis cohort")
        
        # Split FIRST to avoid leaking test/val info into feature selection
        requested_split_strategy = "target_aware_grouped"
        train_df, val_df, test_df, split_provenance = get_split_with_coverage_details(
            df,
            target_col="target_MI",
            use_target_aware=True,
        )
        actual_split_strategy = str(split_provenance["split_strategy"])
        validate_splits(train_df, val_df, test_df, expected_total_rows=df.height)
        if actual_split_strategy != requested_split_strategy:
            logger.warning(
                f"Feature fairness analysis requested {requested_split_strategy} splits "
                f"but is running on {actual_split_strategy} because a defensible "
                "target-aware split was not available."
            )
        
        # Select each feature family independently on the train split so the
        # comparison reflects within-family pruning rather than slices of a
        # globally selected feature pool.
        feats_12sl = _select_family_features(train_df, "12SL", target_col="target_MI")
        feats_unig = _select_family_features(train_df, "Uni-G", target_col="target_MI")
        feats_deli = _select_family_features(train_df, "ECG-Deli", target_col="target_MI")
        
        results = []
        
        results.append(
            run_feature_set(
                "12SL",
                feats_12sl,
                train_df,
                val_df,
                test_df,
                requested_split_strategy=requested_split_strategy,
                actual_split_strategy=actual_split_strategy,
                split_provenance=split_provenance,
            )
        )
        results.append(
            run_feature_set(
                "Uni-G",
                feats_unig,
                train_df,
                val_df,
                test_df,
                requested_split_strategy=requested_split_strategy,
                actual_split_strategy=actual_split_strategy,
                split_provenance=split_provenance,
            )
        )
        results.append(
            run_feature_set(
                "ECG-Deli",
                feats_deli,
                train_df,
                val_df,
                test_df,
                requested_split_strategy=requested_split_strategy,
                actual_split_strategy=actual_split_strategy,
                split_provenance=split_provenance,
            )
        )
        
        # Save
        out_df = pl.DataFrame(results)
        latest_path, snapshot_path = _fairness_output_paths()
        out_df.write_csv(latest_path)
        out_df.write_csv(snapshot_path)
        logger.info(f"Results saved to {latest_path}")
        logger.info(f"Snapshot saved to {snapshot_path}")
        
        logger.info("\n=== FAIRNESS ANALYSIS SUMMARY ===")
        print(out_df)
        
    except Exception as e:
        logger.exception(f"Fairness Analysis FAILED: {e}")
        sys.exit(1)
