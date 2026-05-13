
#!/usr/bin/env python3
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score

# =============================================================================
# CONFIG
# =============================================================================
RNG_SEED = 42
N_BOOT = 1000

PRIMARY_TARGETS = ["target_MI", "anatomic_MI", "injury_pattern_MI", "anterior_septal_MI", "inferior_MI", "lateral_MI", "posterior_inferoposterior_MI"]

# These are the arm-to-arm comparisons
# Delta is always computed as: metric(run_b) - metric(run_a)
PAIRWISE_COMPARISONS = [
    ("Benchmark_Canonical", "Rigorous_CanonicalAblation"),
    ("Benchmark_Paired", "Rigorous_AblationOnly"),
    ("Benchmark_Paired", "Rigorous_Full"),
]

# Runs to include in operating-point and support tables.
RUNS_FOR_TABLES = [
    "Benchmark_Canonical",
    "Rigorous_CanonicalAblation",
    "Benchmark_Paired",
    "Rigorous_AblationOnly",
    "Rigorous_Full",
]

MIN_DEVICE_AUDIT_SIZE = 100
MIN_SUBGROUP_SIZE = 50
PREDICTION_METADATA_COLUMNS = {
    "Run",
    "Target",
    "Code_Fingerprint",
    "Data_Fingerprint",
    "Artifact_Suffix",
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
}
REQUIRED_FINAL_METRICS_COLUMNS = {
    "Pipeline_Schema_Version",
    "Run",
    "Target",
    "Code_Fingerprint",
    "Data_Fingerprint",
    "Artifact_Suffix",
    "Requested_Split_Strategy",
    "Split_Strategy",
    "Requested_Random_State",
    "Split_Search_Attempts",
    "Split_Selection_Status",
    "Train_N",
    "Val_N",
    "Train_Cohort_SHA256",
    "Train_Cohort_N",
    "Val_Cohort_SHA256",
    "Val_Cohort_N",
    "Test_N",
    "Test_Cohort_SHA256",
    "Test_Cohort_N",
    "Decision_Threshold",
}
SUPPLEMENTARY_SCHEMA_VERSION = 1

# =============================================================================
# PATHS
# =============================================================================
HERE = Path(__file__).resolve()
SRC_DIR = HERE.parent
ROOT = SRC_DIR.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR
SUPPORT_PROVENANCE_PATH = RESULTS_DIR / "supplementary_support_provenance.json"
SUPPORT_PROVENANCE_FILES = [ROOT / "src" / "compute_support.py", ROOT / "requirements.txt"]
SUPPORT_RUNTIME_PACKAGE_CANDIDATES = {
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "polars": ("polars",),
    "scikit-learn": ("scikit-learn",),
}

PTBXL_DB = ROOT / "ptbxl_database.csv"
FINAL_METRICS = RESULTS_DIR / "final_foundation_metrics.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import polars as pl
from src.pipeline_loader import engineer_targets
from src.pipeline_master import PIPELINE_SCHEMA_VERSION, get_current_code_fingerprint, get_current_data_fingerprint

# =============================================================================
# LABEL / FLAG DEFINITIONS
# =============================================================================
# Target engineering is centralized in pipeline_loader. This support module
# consumes engineered columns rather than re-declaring SCP ontology.


# =============================================================================
# HELPERS
# =============================================================================
def parse_scp_codes(val) -> dict:
    if pd.isna(val):
        return {}
    if isinstance(val, dict):
        return val
    if not isinstance(val, str):
        return {}
    txt = val.strip()
    if txt == "":
        return {}
    try:
        parsed = ast.literal_eval(txt)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def has_positive_code(code_dict: dict, code_set: set[str]) -> int:
    for k, v in code_dict.items():
        try:
            if k in code_set and float(v) > 0:
                return 1
        except Exception:
            continue
    return 0


def has_positive_any_key(code_dict: dict, keys: set[str]) -> int:
    for k in keys:
        try:
            if k in code_dict and float(code_dict[k]) > 0:
                return 1
        except Exception:
            continue
    return 0


def has_positive_key(code_dict: dict, key: str) -> int:
    try:
        return 1 if (key in code_dict and float(code_dict[key]) > 0) else 0
    except Exception:
        return 0


def clean_age(age_val) -> float:
    if pd.isna(age_val):
        return np.nan
    try:
        age = float(age_val)
    except Exception:
        return np.nan
    if age >= 90:
        # PTB-XL top-codes >=90 as 300. Paper maps to 90.
        if age == 300:
            return 90.0
    if age < 0 or age > 100:
        return np.nan
    return age


def sex_label(sex_val) -> str:
    if pd.isna(sex_val):
        return "unknown"
    try:
        s = int(sex_val)
    except Exception:
        return "unknown"
    if s == 0:
        return "male"
    if s == 1:
        return "female"
    return "unknown"


def age_bin_label(age_val) -> str:
    if pd.isna(age_val):
        return "unknown_age"
    return "age_lt_60" if float(age_val) < 60 else "age_ge_60"


def safe_prob_col(target: str) -> str:
    return f"prob_{target}"


def safe_pred_col(target: str) -> str:
    return f"pred_{target}"


def _artifact_suffix_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return str(value).strip()


def artifact_stem(run: str, target: str, artifact_suffix: str | None = None) -> str:
    stem = f"{run.lower()}_{target}"
    suffix = _artifact_suffix_text(artifact_suffix).replace(" ", "_")
    if suffix == "":
        return stem
    return f"{stem}_{suffix}"


def pred_path(run: str, target: str, artifact_suffix: str | None = None) -> Path:
    return RESULTS_DIR / f"predictions_{artifact_stem(run, target, artifact_suffix=artifact_suffix)}.csv"


def _normalize_prediction_metadata_value(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip()
    return value


def single_metadata_value(df: pd.DataFrame, col: str):
    if col not in df.columns:
        raise ValueError(f"Prediction artifact is missing required metadata column '{col}'.")
    vals = []
    for raw_value in df[col].unique():
        value = _normalize_prediction_metadata_value(raw_value)
        if not any(value == existing for existing in vals):
            vals.append(value)
    if len(vals) != 1:
        raise ValueError(f"Prediction artifact column '{col}' must contain exactly one unique value.")
    return vals[0]


def _metric_str(row: pd.Series, col: str) -> str:
    val = row[col]
    return "" if pd.isna(val) else str(val)


def _metric_int(row: pd.Series, col: str) -> int:
    val = row[col]
    if pd.isna(val):
        raise ValueError(f"Metrics row is missing required integer column '{col}'.")
    return int(val)


def _metric_optional_int_str(row: pd.Series, col: str) -> str:
    val = row[col]
    if pd.isna(val):
        return ""
    text = str(val).strip()
    if text == "" or text.lower() == "none":
        return ""
    try:
        return str(int(float(text)))
    except Exception:
        return text


def _resolve_runtime_package_version(*candidates: str) -> str:
    for candidate in candidates:
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "missing"


def _update_hash_with_file(hasher, path: Path) -> None:
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)


def _fingerprint_paths(paths: List[Path], namespace: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(namespace.encode("utf-8"))
    for path in sorted(paths, key=lambda p: str(p)):
        try:
            path_label = str(path.relative_to(ROOT))
        except ValueError:
            path_label = str(path.resolve())
        hasher.update(path_label.encode("utf-8"))
        _update_hash_with_file(hasher, path)
    return hasher.hexdigest()


def _support_environment_payload() -> str:
    payload = {
        "python_version": sys.version.split()[0],
        "packages": {
            logical_name: _resolve_runtime_package_version(*candidates)
            for logical_name, candidates in sorted(SUPPORT_RUNTIME_PACKAGE_CANDIDATES.items())
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def get_current_support_code_fingerprint() -> str:
    base_fingerprint = _fingerprint_paths(
        SUPPORT_PROVENANCE_FILES,
        namespace=f"schema:{SUPPLEMENTARY_SCHEMA_VERSION}:compute_support:code",
    )
    hasher = hashlib.sha256()
    hasher.update(base_fingerprint.encode("utf-8"))
    hasher.update(_support_environment_payload().encode("utf-8"))
    return hasher.hexdigest()


CURRENT_SUPPORT_CODE_FINGERPRINT = get_current_support_code_fingerprint()


def validate_prediction_artifact_against_metric_row(
    pred: pd.DataFrame,
    metric_row: pd.Series,
    run: str,
    target: str,
) -> None:
    required_cols = {"ecg_id", safe_prob_col(target), safe_pred_col(target), *PREDICTION_METADATA_COLUMNS}
    missing = sorted(required_cols - set(pred.columns))
    if missing:
        raise ValueError(
            f"{run}/{target}: prediction artifact is missing required columns: {missing}"
        )

    dup_count = int(pred["ecg_id"].duplicated().sum())
    if dup_count > 0:
        raise ValueError(f"{run}/{target}: prediction artifact has {dup_count} duplicated ecg_id values.")

    expected = {
        "Run": run,
        "Target": target,
        "Code_Fingerprint": _metric_str(metric_row, "Code_Fingerprint"),
        "Data_Fingerprint": _metric_str(metric_row, "Data_Fingerprint"),
        "Artifact_Suffix": _metric_str(metric_row, "Artifact_Suffix"),
        "Requested_Split_Strategy": _metric_str(metric_row, "Requested_Split_Strategy"),
        "Split_Strategy": _metric_str(metric_row, "Split_Strategy"),
        "Requested_Random_State": _metric_optional_int_str(metric_row, "Requested_Random_State"),
        "Split_Search_Attempts": _metric_int(metric_row, "Split_Search_Attempts"),
        "Split_Selection_Status": _metric_str(metric_row, "Split_Selection_Status"),
        "Train_Cohort_SHA256": _metric_str(metric_row, "Train_Cohort_SHA256"),
        "Train_Cohort_N": _metric_int(metric_row, "Train_Cohort_N"),
        "Val_Cohort_SHA256": _metric_str(metric_row, "Val_Cohort_SHA256"),
        "Val_Cohort_N": _metric_int(metric_row, "Val_Cohort_N"),
        "Test_Cohort_SHA256": _metric_str(metric_row, "Test_Cohort_SHA256"),
        "Test_Cohort_N": _metric_int(metric_row, "Test_Cohort_N"),
    }
    for col, expected_value in expected.items():
        actual_value = single_metadata_value(pred, col)
        if col in {"Split_Search_Attempts", "Train_Cohort_N", "Val_Cohort_N", "Test_Cohort_N"}:
            if int(actual_value) != int(expected_value):
                raise ValueError(
                    f"{run}/{target}: prediction artifact metadata mismatch for {col}: "
                    f"expected {expected_value}, found {actual_value}."
                )
            continue
        if str(actual_value) != str(expected_value):
            raise ValueError(
                f"{run}/{target}: prediction artifact metadata mismatch for {col}: "
                f"expected '{expected_value}', found '{actual_value}'."
            )

    actual_sha = _cohort_sha_from_ids(pred["ecg_id"].astype(str).tolist())
    if actual_sha != expected["Test_Cohort_SHA256"]:
        raise ValueError(
            f"{run}/{target}: prediction artifact cohort SHA mismatch: "
            f"metadata={expected['Test_Cohort_SHA256']}, actual={actual_sha}."
        )
    if len(pred) != expected["Test_Cohort_N"]:
        raise ValueError(
            f"{run}/{target}: prediction artifact row-count mismatch: "
            f"metadata={expected['Test_Cohort_N']}, actual={len(pred)}."
        )


def require_single_metric_row(fm: pd.DataFrame, run: str, target: str) -> pd.Series:
    row = fm[(fm["Run"] == run) & (fm["Target"] == target)]
    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one metrics row for run={run}, target={target}, found {len(row)}."
        )
    return row.iloc[0]


def point_ci(arr: np.ndarray) -> Tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan, np.nan
    return tuple(np.nanpercentile(finite, [2.5, 97.5]))


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return compute_support_hash("|".join(ecg_ids))


def compute_support_hash(payload: str) -> str:
    import hashlib

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_unit_ids(df: pd.DataFrame) -> np.ndarray:
    # Prefer patient-level bootstrap where possible.
    pid = df["patient_id"] if "patient_id" in df.columns else pd.Series([np.nan] * len(df))
    ecg = df["ecg_id"].astype(str)
    unit_ids = np.where(pd.notna(pid), pid.astype(str).to_numpy(), ("ecg_" + ecg).to_numpy())
    return unit_ids


def bootstrap_index_from_units(unit_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique_units = np.unique(unit_ids)
    pos_map = {u: np.where(unit_ids == u)[0] for u in unique_units}
    sampled_units = rng.choice(unique_units, size=len(unique_units), replace=True)
    idx = np.concatenate([pos_map[u] for u in sampled_units])
    return idx


def compute_binary_eval_arrays(
    df: pd.DataFrame,
    target: str,
) -> Dict[str, np.ndarray]:
    y_true = df[target].to_numpy(dtype=int)
    y_prob = df[safe_prob_col(target)].to_numpy(dtype=float)
    y_pred_raw = pd.to_numeric(df[safe_pred_col(target)], errors="coerce").to_numpy(dtype=float)

    prob_missing = ~np.isfinite(y_prob)
    pred_missing = ~np.isfinite(y_pred_raw)
    abstention = prob_missing | pred_missing

    # Match the paper's intention-to-treat threshold behavior:
    # abstentions count as errors rather than being silently excluded.
    y_pred_eval = y_pred_raw.copy()
    y_pred_eval[abstention] = 1 - y_true[abstention]
    y_pred_eval = y_pred_eval.astype(int)

    return {
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred_eval": y_pred_eval,
        "prob_missing": prob_missing,
        "pred_missing": pred_missing,
        "abstention": abstention,
    }


def validate_saved_predictions_against_threshold(
    df: pd.DataFrame,
    target: str,
    threshold: float,
    run: str,
) -> None:
    if not np.isfinite(threshold):
        raise ValueError(f"{run}/{target}: non-finite decision threshold in metrics file.")

    y_prob = df[safe_prob_col(target)].to_numpy(dtype=float)
    y_pred_raw = pd.to_numeric(df[safe_pred_col(target)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_prob) & np.isfinite(y_pred_raw)
    if valid.sum() == 0:
        return

    recomputed = (y_prob[valid] >= threshold).astype(int)
    saved = y_pred_raw[valid].astype(int)
    mismatches = int((recomputed != saved).sum())
    if mismatches > 0:
        raise ValueError(
            f"{run}/{target}: {mismatches} saved predictions disagree with prob>=threshold "
            f"using threshold={threshold:.12g}."
        )


def compute_binary_metrics_from_arrays(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred_eval: np.ndarray,
    abstention: np.ndarray | None = None,
) -> Dict[str, float]:
    out = {}

    # Score-based metrics: use finite probabilities only.
    valid_prob = np.isfinite(y_prob)
    if valid_prob.sum() > 0 and len(np.unique(y_true[valid_prob])) >= 2:
        out["AUROC"] = float(roc_auc_score(y_true[valid_prob], y_prob[valid_prob]))
    else:
        out["AUROC"] = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_eval, labels=[0, 1]).ravel()
    out["MCC"] = float(matthews_corrcoef(y_true, y_pred_eval))
    out["Sensitivity"] = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    out["Specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    out["PPV"] = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
    out["NPV"] = float(tn / (tn + fn)) if (tn + fn) > 0 else np.nan
    out["N"] = int(len(y_true))
    out["Pos_N"] = int((y_true == 1).sum())
    out["Neg_N"] = int((y_true == 0).sum())
    out["Prevalence"] = float((y_true == 1).mean()) if len(y_true) > 0 else np.nan
    if abstention is None:
        out["Coverage"] = np.nan
        out["Abstention"] = np.nan
    else:
        out["Coverage"] = float(1.0 - abstention.mean())
        out["Abstention"] = float(abstention.mean())
    return out


def paired_delta_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    target: str,
    run_a: str,
    run_b: str,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> List[dict]:
    # Inner join on ecg_id to ensure exact pairing.
    cols_a = ["ecg_id", "patient_id", target, safe_prob_col(target), safe_pred_col(target)]
    cols_b = ["ecg_id", safe_prob_col(target), safe_pred_col(target)]
    merged = (
        df_a[cols_a]
        .merge(
            df_b[cols_b],
            on="ecg_id",
            how="inner",
            suffixes=(f"_{run_a}", f"_{run_b}"),
        )
        .copy()
    )

    if len(merged) != len(df_a) or len(merged) != len(df_b):
        raise ValueError(
            f"Pairing failure for {target}: {run_a} has {len(df_a)} rows, "
            f"{run_b} has {len(df_b)} rows, merged has {len(merged)} rows."
        )

    y_true = merged[target].to_numpy(dtype=int)

    prob_a = merged[f"{safe_prob_col(target)}_{run_a}"].to_numpy(dtype=float)
    prob_b = merged[f"{safe_prob_col(target)}_{run_b}"].to_numpy(dtype=float)

    pred_a_raw = pd.to_numeric(
        merged[f"{safe_pred_col(target)}_{run_a}"], errors="coerce"
    ).to_numpy(dtype=float)
    pred_b_raw = pd.to_numeric(
        merged[f"{safe_pred_col(target)}_{run_b}"], errors="coerce"
    ).to_numpy(dtype=float)

    abst_a = ~np.isfinite(prob_a) | ~np.isfinite(pred_a_raw)
    abst_b = ~np.isfinite(prob_b) | ~np.isfinite(pred_b_raw)

    pred_a = pred_a_raw.copy()
    pred_b = pred_b_raw.copy()
    pred_a[abst_a] = 1 - y_true[abst_a]
    pred_b[abst_b] = 1 - y_true[abst_b]
    pred_a = pred_a.astype(int)
    pred_b = pred_b.astype(int)

    valid_ab = np.isfinite(prob_a) & np.isfinite(prob_b)

    if valid_ab.sum() > 0 and len(np.unique(y_true[valid_ab])) >= 2:
        auroc_a = float(roc_auc_score(y_true[valid_ab], prob_a[valid_ab]))
        auroc_b = float(roc_auc_score(y_true[valid_ab], prob_b[valid_ab]))
    else:
        auroc_a = np.nan
        auroc_b = np.nan
    mcc_a = float(matthews_corrcoef(y_true, pred_a))
    mcc_b = float(matthews_corrcoef(y_true, pred_b))

    delta_auroc_point = auroc_b - auroc_a if np.isfinite(auroc_a) and np.isfinite(auroc_b) else np.nan
    delta_mcc_point = mcc_b - mcc_a

    unit_ids = make_unit_ids(merged)
    rng = np.random.default_rng(seed)

    boot_delta_auroc = []
    boot_delta_mcc = []

    for _ in range(n_boot):
        idx = bootstrap_index_from_units(unit_ids, rng)
        yt = y_true[idx]

        # AUROC delta
        valid_idx = valid_ab[idx]
        if valid_idx.sum() > 0 and len(np.unique(yt[valid_idx])) >= 2:
            try:
                auc_a_b = roc_auc_score(yt[valid_idx], prob_a[idx][valid_idx])
                auc_b_b = roc_auc_score(yt[valid_idx], prob_b[idx][valid_idx])
                boot_delta_auroc.append(float(auc_b_b - auc_a_b))
            except Exception:
                boot_delta_auroc.append(np.nan)
        else:
            boot_delta_auroc.append(np.nan)

        # MCC delta
        try:
            mcc_a_b = matthews_corrcoef(yt, pred_a[idx])
            mcc_b_b = matthews_corrcoef(yt, pred_b[idx])
            boot_delta_mcc.append(float(mcc_b_b - mcc_a_b))
        except Exception:
            boot_delta_mcc.append(np.nan)

    boot_delta_auroc = np.asarray(boot_delta_auroc, dtype=float)
    boot_delta_mcc = np.asarray(boot_delta_mcc, dtype=float)

    auroc_ci_low, auroc_ci_high = point_ci(boot_delta_auroc)
    mcc_ci_low, mcc_ci_high = point_ci(boot_delta_mcc)

    out = [
        {
            "Target": target,
            "Run_A": run_a,
            "Run_B": run_b,
            "Delta_Definition": f"{run_b} - {run_a}",
            "Metric": "AUROC",
            "N": int(len(merged)),
            "Pos_N": int((y_true == 1).sum()),
            "Neg_N": int((y_true == 0).sum()),
            "Paired_Valid_Prob_N": int(valid_ab.sum()),
            "Paired_Valid_Prob_Pos_N": int((y_true[valid_ab] == 1).sum()),
            "Paired_Valid_Prob_Neg_N": int((y_true[valid_ab] == 0).sum()),
            "Point_Run_A": auroc_a,
            "Point_Run_B": auroc_b,
            "Delta_Point": delta_auroc_point,
            "CI_Low": auroc_ci_low,
            "CI_High": auroc_ci_high,
            "Bootstrap_Valid_Ratio": float(np.isfinite(boot_delta_auroc).mean()),
            "Bootstrap_Unit": "patient_cluster_or_ecg_fallback",
            "N_Boot": int(n_boot),
        },
        {
            "Target": target,
            "Run_A": run_a,
            "Run_B": run_b,
            "Delta_Definition": f"{run_b} - {run_a}",
            "Metric": "MCC",
            "N": int(len(merged)),
            "Pos_N": int((y_true == 1).sum()),
            "Neg_N": int((y_true == 0).sum()),
            "Paired_Valid_Prob_N": int(valid_ab.sum()),
            "Paired_Valid_Prob_Pos_N": int((y_true[valid_ab] == 1).sum()),
            "Paired_Valid_Prob_Neg_N": int((y_true[valid_ab] == 0).sum()),
            "Point_Run_A": mcc_a,
            "Point_Run_B": mcc_b,
            "Delta_Point": delta_mcc_point,
            "CI_Low": mcc_ci_low,
            "CI_High": mcc_ci_high,
            "Bootstrap_Valid_Ratio": float(np.isfinite(boot_delta_mcc).mean()),
            "Bootstrap_Unit": "patient_cluster_or_ecg_fallback",
            "N_Boot": int(n_boot),
        },
    ]
    return out


def subgroup_gap_bootstrap(
    df: pd.DataFrame,
    target: str,
    run: str,
    subgroup_col: str,
    level_a: str,
    level_b: str,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> dict:
    work = df.copy()
    arrays = compute_binary_eval_arrays(work, target)
    work["_y_true"] = arrays["y_true"]
    work["_y_prob"] = arrays["y_prob"]
    work["_y_pred_eval"] = arrays["y_pred_eval"]
    work["_abstention"] = arrays["abstention"]

    def subgroup_auroc(sub_df: pd.DataFrame) -> float:
        if len(sub_df) < MIN_SUBGROUP_SIZE:
            return np.nan
        yt = sub_df["_y_true"].to_numpy(dtype=int)
        yp = sub_df["_y_prob"].to_numpy(dtype=float)
        valid = np.isfinite(yp)
        if valid.sum() == 0 or len(np.unique(yt[valid])) < 2:
            return np.nan
        try:
            return float(roc_auc_score(yt[valid], yp[valid]))
        except Exception:
            return np.nan

    df_a = work[work[subgroup_col] == level_a].copy()
    df_b = work[work[subgroup_col] == level_b].copy()

    auroc_a = subgroup_auroc(df_a)
    auroc_b = subgroup_auroc(df_b)
    gap_raw = auroc_a - auroc_b if np.isfinite(auroc_a) and np.isfinite(auroc_b) else np.nan
    gap_abs = abs(gap_raw) if np.isfinite(gap_raw) else np.nan

    unit_ids = make_unit_ids(work)
    rng = np.random.default_rng(seed)
    boot_gap_signed = []
    boot_gap_abs = []

    for _ in range(n_boot):
        idx = bootstrap_index_from_units(unit_ids, rng)
        boot_df = work.iloc[idx].copy()

        b_a = boot_df[boot_df[subgroup_col] == level_a]
        b_b = boot_df[boot_df[subgroup_col] == level_b]

        auc_a_b = subgroup_auroc(b_a)
        auc_b_b = subgroup_auroc(b_b)

        if np.isfinite(auc_a_b) and np.isfinite(auc_b_b):
            signed_gap = float(auc_a_b - auc_b_b)
            boot_gap_signed.append(signed_gap)
            boot_gap_abs.append(abs(signed_gap))
        else:
            boot_gap_signed.append(np.nan)
            boot_gap_abs.append(np.nan)

    boot_gap_signed = np.asarray(boot_gap_signed, dtype=float)
    boot_gap_abs = np.asarray(boot_gap_abs, dtype=float)
    ci_signed_low, ci_signed_high = point_ci(boot_gap_signed)
    ci_abs_low, ci_abs_high = point_ci(boot_gap_abs)

    return {
        "Target": target,
        "Run": run,
        "Subgroup_Column": subgroup_col,
        "Level_A": level_a,
        "Level_B": level_b,
        "Level_A_N": int(len(df_a)),
        "Level_A_Pos_N": int((df_a[target] == 1).sum()),
        "Level_A_Neg_N": int((df_a[target] == 0).sum()),
        "Level_B_N": int(len(df_b)),
        "Level_B_Pos_N": int((df_b[target] == 1).sum()),
        "Level_B_Neg_N": int((df_b[target] == 0).sum()),
        "AUROC_A": auroc_a,
        "AUROC_B": auroc_b,
        "Gap_Signed_A_minus_B": gap_raw,
        "Gap_Signed_CI_Low": ci_signed_low,
        "Gap_Signed_CI_High": ci_signed_high,
        "Gap_Abs": gap_abs,
        "Gap_Abs_CI_Low": ci_abs_low,
        "Gap_Abs_CI_High": ci_abs_high,
        "Bootstrap_Valid_Ratio": float(np.isfinite(boot_gap_signed).mean()),
        "Bootstrap_Unit": "patient_cluster_or_ecg_fallback",
        "N_Boot": int(n_boot),
    }


# =============================================================================
# LOAD BASE DATA
# =============================================================================
def load_base_dataframe() -> pd.DataFrame:
    db = pl.read_csv(PTBXL_DB).pipe(engineer_targets).to_pandas()

    db["age_clean"] = db["age"].map(clean_age)
    db["sex_label"] = db["sex"].map(sex_label)
    db["age_bin"] = db["age_clean"].map(age_bin_label)

    # Mirror the analysis cohort logic by excluding paced rhythms for any full-cohort summary.
    db["analysis_cohort"] = (db["is_Paced"] == 0).astype(int)

    return db[
        [
            "ecg_id",
            "patient_id",
            "age",
            "strat_fold",
            "sex",
            "sex_label",
            "age_clean",
            "age_bin",
            "device",
            "analysis_cohort",
            "target_MI",
            "anatomic_MI",
            "injury_pattern_MI",
            "anterior_septal_MI",
            "inferior_MI",
            "lateral_MI",
            "posterior_inferoposterior_MI",
            "acute_stage_MI",
            "old_stage_MI",
            "old_broad_stage_MI",
            "unknown_stage_MI",
            "is_Anterior",
            "is_Inferior",
            "is_LBBB",
            "is_LVH",
            "is_NORM",
        ]
    ].copy()


def load_final_metrics() -> pd.DataFrame:
    fm = pd.read_csv(FINAL_METRICS)
    missing = sorted(REQUIRED_FINAL_METRICS_COLUMNS - set(fm.columns))
    if missing:
        raise ValueError(
            f"Metrics artifact {FINAL_METRICS.name} is missing required columns: {missing}. "
            "Rerun pipeline_master.py with the current schema before building supplementary tables."
        )
    current_code_fingerprint = get_current_code_fingerprint()
    current_data_fingerprint = get_current_data_fingerprint()
    schema_versions = pd.to_numeric(fm["Pipeline_Schema_Version"], errors="coerce")
    stale_schema = schema_versions != PIPELINE_SCHEMA_VERSION
    stale_code = fm["Code_Fingerprint"].astype(str) != current_code_fingerprint
    stale_data = fm["Data_Fingerprint"].astype(str) != current_data_fingerprint
    if bool(stale_schema.any()) or bool(stale_code.any()) or bool(stale_data.any()):
        stale_rows = fm.loc[stale_schema | stale_code | stale_data, ["Run", "Target"]].drop_duplicates()
        stale_preview = ", ".join(
            f"{row.Run}/{row.Target}" for row in stale_rows.head(8).itertuples(index=False)
        )
        extra = "" if len(stale_rows) <= 8 else f", ... +{len(stale_rows) - 8} more"
        raise ValueError(
            f"Metrics artifact {FINAL_METRICS.name} contains stale provenance rows: "
            f"{stale_preview}{extra}. Rerun pipeline_master.py before building supplementary tables."
        )
    return fm


def load_prediction_with_metadata(
    base_df: pd.DataFrame,
    fm: pd.DataFrame,
    run: str,
    target: str,
) -> pd.DataFrame:
    row_fm = require_single_metric_row(fm, run, target)
    path = pred_path(run, target, artifact_suffix=_metric_str(row_fm, "Artifact_Suffix"))
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    pred = pd.read_csv(path)
    validate_prediction_artifact_against_metric_row(pred, row_fm, run, target)

    merged = pred.merge(
        base_df[
            [
                "ecg_id",
                "patient_id",
                "sex",
                "sex_label",
                "age_clean",
                "age_bin",
                "device",
                target,
                "is_LBBB",
                "is_LVH",
                "is_NORM",
                "is_Anterior",
                "is_Inferior",
            ]
        ],
        on="ecg_id",
        how="left",
        validate="one_to_one",
    )

    if merged[target].isna().any():
        bad_n = int(merged[target].isna().sum())
        raise ValueError(f"{run}/{target}: {bad_n} prediction rows failed to recover target labels.")

    merged["Run"] = run
    merged["Target"] = target
    return merged


# =============================================================================
# BUILD OUTPUTS
# =============================================================================
def make_cohort_accounting(base_df: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    cohort = base_df[base_df["analysis_cohort"] == 1].copy()
    rows = []
    for target in PRIMARY_TARGETS:
        fm_canonical = require_single_metric_row(fm, "Benchmark_Canonical", target)
        fm_grouped = require_single_metric_row(fm, "Benchmark_Paired", target)

        rows.append(
            {
                "Target": target,
                "Final_PostExclusion_N": int(len(cohort)),
                "Positive_N": int((cohort[target] == 1).sum()),
                "Negative_N": int((cohort[target] == 0).sum()),
                "Prevalence": float((cohort[target] == 1).mean()),
                "Canonical_Split_Strategy": _metric_str(fm_canonical, "Split_Strategy"),
                "Canonical_Train_N": _metric_int(fm_canonical, "Train_N"),
                "Canonical_Val_N": _metric_int(fm_canonical, "Val_N"),
                "Canonical_Test_N": _metric_int(fm_canonical, "Test_N"),
                "Grouped_Split_Strategy": _metric_str(fm_grouped, "Split_Strategy"),
                "Grouped_Train_N": _metric_int(fm_grouped, "Train_N"),
                "Grouped_Val_N": _metric_int(fm_grouped, "Val_N"),
                "Grouped_Test_N": _metric_int(fm_grouped, "Test_N"),
            }
        )
    return pd.DataFrame(rows)


def make_operating_point_table(
    base_df: pd.DataFrame,
    fm: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for target in PRIMARY_TARGETS:
        for run in RUNS_FOR_TABLES:
            df = load_prediction_with_metadata(base_df, fm, run, target)
            arrays = compute_binary_eval_arrays(df, target)
            mets = compute_binary_metrics_from_arrays(
                arrays["y_true"],
                arrays["y_prob"],
                arrays["y_pred_eval"],
                arrays["abstention"],
            )

            row_fm = require_single_metric_row(fm, run, target)
            threshold = float(row_fm["Decision_Threshold"])
            validate_saved_predictions_against_threshold(df, target, threshold, run)

            rows.append(
                {
                    "Target": target,
                    "Run": run,
                    "Threshold": threshold,
                    "N": mets["N"],
                    "Pos_N": mets["Pos_N"],
                    "Neg_N": mets["Neg_N"],
                    "Prevalence": mets["Prevalence"],
                    "Sensitivity": mets["Sensitivity"],
                    "Specificity": mets["Specificity"],
                    "PPV": mets["PPV"],
                    "NPV": mets["NPV"],
                    "Coverage": mets["Coverage"],
                    "Abstention": mets["Abstention"],
                }
            )
    return pd.DataFrame(rows)


def make_paired_delta_table(base_df: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in PRIMARY_TARGETS:
        for run_a, run_b in PAIRWISE_COMPARISONS:
            df_a = load_prediction_with_metadata(base_df, fm, run_a, target)
            df_b = load_prediction_with_metadata(base_df, fm, run_b, target)
            rows.extend(
                paired_delta_bootstrap(
                    df_a=df_a,
                    df_b=df_b,
                    target=target,
                    run_a=run_a,
                    run_b=run_b,
                    n_boot=N_BOOT,
                    seed=RNG_SEED,
                )
            )
    return pd.DataFrame(rows)


def make_subgroup_support_table(base_df: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for target in PRIMARY_TARGETS:
        for run in RUNS_FOR_TABLES:
            df = load_prediction_with_metadata(base_df, fm, run, target)

            # sex
            for level in ["male", "female", "unknown"]:
                sub = df[df["sex_label"] == level]
                if len(sub) == 0:
                    continue
                rows.append(
                    {
                        "Target": target,
                        "Run": run,
                        "Subgroup_Family": "sex",
                        "Subgroup_Level": level,
                        "N": int(len(sub)),
                        "Pos_N": int((sub[target] == 1).sum()),
                        "Neg_N": int((sub[target] == 0).sum()),
                        "Prevalence": float((sub[target] == 1).mean()),
                    }
                )

            # age bins
            for level in ["age_lt_60", "age_ge_60", "unknown_age"]:
                sub = df[df["age_bin"] == level]
                if len(sub) == 0:
                    continue
                rows.append(
                    {
                        "Target": target,
                        "Run": run,
                        "Subgroup_Family": "age_bin",
                        "Subgroup_Level": level,
                        "N": int(len(sub)),
                        "Pos_N": int((sub[target] == 1).sum()),
                        "Neg_N": int((sub[target] == 0).sum()),
                        "Prevalence": float((sub[target] == 1).mean()),
                    }
                )

            # sex x age intersection
            for sx in ["male", "female"]:
                for ag in ["age_lt_60", "age_ge_60"]:
                    sub = df[(df["sex_label"] == sx) & (df["age_bin"] == ag)]
                    if len(sub) == 0:
                        continue
                    rows.append(
                        {
                            "Target": target,
                            "Run": run,
                            "Subgroup_Family": "sex_x_age",
                            "Subgroup_Level": f"{sx}__{ag}",
                            "N": int(len(sub)),
                            "Pos_N": int((sub[target] == 1).sum()),
                            "Neg_N": int((sub[target] == 0).sum()),
                            "Prevalence": float((sub[target] == 1).mean()),
                        }
                    )

    return pd.DataFrame(rows)


def make_subgroup_gap_table(base_df: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in PRIMARY_TARGETS:
        for run in RUNS_FOR_TABLES:
            df = load_prediction_with_metadata(base_df, fm, run, target)

            # sex gap
            rows.append(
                subgroup_gap_bootstrap(
                    df=df,
                    target=target,
                    run=run,
                    subgroup_col="sex_label",
                    level_a="male",
                    level_b="female",
                    n_boot=N_BOOT,
                    seed=RNG_SEED,
                )
            )

            # age gap
            rows.append(
                subgroup_gap_bootstrap(
                    df=df,
                    target=target,
                    run=run,
                    subgroup_col="age_bin",
                    level_a="age_lt_60",
                    level_b="age_ge_60",
                    n_boot=N_BOOT,
                    seed=RNG_SEED,
                )
            )

    return pd.DataFrame(rows)


def make_device_tables(base_df: pd.DataFrame, fm: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    support_rows = []
    summary_rows = []

    for target in PRIMARY_TARGETS:
        for run in RUNS_FOR_TABLES:
            df = load_prediction_with_metadata(base_df, fm, run, target)
            arrays = compute_binary_eval_arrays(df, target)
            df = df.copy()
            df["_y_true"] = arrays["y_true"]
            df["_y_prob"] = arrays["y_prob"]
            df["_y_pred_eval"] = arrays["y_pred_eval"]
            df["_abstention"] = arrays["abstention"]

            device_metrics = []

            for device, sub in df.groupby("device", dropna=False):
                n = int(len(sub))
                pos_n = int((sub[target] == 1).sum())
                neg_n = int((sub[target] == 0).sum())
                prevalence = float((sub[target] == 1).mean()) if len(sub) > 0 else np.nan

                yt = sub["_y_true"].to_numpy(dtype=int)
                yp = sub["_y_prob"].to_numpy(dtype=float)
                yhat = sub["_y_pred_eval"].to_numpy(dtype=int)
                abst = sub["_abstention"].to_numpy(dtype=bool)

                valid_prob = np.isfinite(yp)
                if n < MIN_DEVICE_AUDIT_SIZE:
                    coverage_note = "insufficient_n"
                    auroc = np.nan
                elif valid_prob.sum() == 0 or len(np.unique(yt[valid_prob])) < 2:
                    coverage_note = "insufficient_class_coverage"
                    auroc = np.nan
                else:
                    coverage_note = "ok"
                    auroc = float(roc_auc_score(yt[valid_prob], yp[valid_prob]))

                tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
                sens = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
                spec = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
                coverage_rate = float(1.0 - abst.mean()) if len(abst) > 0 else np.nan

                device_metrics.append(
                    {
                        "Target": target,
                        "Run": run,
                        "Device": device,
                        "N": n,
                        "Pos_N": pos_n,
                        "Neg_N": neg_n,
                        "Prevalence": prevalence,
                        "AUROC": auroc,
                        "Sensitivity": sens,
                        "Specificity": spec,
                        "Coverage_Rate": coverage_rate,
                        "Coverage_Note": coverage_note,
                    }
                )

            support_rows.extend(device_metrics)

            device_df = pd.DataFrame(device_metrics)
            finite_aurocs = device_df["AUROC"].dropna().to_numpy(dtype=float)

            summary_rows.append(
                {
                    "Target": target,
                    "Run": run,
                    "Total_Devices": int(device_df["Device"].nunique(dropna=False)),
                    "Supported_Devices_AUROC": int((device_df["Coverage_Note"] == "ok").sum()),
                    "LowSupport_Devices": int((device_df["Coverage_Note"] == "insufficient_n").sum()),
                    "InsufficientClassCoverage_Devices": int((device_df["Coverage_Note"] == "insufficient_class_coverage").sum()),
                    "Device_AUROC_Min": float(np.min(finite_aurocs)) if finite_aurocs.size >= 1 else np.nan,
                    "Device_AUROC_Max": float(np.max(finite_aurocs)) if finite_aurocs.size >= 1 else np.nan,
                    "Device_AUROC_Spread": float(np.max(finite_aurocs) - np.min(finite_aurocs)) if finite_aurocs.size >= 2 else np.nan,
                }
            )

    return pd.DataFrame(support_rows), pd.DataFrame(summary_rows)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_df = load_base_dataframe()
    fm = load_final_metrics()

    cohort_df = make_cohort_accounting(base_df, fm)
    op_df = make_operating_point_table(base_df, fm)
    delta_df = make_paired_delta_table(base_df, fm)
    subgroup_support_df = make_subgroup_support_table(base_df, fm)
    subgroup_gap_df = make_subgroup_gap_table(base_df, fm)
    device_support_df, device_spread_df = make_device_tables(base_df, fm)

    cohort_path = OUT_DIR / "cohort_accounting_primary_binary.csv"
    op_path = OUT_DIR / "operating_point_comparison_primary_binary.csv"
    delta_path = OUT_DIR / "paired_delta_bootstrap_primary_binary.csv"
    subgroup_support_path = OUT_DIR / "subgroup_support_primary_binary.csv"
    subgroup_gap_path = OUT_DIR / "subgroup_gap_bootstrap_primary_binary.csv"
    device_support_path = OUT_DIR / "device_support_primary_binary.csv"
    device_spread_path = OUT_DIR / "device_spread_summary_primary_binary.csv"

    cohort_df.to_csv(cohort_path, index=False)
    op_df.to_csv(op_path, index=False)
    delta_df.to_csv(delta_path, index=False)
    subgroup_support_df.to_csv(subgroup_support_path, index=False)
    subgroup_gap_df.to_csv(subgroup_gap_path, index=False)
    device_support_df.to_csv(device_support_path, index=False)
    device_spread_df.to_csv(device_spread_path, index=False)

    provenance_payload = {
        "Supplementary_Schema_Version": SUPPLEMENTARY_SCHEMA_VERSION,
        "Support_Code_Fingerprint": CURRENT_SUPPORT_CODE_FINGERPRINT,
        "Pipeline_Code_Fingerprint": get_current_code_fingerprint(),
        "Pipeline_Data_Fingerprint": get_current_data_fingerprint(),
        "Source_Final_Metrics": FINAL_METRICS.name,
        "Generated_Files": [
            cohort_path.name,
            op_path.name,
            delta_path.name,
            subgroup_support_path.name,
            subgroup_gap_path.name,
            device_support_path.name,
            device_spread_path.name,
        ],
    }
    with SUPPORT_PROVENANCE_PATH.open("w", encoding="utf-8") as f:
        json.dump(provenance_payload, f, indent=2)

    print("\nWrote:")
    print(f"  {cohort_path}")
    print(f"  {op_path}")
    print(f"  {delta_path}")
    print(f"  {subgroup_support_path}")
    print(f"  {subgroup_gap_path}")
    print(f"  {device_support_path}")
    print(f"  {device_spread_path}")
    print(f"  {SUPPORT_PROVENANCE_PATH}")

    print("\nThese are supplementary within-cohort support tables.")
    print("They are not the grouped-seed robustness analysis for the reviewer response.")
    print("For grouped split stability, use:")
    print(f"  - {RESULTS_DIR / 'grouped_seed_summary.csv'}")
    print(f"  - {RESULTS_DIR / 'grouped_seed_summary.md'}")

    print("\nUse these supplementary outputs for the revised manuscript:")
    print("  - paired_delta_bootstrap_primary_binary.csv")
    print("      -> within-cohort paired uncertainty table, e.g. ΔAUROC and ΔMCC with 95% CIs")
    print("  - operating_point_comparison_primary_binary.csv")
    print("      -> side-by-side threshold behavior for Benchmark_Paired, Rigorous_AblationOnly, Rigorous_Full")
    print("  - subgroup_support_primary_binary.csv")
    print("      -> subgroup-specific event counts")
    print("  - subgroup_gap_bootstrap_primary_binary.csv")
    print("      -> sex/age AUROC gaps with bootstrap CIs")
    print("  - device_support_primary_binary.csv")
    print("      -> per-device sample support and per-device AUROC")
    print("  - device_spread_summary_primary_binary.csv")
    print("      -> actual device-spread values")


if __name__ == "__main__":
    main()
