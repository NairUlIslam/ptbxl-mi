import sys
from pathlib import Path
import datetime
import json
import hashlib
import logging
import numpy as np
import polars as pl

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import PROJECT_ROOT as DATA_ROOT
from src.pipeline_master import get_current_code_fingerprint, get_current_data_fingerprint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)
results_dir = project_root / "results"
metrics_path = results_dir / "final_foundation_metrics.csv"
report_csv_path = results_dir / "defensibility_report.csv"
report_md_path = results_dir / "defensibility_report.md"
CURRENT_CODE_FINGERPRINT = None
CURRENT_DATA_FINGERPRINT = None

BINARY_TARGETS = {
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
}
FAIRNESS_GAP_MAX = 0.05
DEVICE_AUROC_SPREAD_MAX = 0.20
LBBB_FPR_MAX = 0.25
LVH_FPR_MAX = 0.25
OMI_FPR_MAX = 0.35
MIN_SUBGROUP_SUPPORT = 50
NO_ABSTENTION_EPS = 1e-12
REPORT_SCHEMA_VERSION = 8
REQUIRED_HARMONIZATION_BASIS = "all_train_unsupervised"
REQUIRED_METRIC_COLUMNS = {
    "Run",
    "Target",
    "Code_Fingerprint",
    "Data_Fingerprint",
    "Artifact_Suffix",
    "Requested_Split_Strategy",
    "Test_Cohort_SHA256",
    "Test_Cohort_N",
    "Split_Strategy",
    "Requested_Random_State",
    "Split_Search_Attempts",
    "Split_Selection_Status",
    "Train_Cohort_SHA256",
    "Train_Cohort_N",
    "Val_Cohort_SHA256",
    "Val_Cohort_N",
    "Calibration_Method",
    "Decision_Threshold",
    "Decision_Threshold_Status",
    "Val_ECE_Raw",
    "Val_ECE_Calibrated",
    "Val_Brier_Raw",
    "Val_Brier_Calibrated",
    "Coverage_Rate",
    "Abstention_Rate",
    "Prob_Missing_Rate",
    "Pred_Missing_Rate",
    "Bootstrap_Unit",
    "Bootstrap_Valid_Ratio_AUROC",
    "Bootstrap_Valid_Ratio_MCC",
    "Bootstrap_Valid_Ratio_F1",
    "prob_missing_gap_sex_abs",
    "prob_missing_gap_age_abs",
    "pred_missing_gap_sex_abs",
    "pred_missing_gap_age_abs",
    "abstention_gap_sex_abs",
    "abstention_gap_age_abs",
    "n_male",
    "n_female",
    "n_sex_unknown",
    "n_young",
    "n_old",
    "n_age_unknown",
    "sex_gap_abs",
    "age_gap_abs",
    "fpr_n_sex_unknown",
    "device_auroc_spread",
    "anterior_n",
    "inferior_n",
    "n_lbbb_neg",
    "n_lvh_neg",
    "fpr_lbbb",
    "fpr_lvh",
    "omi_fpr_on_acute_target",
    "omi_fpr_n",
}


def _safe_get(row: dict, key: str, default=np.nan):
    return row[key] if key in row else default


def _is_finite_num(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False


def _float_or_nan(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def _str_or_empty(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and not np.isfinite(x):
        return ""
    return str(x)


def _current_data_fingerprint() -> str:
    return str(CURRENT_DATA_FINGERPRINT or get_current_data_fingerprint())


def _current_code_fingerprint() -> str:
    return str(CURRENT_CODE_FINGERPRINT or get_current_code_fingerprint())


def _optional_int_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and not np.isfinite(x):
        return ""
    text = str(x).strip()
    if text == "" or text.lower() == "none":
        return ""
    try:
        return str(int(float(text)))
    except Exception:
        return text


def _expected_artifact_metadata(row: dict) -> dict:
    return {
        "Run": _str_or_empty(_safe_get(row, "Run", "")),
        "Target": _str_or_empty(_safe_get(row, "Target", "")),
        "Artifact_Suffix": _str_or_empty(_safe_get(row, "Artifact_Suffix", "")),
        "Code_Fingerprint": _str_or_empty(_safe_get(row, "Code_Fingerprint", "")),
        "Data_Fingerprint": _str_or_empty(_safe_get(row, "Data_Fingerprint", "")),
        "Requested_Split_Strategy": _str_or_empty(_safe_get(row, "Requested_Split_Strategy", "")),
        "Split_Strategy": _str_or_empty(_safe_get(row, "Split_Strategy", "")),
        "Requested_Random_State": _optional_int_str(_safe_get(row, "Requested_Random_State", "")),
        "Split_Search_Attempts": int(_float_or_nan(_safe_get(row, "Split_Search_Attempts", 0)) or 0),
        "Split_Selection_Status": _str_or_empty(_safe_get(row, "Split_Selection_Status", "")),
        "Train_Cohort_SHA256": _str_or_empty(_safe_get(row, "Train_Cohort_SHA256", "")),
        "Train_Cohort_N": int(_float_or_nan(_safe_get(row, "Train_Cohort_N", 0)) or 0),
        "Val_Cohort_SHA256": _str_or_empty(_safe_get(row, "Val_Cohort_SHA256", "")),
        "Val_Cohort_N": int(_float_or_nan(_safe_get(row, "Val_Cohort_N", 0)) or 0),
        "Test_Cohort_SHA256": _str_or_empty(_safe_get(row, "Test_Cohort_SHA256", "")),
        "Test_Cohort_N": int(_float_or_nan(_safe_get(row, "Test_Cohort_N", 0)) or 0),
    }


def _max_finite(values) -> float:
    finite = []
    for value in values:
        val = _float_or_nan(value)
        if np.isfinite(val):
            finite.append(val)
    return float(max(finite)) if finite else np.nan


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return hashlib.sha256("|".join(ecg_ids).encode("utf-8")).hexdigest()


def _single_value_matches(df: pl.DataFrame, col: str, expected) -> int:
    if col not in df.columns:
        return 0
    vals = df[col].drop_nulls().unique().to_list()
    if len(vals) != 1:
        return 0
    actual = vals[0]
    if isinstance(expected, (int, np.integer)):
        try:
            return int(int(actual) == int(expected))
        except Exception:
            return 0
    return int(str(actual) == str(expected))


def _validate_required_metric_columns(final_metrics: pl.DataFrame) -> list[str]:
    missing_metric_cols = sorted(REQUIRED_METRIC_COLUMNS - set(final_metrics.columns))
    if missing_metric_cols:
        raise ValueError(
            "Cannot build defensibility report from an incomplete metrics file. "
            f"Missing columns: {missing_metric_cols}"
        )
    return missing_metric_cols


def _expected_split_strategy(run_name: str, target: str) -> str:
    if run_name in {"Benchmark"} or "Canonical" in run_name:
        return "canonical_ptbxl"
    if run_name in {"Rigorous", "Rigorous_AblationOnly", "Rigorous_Full"} or "Paired" in run_name:
        return "target_aware_grouped"
    return "canonical_ptbxl"


def _requires_harm_basis_check(run_name: str) -> bool:
    return run_name == "Rigorous_Full"


def _load_device_lookup() -> pl.DataFrame:
    p = DATA_ROOT / "ptbxl_database.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing PTB-XL base file: {p}")
    return pl.read_csv(p).select(["ecg_id", "device"])


def _probability_columns_for_target(pred: pl.DataFrame, target: str) -> list[str]:
    if target in BINARY_TARGETS:
        col = f"prob_{target}"
        return [col] if col in pred.columns else []

    prefix = f"prob_{target}_c"
    cols = [col for col in pred.columns if col.startswith(prefix)]

    def sort_key(name: str):
        suffix = name[len(prefix):]
        try:
            return (0, int(suffix))
        except Exception:
            return (1, suffix)

    return sorted(cols, key=sort_key)


def _artifact_stem(run_name: str, target: str, artifact_suffix: str = "") -> str:
    stem = f"{run_name.lower()}_{target}"
    suffix = artifact_suffix.strip().replace(" ", "_")
    return stem if suffix == "" else f"{stem}_{suffix}"


def _prediction_artifact_status(row: dict, device_lookup: pl.DataFrame) -> dict:
    expected = _expected_artifact_metadata(row)
    run_name = expected["Run"]
    target = expected["Target"]
    expected_sha = expected["Test_Cohort_SHA256"]
    expected_n = float(expected["Test_Cohort_N"])
    artifact_stem = _artifact_stem(run_name, target, expected["Artifact_Suffix"])
    pred_path = results_dir / f"predictions_{artifact_stem}.csv"
    empty = {
        "pred_file_exists": 0,
        "pred_col_exists": 0,
        "prob_col_exists": 0,
        "pred_row_count_ok": 0,
        "pred_cohort_sha_ok": 0,
        "pred_metadata_ok": 0,
        "prob_artifact_ok": 0,
        "pred_artifact_ok": 0,
        "device_pred_coverage_min": np.nan,
        "device_pred_coverage_max": np.nan,
        "device_pred_coverage_spread": np.nan,
        "device_pred_coverage_p10": np.nan,
        "device_prob_coverage_min": np.nan,
        "device_prob_coverage_max": np.nan,
        "device_prob_coverage_spread": np.nan,
        "device_prob_coverage_p10": np.nan,
    }
    if not pred_path.exists():
        return empty

    out = dict(empty)
    out["pred_file_exists"] = 1
    pred = pl.read_csv(pred_path)
    pred_col = f"pred_{target}"
    if pred_col not in pred.columns or "ecg_id" not in pred.columns:
        return out
    out["pred_col_exists"] = 1
    prob_cols = _probability_columns_for_target(pred, target)
    if not prob_cols:
        return out
    out["prob_col_exists"] = 1

    pred_n = pred.height
    pred_sha = _cohort_sha_from_ids(pred["ecg_id"].to_list()) if pred_n > 0 else ""
    out["pred_row_count_ok"] = int(np.isfinite(expected_n) and pred_n == int(expected_n))
    out["pred_cohort_sha_ok"] = int(bool(expected_sha) and pred_sha == expected_sha)

    metadata_ok = all(
        _single_value_matches(pred, col, expected_value) == 1
        for col, expected_value in expected.items()
    )
    out["pred_metadata_ok"] = int(metadata_ok)
    out["prob_artifact_ok"] = int(
        out["prob_col_exists"] == 1
        and out["pred_row_count_ok"] == 1
        and out["pred_cohort_sha_ok"] == 1
        and out["pred_metadata_ok"] == 1
    )
    out["pred_artifact_ok"] = int(
        out["pred_col_exists"] == 1
        and out["prob_col_exists"] == 1
        and out["pred_row_count_ok"] == 1
        and out["pred_cohort_sha_ok"] == 1
        and out["pred_metadata_ok"] == 1
    )
    if out["pred_artifact_ok"] != 1:
        return out

    pred_coverage = pred[pred_col].cast(pl.Float64, strict=False).is_finite().to_numpy()
    prob_arrays = [
        pred[col].cast(pl.Float64, strict=False).to_numpy()
        for col in prob_cols
    ]
    if len(prob_arrays) == 1:
        prob_coverage = np.isfinite(prob_arrays[0])
    else:
        prob_coverage = np.all(
            np.isfinite(np.column_stack(prob_arrays)),
            axis=1,
        )

    pred_cov_df = pred.with_columns([
        pl.Series("__pred_coverage__", pred_coverage.astype(float)),
        pl.Series("__prob_coverage__", prob_coverage.astype(float)),
    ])
    joined = pred_cov_df.join(device_lookup, on="ecg_id", how="left")
    if joined.height == 0:
        return out

    cov_df = (
        joined.group_by("device")
        .agg([
            pl.len().alias("n"),
            pl.col("__pred_coverage__").mean().alias("pred_coverage"),
            pl.col("__prob_coverage__").mean().alias("prob_coverage"),
        ])
        .drop_nulls(["device"])
    )
    if cov_df.height == 0:
        return out

    pred_cov = cov_df["pred_coverage"].to_numpy()
    prob_cov = cov_df["prob_coverage"].to_numpy()
    out.update({
        "device_pred_coverage_min": float(np.nanmin(pred_cov)),
        "device_pred_coverage_max": float(np.nanmax(pred_cov)),
        "device_pred_coverage_spread": float(np.nanmax(pred_cov) - np.nanmin(pred_cov)),
        "device_pred_coverage_p10": float(np.nanpercentile(pred_cov, 10)),
        "device_prob_coverage_min": float(np.nanmin(prob_cov)),
        "device_prob_coverage_max": float(np.nanmax(prob_cov)),
        "device_prob_coverage_spread": float(np.nanmax(prob_cov) - np.nanmin(prob_cov)),
        "device_prob_coverage_p10": float(np.nanpercentile(prob_cov, 10)),
    })
    return out


def _harmonization_coverage(row: dict) -> dict:
    expected = _expected_artifact_metadata(row)
    run_name = expected["Run"]
    target = expected["Target"]
    artifact_stem = _artifact_stem(run_name, target, expected["Artifact_Suffix"])
    harm_path = results_dir / f"harmonization_{artifact_stem}.json"
    if not harm_path.exists():
        return {
            "harm_file_exists": 0,
            "harm_metadata_ok": 0,
            "harm_artifact_ok": 0,
            "harm_basis": "none",
            "harm_device_count": np.nan,
            "harm_device_ge_min_n_count": np.nan,
            "harm_device_ge_min_n_frac": np.nan
        }

    try:
        with open(harm_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning(f"Invalid harmonization artifact {harm_path.name}: {exc}")
        return {
            "harm_file_exists": 1,
            "harm_metadata_ok": 0,
            "harm_artifact_ok": 0,
            "harm_basis": "invalid",
            "harm_device_count": np.nan,
            "harm_device_ge_min_n_count": np.nan,
            "harm_device_ge_min_n_frac": np.nan
        }

    counts = meta.get("device_counts", {})
    try:
        min_n = int(meta.get("min_device_n", 100))
        n_total = len(counts)
        n_ge = int(sum(1 for _, v in counts.items() if int(v) >= min_n))
    except (AttributeError, TypeError, ValueError) as exc:
        logger.warning(f"Invalid harmonization artifact {harm_path.name}: {exc}")
        return {
            "harm_file_exists": 1,
            "harm_metadata_ok": 0,
            "harm_artifact_ok": 0,
            "harm_basis": str(meta.get("basis", "invalid")),
            "harm_device_count": np.nan,
            "harm_device_ge_min_n_count": np.nan,
            "harm_device_ge_min_n_frac": np.nan
        }
    frac = (n_ge / n_total) if n_total > 0 else np.nan
    metadata_ok = int(
        str(meta.get("run", "")) == expected["Run"]
        and str(meta.get("target", "")) == expected["Target"]
        and str(meta.get("artifact_suffix", "")) == expected["Artifact_Suffix"]
        and str(meta.get("code_fingerprint", "")) == expected["Code_Fingerprint"]
        and str(meta.get("data_fingerprint", "")) == expected["Data_Fingerprint"]
        and str(meta.get("requested_split_strategy", "")) == expected["Requested_Split_Strategy"]
        and str(meta.get("split_strategy", "")) == expected["Split_Strategy"]
        and str(meta.get("requested_random_state", "")) == expected["Requested_Random_State"]
        and int(meta.get("split_search_attempts", -1)) == expected["Split_Search_Attempts"]
        and str(meta.get("split_selection_status", "")) == expected["Split_Selection_Status"]
        and str(meta.get("train_cohort_sha256", "")) == expected["Train_Cohort_SHA256"]
        and int(meta.get("train_cohort_n", -1)) == expected["Train_Cohort_N"]
        and str(meta.get("val_cohort_sha256", "")) == expected["Val_Cohort_SHA256"]
        and int(meta.get("val_cohort_n", -1)) == expected["Val_Cohort_N"]
        and str(meta.get("test_cohort_sha256", "")) == expected["Test_Cohort_SHA256"]
        and int(meta.get("test_cohort_n", -1)) == expected["Test_Cohort_N"]
    )
    return {
        "harm_file_exists": 1,
        "harm_metadata_ok": metadata_ok,
        "harm_artifact_ok": metadata_ok,
        "harm_basis": str(meta.get("basis", "unknown")),
        "harm_device_count": float(n_total),
        "harm_device_ge_min_n_count": float(n_ge),
        "harm_device_ge_min_n_frac": float(frac) if np.isfinite(frac) else np.nan
    }


def _bounded_ok(value: float, limit: float) -> int:
    return int(np.isfinite(value) and value <= limit)


def build_defensibility_report(final_metrics: pl.DataFrame) -> pl.DataFrame:
    missing_metric_cols = _validate_required_metric_columns(final_metrics)
    device_lookup = _load_device_lookup()
    current_code_fingerprint = _current_code_fingerprint()
    current_data_fingerprint = _current_data_fingerprint()
    source_metrics_complete_ok = int(len(missing_metric_cols) == 0)
    rows = []
    for row in final_metrics.to_dicts():
        run_name = str(_safe_get(row, "Run", "Unknown"))
        target = str(_safe_get(row, "Target", "Unknown"))
        is_binary = target in BINARY_TARGETS
        code_fingerprint = _str_or_empty(_safe_get(row, "Code_Fingerprint", ""))
        data_fingerprint = _str_or_empty(_safe_get(row, "Data_Fingerprint", ""))
        test_cohort_sha = _str_or_empty(_safe_get(row, "Test_Cohort_SHA256", ""))
        test_cohort_n = _float_or_nan(_safe_get(row, "Test_Cohort_N", np.nan))
        current_code_ok = int(code_fingerprint == current_code_fingerprint)
        current_data_ok = int(data_fingerprint == current_data_fingerprint)
        current_provenance_ok = int(current_code_ok == 1 and current_data_ok == 1)

        split_strategy = str(_safe_get(row, "Split_Strategy", "missing"))
        expected_split = _expected_split_strategy(run_name, target)
        split_ok = int(split_strategy == expected_split)
        requested_split_strategy = _str_or_empty(_safe_get(row, "Requested_Split_Strategy", ""))
        requested_random_state = _optional_int_str(_safe_get(row, "Requested_Random_State", ""))
        split_search_attempts = _float_or_nan(_safe_get(row, "Split_Search_Attempts", np.nan))
        split_selection_status = _str_or_empty(_safe_get(row, "Split_Selection_Status", ""))
        train_cohort_sha = _str_or_empty(_safe_get(row, "Train_Cohort_SHA256", ""))
        train_cohort_n = _float_or_nan(_safe_get(row, "Train_Cohort_N", np.nan))
        val_cohort_sha = _str_or_empty(_safe_get(row, "Val_Cohort_SHA256", ""))
        val_cohort_n = _float_or_nan(_safe_get(row, "Val_Cohort_N", np.nan))
        split_metadata_ok = int(
            bool(requested_split_strategy)
            and bool(split_selection_status)
            and bool(train_cohort_sha)
            and bool(val_cohort_sha)
            and bool(test_cohort_sha)
            and np.isfinite(train_cohort_n) and train_cohort_n > 0
            and np.isfinite(val_cohort_n) and val_cohort_n > 0
            and np.isfinite(test_cohort_n) and test_cohort_n > 0
            and np.isfinite(split_search_attempts) and split_search_attempts >= 0
            and (
                split_strategy != "target_aware_grouped"
                or bool(requested_random_state)
            )
        )

        calibration_method = str(_safe_get(row, "Calibration_Method", "missing"))
        decision_threshold_status = _str_or_empty(_safe_get(row, "Decision_Threshold_Status", ""))

        dthr = _float_or_nan(_safe_get(row, "Decision_Threshold", np.nan))
        dthr_ok = 1 if (
            not is_binary or (
                _is_finite_num(dthr)
                and 0.0 <= dthr <= 1.0
                and bool(decision_threshold_status)
            )
        ) else 0

        ece_raw = _float_or_nan(_safe_get(row, "Val_ECE_Raw", np.nan))
        ece_cal = _float_or_nan(_safe_get(row, "Val_ECE_Calibrated", np.nan))
        brier_raw = _float_or_nan(_safe_get(row, "Val_Brier_Raw", np.nan))
        brier_cal = _float_or_nan(_safe_get(row, "Val_Brier_Calibrated", np.nan))
        ece_improved = np.nan if (not np.isfinite(ece_raw) or not np.isfinite(ece_cal)) else float(ece_raw - ece_cal)
        brier_improved = np.nan if (not np.isfinite(brier_raw) or not np.isfinite(brier_cal)) else float(brier_raw - brier_cal)
        calibration_applicable = int(is_binary)
        if is_binary:
            calibration_diagnostics_ok = int(np.isfinite(ece_cal) and np.isfinite(brier_cal))
            cal_ok = int(
                (not calibration_method.startswith("none"))
                and calibration_diagnostics_ok == 1
            )
        else:
            calibration_diagnostics_ok = np.nan
            cal_ok = np.nan

        coverage = _float_or_nan(_safe_get(row, "Coverage_Rate", np.nan))
        abstention = _float_or_nan(_safe_get(row, "Abstention_Rate", np.nan))
        prob_missing_rate = _float_or_nan(_safe_get(row, "Prob_Missing_Rate", np.nan))
        pred_missing_rate = _float_or_nan(_safe_get(row, "Pred_Missing_Rate", np.nan))
        coverage_ok = int(np.isfinite(coverage) and coverage >= 0.95)
        coverage_applicable = int(
            np.isfinite(coverage)
            and np.isfinite(abstention)
            and np.isfinite(prob_missing_rate)
            and np.isfinite(pred_missing_rate)
            and (
                abstention > NO_ABSTENTION_EPS
                or prob_missing_rate > NO_ABSTENTION_EPS
                or pred_missing_rate > NO_ABSTENTION_EPS
            )
        )

        boot_unit = str(_safe_get(row, "Bootstrap_Unit", "missing"))
        boot_auc = _float_or_nan(_safe_get(row, "Bootstrap_Valid_Ratio_AUROC", np.nan))
        boot_mcc = _float_or_nan(_safe_get(row, "Bootstrap_Valid_Ratio_MCC", np.nan))
        boot_f1 = _float_or_nan(_safe_get(row, "Bootstrap_Valid_Ratio_F1", np.nan))
        bootstrap_ok = int(
            (boot_unit == "patient_cluster")
            and np.isfinite(boot_auc) and boot_auc >= 0.90
            and np.isfinite(boot_mcc) and boot_mcc >= 0.90
            and np.isfinite(boot_f1) and boot_f1 >= 0.90
        )

        sex_miss_gap = _float_or_nan(_safe_get(row, "prob_missing_gap_sex_abs", np.nan))
        age_miss_gap = _float_or_nan(_safe_get(row, "prob_missing_gap_age_abs", np.nan))
        pred_sex_miss_gap = _float_or_nan(_safe_get(row, "pred_missing_gap_sex_abs", np.nan))
        pred_age_miss_gap = _float_or_nan(_safe_get(row, "pred_missing_gap_age_abs", np.nan))
        abstention_sex_gap = _max_finite([
            _safe_get(row, "abstention_gap_sex_abs", np.nan),
            sex_miss_gap,
            pred_sex_miss_gap,
        ])
        abstention_age_gap = _max_finite([
            _safe_get(row, "abstention_gap_age_abs", np.nan),
            age_miss_gap,
            pred_age_miss_gap,
        ])
        abstention_parity_applicable = int(coverage_applicable == 1)
        abstention_parity_ok = int(
            np.isfinite(abstention_sex_gap) and np.isfinite(abstention_age_gap)
            and abstention_sex_gap <= 0.05 and abstention_age_gap <= 0.05
        )

        n_male = _float_or_nan(_safe_get(row, "n_male", np.nan))
        n_female = _float_or_nan(_safe_get(row, "n_female", np.nan))
        n_sex_unknown = _float_or_nan(_safe_get(row, "n_sex_unknown", np.nan))
        n_young = _float_or_nan(_safe_get(row, "n_young", np.nan))
        n_old = _float_or_nan(_safe_get(row, "n_old", np.nan))
        n_age_unknown = _float_or_nan(_safe_get(row, "n_age_unknown", np.nan))
        fairness_support_ok = int(
            np.isfinite(n_male) and np.isfinite(n_female)
            and np.isfinite(n_sex_unknown) and n_sex_unknown == 0
            and np.isfinite(n_young) and np.isfinite(n_old)
            and np.isfinite(n_age_unknown) and n_age_unknown == 0
            and min(n_male, n_female, n_young, n_old) >= MIN_SUBGROUP_SUPPORT
        )
        sex_gap_abs = _float_or_nan(_safe_get(row, "sex_gap_abs", np.nan))
        age_gap_abs = _float_or_nan(_safe_get(row, "age_gap_abs", np.nan))
        fairness_gap_ok = int(
            fairness_support_ok == 1
            and np.isfinite(sex_gap_abs) and np.isfinite(age_gap_abs)
            and sex_gap_abs <= FAIRNESS_GAP_MAX
            and age_gap_abs <= FAIRNESS_GAP_MAX
        )
        sex_fpr_gap = _float_or_nan(_safe_get(row, "sex_fpr_gap", np.nan))
        fpr_male = _float_or_nan(_safe_get(row, "fpr_male", np.nan))
        fpr_female = _float_or_nan(_safe_get(row, "fpr_female", np.nan))
        fpr_n_sex_unknown = _float_or_nan(_safe_get(row, "fpr_n_sex_unknown", np.nan))
        threshold_fairness_applicable = int(
            np.isfinite(sex_fpr_gap)
            and np.isfinite(fpr_male)
            and np.isfinite(fpr_female)
        )
        threshold_fairness_ok = 1 if threshold_fairness_applicable == 0 else int(
            np.isfinite(fpr_n_sex_unknown)
            and fpr_n_sex_unknown == 0
            and abs(sex_fpr_gap) <= FAIRNESS_GAP_MAX
        )

        device_spread = _float_or_nan(_safe_get(row, "device_auroc_spread", np.nan))
        device_bias_applicable = int(np.isfinite(device_spread))
        device_bias_ok = 1 if device_bias_applicable == 0 else _bounded_ok(device_spread, DEVICE_AUROC_SPREAD_MAX)

        anterior_n = _float_or_nan(_safe_get(row, "anterior_n", np.nan))
        inferior_n = _float_or_nan(_safe_get(row, "inferior_n", np.nan))
        clinical_subgroup_applicable = int(is_binary)
        if clinical_subgroup_applicable == 1:
            clinical_subgroup_support_ok = int(
                np.isfinite(anterior_n) and np.isfinite(inferior_n)
                and min(anterior_n, inferior_n) >= MIN_SUBGROUP_SUPPORT
            )
        else:
            clinical_subgroup_support_ok = np.nan

        lbbb_neg_n = _float_or_nan(_safe_get(row, "n_lbbb_neg", np.nan))
        lvh_neg_n = _float_or_nan(_safe_get(row, "n_lvh_neg", np.nan))
        fpr_lbbb = _float_or_nan(_safe_get(row, "fpr_lbbb", np.nan))
        fpr_lvh = _float_or_nan(_safe_get(row, "fpr_lvh", np.nan))
        omi_fpr = _float_or_nan(_safe_get(row, "omi_fpr_on_acute_target", np.nan))
        omi_fpr_n = _float_or_nan(_safe_get(row, "omi_fpr_n", np.nan))

        confounder_checks = []
        confounder_assessed = 0
        confounder_required = 0
        for support_n, metric_v, limit in [
            (lbbb_neg_n, fpr_lbbb, LBBB_FPR_MAX),
            (lvh_neg_n, fpr_lvh, LVH_FPR_MAX),
        ]:
            confounder_required += 1
            if np.isfinite(support_n) and support_n >= MIN_SUBGROUP_SUPPORT:
                confounder_assessed += 1
                confounder_checks.append(metric_v <= limit if np.isfinite(metric_v) else False)
        if target == "acute_stage_MI":
            confounder_required += 1
            if np.isfinite(omi_fpr_n) and omi_fpr_n >= MIN_SUBGROUP_SUPPORT:
                confounder_assessed += 1
                confounder_checks.append(omi_fpr <= OMI_FPR_MAX if np.isfinite(omi_fpr) else False)
        clinical_confounder_applicable = int(confounder_assessed > 0)
        clinical_confounder_ok = 1 if clinical_confounder_applicable == 0 else int(all(confounder_checks))

        harm = _harmonization_coverage(row)
        pred_cov = _prediction_artifact_status(row, device_lookup)
        pred_artifact_ok = int(pred_cov.get("pred_artifact_ok", 0))
        harm_basis_required = int(_requires_harm_basis_check(run_name))
        harm_artifact_ok = 1 if harm_basis_required == 0 else int(harm.get("harm_artifact_ok", 0))
        harm_basis_ok = 1
        if harm_basis_required:
            harm_basis_ok = int(
                harm_artifact_ok == 1
                and harm["harm_basis"] == REQUIRED_HARMONIZATION_BASIS
            )

        checks = [
            source_metrics_complete_ok,
            current_provenance_ok,
            split_ok,
            split_metadata_ok,
            dthr_ok,
            pred_artifact_ok,
            bootstrap_ok,
            fairness_support_ok,
            fairness_gap_ok,
        ]
        if clinical_subgroup_applicable == 1:
            checks.append(clinical_subgroup_support_ok)
        if coverage_applicable == 1:
            checks.append(coverage_ok)
        if abstention_parity_applicable == 1:
            checks.append(abstention_parity_ok)
        if threshold_fairness_applicable == 1:
            checks.append(threshold_fairness_ok)
        if device_bias_applicable == 1:
            checks.append(device_bias_ok)
        if is_binary:
            checks.append(cal_ok)
        if clinical_confounder_applicable == 1:
            checks.append(clinical_confounder_ok)
        if harm_basis_required == 1:
            checks.append(harm_artifact_ok)
            checks.append(harm_basis_ok)
        scored_check_count = len(checks)
        defensibility_score = float(np.mean(checks)) if checks else np.nan
        hard_fail = int(
            source_metrics_complete_ok == 0
            or current_provenance_ok == 0
            or split_ok == 0
            or split_metadata_ok == 0
            or dthr_ok == 0
            or pred_artifact_ok == 0
            or (harm_basis_required == 1 and (harm_artifact_ok == 0 or harm_basis_ok == 0))
        )

        rows.append({
            "Report_Schema_Version": REPORT_SCHEMA_VERSION,
            "Run": run_name,
            "Target": target,
            "Code_Fingerprint": code_fingerprint,
            "Data_Fingerprint": data_fingerprint,
            "Current_Code_Fingerprint": current_code_fingerprint,
            "Current_Data_Fingerprint": current_data_fingerprint,
            "Test_Cohort_SHA256": test_cohort_sha,
            "Test_Cohort_N": test_cohort_n,
            "Source_Metrics_Complete_OK": source_metrics_complete_ok,
            "Missing_Metric_Columns": "|".join(missing_metric_cols),
            "Is_Binary_Target": int(is_binary),
            "Current_Code_Provenance_OK": current_code_ok,
            "Current_Data_Provenance_OK": current_data_ok,
            "Current_Provenance_OK": current_provenance_ok,
            "Expected_Split_Strategy": expected_split,
            "Observed_Split_Strategy": split_strategy,
            "Split_Provenance_OK": split_ok,
            "Requested_Split_Strategy": requested_split_strategy,
            "Requested_Random_State": requested_random_state,
            "Split_Search_Attempts": split_search_attempts,
            "Split_Selection_Status": split_selection_status,
            "Train_Cohort_SHA256": train_cohort_sha,
            "Train_Cohort_N": train_cohort_n,
            "Val_Cohort_SHA256": val_cohort_sha,
            "Val_Cohort_N": val_cohort_n,
            "Split_Metadata_OK": split_metadata_ok,
            "Calibration_Method": calibration_method,
            "Decision_Threshold_Status": decision_threshold_status,
            "Calibration_Check_Applicable": calibration_applicable,
            "Calibration_Available_OK": cal_ok,
            "Calibration_Diagnostics_OK": calibration_diagnostics_ok,
            "Decision_Threshold": dthr,
            "Decision_Threshold_OK": dthr_ok,
            "Val_ECE_Improvement": ece_improved,
            "Val_Brier_Improvement": brier_improved,
            "Coverage_Rate": coverage,
            "Abstention_Rate": abstention,
            "Prob_Missing_Rate": prob_missing_rate,
            "Pred_Missing_Rate": pred_missing_rate,
            "Coverage_Check_Applicable": coverage_applicable,
            "Coverage_OK": coverage_ok,
            "Bootstrap_Unit": boot_unit,
            "Bootstrap_Valid_Ratio_AUROC": boot_auc,
            "Bootstrap_Valid_Ratio_MCC": boot_mcc,
            "Bootstrap_Valid_Ratio_F1": boot_f1,
            "Bootstrap_Diagnostics_OK": bootstrap_ok,
            "Prob_Missing_Gap_Sex_Abs": sex_miss_gap,
            "Prob_Missing_Gap_Age_Abs": age_miss_gap,
            "Pred_Missing_Gap_Sex_Abs": pred_sex_miss_gap,
            "Pred_Missing_Gap_Age_Abs": pred_age_miss_gap,
            "Abstention_Gap_Sex_Abs": abstention_sex_gap,
            "Abstention_Gap_Age_Abs": abstention_age_gap,
            "Abstention_Parity_Applicable": abstention_parity_applicable,
            "Abstention_Parity_OK": abstention_parity_ok,
            "Sex_Gap_Abs": sex_gap_abs,
            "Age_Gap_Abs": age_gap_abs,
            "n_Sex_Unknown": n_sex_unknown,
            "n_Age_Unknown": n_age_unknown,
            "Fairness_Support_OK": fairness_support_ok,
            "Fairness_Gap_OK": fairness_gap_ok,
            "Sex_FPR_Gap": sex_fpr_gap,
            "FPR_Male": fpr_male,
            "FPR_Female": fpr_female,
            "FPR_n_Sex_Unknown": fpr_n_sex_unknown,
            "Threshold_Fairness_Applicable": threshold_fairness_applicable,
            "Threshold_Fairness_OK": threshold_fairness_ok,
            "Device_AUROC_Spread": device_spread,
            "Device_Bias_Applicable": device_bias_applicable,
            "Device_Bias_OK": device_bias_ok,
            "Clinical_Subgroup_Check_Applicable": clinical_subgroup_applicable,
            "Anterior_N": anterior_n,
            "Inferior_N": inferior_n,
            "Clinical_Subgroup_Support_OK": clinical_subgroup_support_ok,
            "n_LBBB_Neg": lbbb_neg_n,
            "n_LVH_Neg": lvh_neg_n,
            "FPR_LBBB": fpr_lbbb,
            "FPR_LVH": fpr_lvh,
            "OMI_FPR_On_Acute_Target": omi_fpr,
            "OMI_FPR_N": omi_fpr_n,
            "Clinical_Confounder_Assessed_Count": confounder_assessed,
            "Clinical_Confounder_Required_Count": confounder_required,
            "Clinical_Confounder_Applicable": clinical_confounder_applicable,
            "Clinical_Confounder_OK": clinical_confounder_ok,
            "Prediction_Artifact_OK": pred_artifact_ok,
            "Harm_Basis_Required": harm_basis_required,
            "Harm_Artifact_OK": harm_artifact_ok,
            "Harm_Basis_OK": harm_basis_ok,
            **harm,
            **pred_cov,
            "Scored_Check_Count": scored_check_count,
            "Defensibility_Score_0_1": defensibility_score,
            "Hard_Fail": hard_fail
        })
    return pl.DataFrame(rows)


def write_markdown_report(report_df: pl.DataFrame):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n = report_df.height
    hard_fail_n = int(report_df["Hard_Fail"].sum()) if n > 0 and "Hard_Fail" in report_df.columns else 0
    mean_score = float(report_df["Defensibility_Score_0_1"].mean()) if n > 0 else np.nan

    top_fail_cols = [
        "Source_Metrics_Complete_OK",
        "Split_Provenance_OK",
        "Split_Metadata_OK",
        "Calibration_Available_OK",
        "Decision_Threshold_OK",
        "Prediction_Artifact_OK",
        "Coverage_OK",
        "Bootstrap_Diagnostics_OK",
        "Abstention_Parity_OK",
        "Fairness_Support_OK",
        "Fairness_Gap_OK",
        "Threshold_Fairness_OK",
        "Device_Bias_OK",
        "Clinical_Subgroup_Support_OK",
        "Clinical_Confounder_OK",
        "Harm_Artifact_OK",
        "Harm_Basis_OK"
    ]

    lines = []
    lines.append("# Defensibility Report")
    lines.append("")
    lines.append(f"Generated: {ts}")
    lines.append(f"Rows audited: {n}")
    lines.append(f"Hard-fail rows: {hard_fail_n}")
    lines.append(f"Mean defensibility score: {mean_score:.3f}" if np.isfinite(mean_score) else "Mean defensibility score: NaN")
    lines.append("")
    lines.append("## Check Failure Counts")
    for col in top_fail_cols:
        if col in report_df.columns:
            vals = report_df[col].to_numpy()
            fail = int(np.sum(vals == 0))
            lines.append(f"- {col}: {fail}")
    lines.append("")
    lines.append("## Lowest-Scoring Rows")

    if n > 0:
        show_cols = [
            "Run", "Target", "Defensibility_Score_0_1", "Hard_Fail",
            "Observed_Split_Strategy", "Calibration_Method",
            "Coverage_Rate", "Abstention_Rate",
            "Prediction_Artifact_OK", "Fairness_Gap_OK", "Threshold_Fairness_OK",
            "Device_Bias_OK", "Clinical_Confounder_OK",
            "Bootstrap_Unit", "Bootstrap_Diagnostics_OK"
        ]
        show_cols = [c for c in show_cols if c in report_df.columns]
        low = report_df.sort("Defensibility_Score_0_1").head(min(8, n)).select(show_cols)
        lines.append("```")
        lines.append(str(low))
        lines.append("```")
    else:
        lines.append("- No rows")
    lines.append("")

    report_md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    logger.info("Building defensibility report...")
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing metrics file: {metrics_path}. Run pipeline_master.py first."
        )
    final_metrics = pl.read_csv(metrics_path)
    report_df = build_defensibility_report(final_metrics)
    report_df.write_csv(report_csv_path)
    write_markdown_report(report_df)
    logger.info(f"Defensibility CSV saved to {report_csv_path}")
    logger.info(f"Defensibility Markdown saved to {report_md_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"Defensibility report generation failed: {e}")
        sys.exit(1)
