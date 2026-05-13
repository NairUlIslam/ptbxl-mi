import os
import sys
import logging
import datetime
import tempfile
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import polars as pl

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import load_data, engineer_targets, evaluate_grouped_split_candidate
from src import pipeline_master

logger = logging.getLogger(__name__)
_LOGGING_CONFIGURED = False

GROUPED_STABILITY_SCHEMA_VERSION = 3
GROUPED_TARGETS = [
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
]
GROUPED_RUN_SPECS = [
    ("Benchmark_Paired", False, False),
    ("Rigorous_AblationOnly", True, False),
    ("Rigorous_Full", True, True),
]
DEFAULT_PERSIST_RUNS = {"Rigorous_Full"}
SUMMARY_METRICS = [
    {"metric": "AUROC", "column": "AUROC", "direction": "higher", "abs_value": False},
    {"metric": "MCC", "column": "MCC", "direction": "higher", "abs_value": False},
    {"metric": "PPV", "column": "PPV", "direction": "higher", "abs_value": False},
    {"metric": "AUPRC", "column": "AUPRC", "direction": "higher", "abs_value": False},
    {"metric": "sex_gap_abs", "column": "sex_gap_abs", "direction": "lower", "abs_value": False},
    {"metric": "age_gap_abs", "column": "age_gap_abs", "direction": "lower", "abs_value": False},
    {"metric": "location_gap_auroc_abs", "column": "location_gap_auroc_abs", "direction": "lower", "abs_value": False},
    {"metric": "sex_fpr_gap_abs", "column": "sex_fpr_gap", "direction": "lower", "abs_value": True},
    {"metric": "fpr_lbbb", "column": "fpr_lbbb", "direction": "lower", "abs_value": False},
    {"metric": "fpr_lvh", "column": "fpr_lvh", "direction": "lower", "abs_value": False},
    {"metric": "omi_fpr_on_acute_target", "column": "omi_fpr_on_acute_target", "direction": "lower", "abs_value": False},
    {"metric": "device_auroc_spread", "column": "device_auroc_spread", "direction": "lower", "abs_value": False},
]
results_dir = project_root / "results"
metrics_out = results_dir / "grouped_seed_metrics.csv"
feasibility_out = results_dir / "grouped_seed_feasibility.csv"
summary_out = results_dir / "grouped_seed_summary.csv"
report_out = results_dir / "grouped_seed_summary.md"
GROUPED_STABILITY_PROVENANCE_FILES = list(pipeline_master.PROVENANCE_FILES) + [Path(__file__).resolve()]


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
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        root_logger.removeHandler(handler)

    file_handler, log_file = _build_log_file("run_grouped_stability", timestamp)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    _LOGGING_CONFIGURED = True
    pipeline_master._LOGGING_CONFIGURED = True
    logger.info(f"Grouped stability logger initialized at {log_file}")


@lru_cache(maxsize=1)
def _current_grouped_stability_fingerprint() -> str:
    base_fingerprint = pipeline_master._fingerprint_paths(
        GROUPED_STABILITY_PROVENANCE_FILES,
        namespace=f"schema:{GROUPED_STABILITY_SCHEMA_VERSION}:grouped_stability:code",
    )
    hasher = hashlib.sha256()
    hasher.update(base_fingerprint.encode("utf-8"))
    hasher.update(pipeline_master._environment_fingerprint_payload().encode("utf-8"))
    return hasher.hexdigest()


CURRENT_GROUPED_STABILITY_FINGERPRINT = _current_grouped_stability_fingerprint()


def _seed_list() -> list[int]:
    raw = os.getenv("ECG_GROUPED_STABILITY_SEEDS", "").strip()
    if raw:
        seeds = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            seeds.append(int(token))
        if not seeds:
            raise ValueError("ECG_GROUPED_STABILITY_SEEDS was set but no valid integer seeds were provided.")
        return seeds
    start = int(os.getenv("ECG_GROUPED_STABILITY_SEED_START", "").strip() or "42")
    count = int(os.getenv("ECG_GROUPED_STABILITY_SEED_COUNT", "").strip() or "10")
    if count <= 0:
        raise ValueError("ECG_GROUPED_STABILITY_SEED_COUNT must be positive.")
    return list(range(start, start + count))


def _persist_seed_artifacts_for_run(run_name: str) -> bool:
    """
    Persist seed-level artifacts only for the main interpretability arm by
    default. This adds negligible compute, moderate disk, and preserves the
    fitted models needed for later shape-function stability checks.
    """
    raw = os.getenv("ECG_GROUPED_STABILITY_PERSIST_RUNS", "").strip()
    if raw:
        persist_runs = {token.strip() for token in raw.split(",") if token.strip()}
    else:
        persist_runs = set(DEFAULT_PERSIST_RUNS)
    return run_name in persist_runs


def _persist_seed_run_names() -> list[str]:
    raw = os.getenv("ECG_GROUPED_STABILITY_PERSIST_RUNS", "").strip()
    if raw:
        return sorted({token.strip() for token in raw.split(",") if token.strip()})
    return sorted(DEFAULT_PERSIST_RUNS)


def _run_applies_harmonization(run_name: str) -> bool:
    for spec_run_name, _, apply_harmonization in GROUPED_RUN_SPECS:
        if spec_run_name == run_name:
            return bool(apply_harmonization)
    return False


def _key_for_row(row: dict, unique_cols: list[str]) -> tuple[str, ...]:
    return tuple(str(row.get(col, "")) for col in unique_cols)


def _dedupe_rows(rows: list[dict], unique_cols: list[str]) -> list[dict]:
    deduped_rev = []
    seen = set()
    for row in reversed(rows):
        key = _key_for_row(row, unique_cols)
        if key in seen:
            continue
        seen.add(key)
        deduped_rev.append(row)
    deduped_rev.reverse()
    return deduped_rev


def _upsert_row(rows: list[dict], new_row: dict, unique_cols: list[str]) -> None:
    key = _key_for_row(new_row, unique_cols)
    rows[:] = [row for row in rows if _key_for_row(row, unique_cols) != key]
    rows.append(new_row)


def _load_existing_rows(out_path: Path, unique_cols: list[str], schema_col: str, schema_version: int) -> list[dict]:
    if not out_path.exists() or out_path.stat().st_size == 0:
        return []
    df = pl.read_csv(out_path)
    rows = df.to_dicts()
    filtered = []
    for row in rows:
        try:
            schema_ok = int(row.get(schema_col, -1)) == schema_version
        except Exception:
            schema_ok = False
        if not schema_ok:
            continue
        if row.get("Grouped_Stability_Code_Fingerprint") != CURRENT_GROUPED_STABILITY_FINGERPRINT:
            continue
        pipeline_fp = row.get("Pipeline_Code_Fingerprint", row.get("Code_Fingerprint"))
        if pipeline_fp != pipeline_master.CURRENT_CODE_FINGERPRINT:
            continue
        if row.get("Data_Fingerprint") != pipeline_master.get_current_data_fingerprint():
            continue
        filtered.append(row)
    return _dedupe_rows(filtered, unique_cols)


def _write_rows(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pl.DataFrame(rows).write_csv(out_path)


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return pipeline_master.hashlib.sha256("|".join(ecg_ids).encode("utf-8")).hexdigest()


def _seed_artifact_stem(run_name: str, target: str, seed: int) -> str:
    return pipeline_master._artifact_stem(run_name, target, artifact_suffix=f"seed{seed}")


def _metadata_value_matches(actual, expected) -> bool:
    return pipeline_master._metadata_matches(actual, expected)


def _single_artifact_value(df: pl.DataFrame, col: str):
    return pipeline_master._single_artifact_value(df, col)


def _seed_row_pipeline_code_fingerprint(row: dict) -> str:
    return str(row.get("Pipeline_Code_Fingerprint", row.get("Code_Fingerprint", "")))


def _seed_artifact_metadata_issue(row: dict, pred_path: Path, target: str, seed: int) -> str | None:
    try:
        pred_df = pl.read_csv(pred_path)
        required_cols = {
            "ecg_id",
            f"pred_{target}",
            "Run",
            "Target",
            "Artifact_Suffix",
            "Code_Fingerprint",
            "Data_Fingerprint",
            "Test_Cohort_SHA256",
            "Test_Cohort_N",
        }
        missing_cols = sorted(required_cols - set(pred_df.columns))
        if missing_cols:
            return f"prediction artifact missing columns {missing_cols}"
        if not pipeline_master._prediction_probability_columns(pred_df, target):
            return "prediction artifact missing probability columns"
        dup_count = pred_df.group_by("ecg_id").len().filter(pl.col("len") > 1).height
        if dup_count > 0:
            return "prediction artifact has duplicated ecg_id values"

        expected = {
            "Run": str(row["Run"]),
            "Target": str(row["Target"]),
            "Artifact_Suffix": f"seed{seed}",
            "Code_Fingerprint": _seed_row_pipeline_code_fingerprint(row),
            "Data_Fingerprint": str(row["Data_Fingerprint"]),
            "Test_Cohort_SHA256": str(row["Test_Cohort_SHA256"]),
            "Test_Cohort_N": int(float(row["Test_Cohort_N"])),
        }
        for col, expected_value in expected.items():
            actual_value = _single_artifact_value(pred_df, col)
            if not _metadata_value_matches(actual_value, expected_value):
                return f"prediction artifact metadata mismatch for {col}"
        if pipeline_master._cohort_sha_from_ids(pred_df["ecg_id"].to_list()) != expected["Test_Cohort_SHA256"]:
            return "prediction artifact cohort SHA mismatch"
        if pred_df.height != expected["Test_Cohort_N"]:
            return "prediction artifact row-count mismatch"
    except Exception as exc:
        return f"invalid prediction artifact: {exc}"
    return None


def _seed_harmonization_metadata_issue(row: dict, harm_path: Path, seed: int) -> str | None:
    if not _run_applies_harmonization(str(row["Run"])):
        return None
    try:
        with open(harm_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = {
            "run": str(row["Run"]),
            "target": str(row["Target"]),
            "artifact_suffix": f"seed{seed}",
            "code_fingerprint": _seed_row_pipeline_code_fingerprint(row),
            "data_fingerprint": str(row["Data_Fingerprint"]),
            "test_cohort_sha256": str(row["Test_Cohort_SHA256"]),
            "test_cohort_n": int(float(row["Test_Cohort_N"])),
        }
        for col, expected_value in expected.items():
            actual_value = meta.get(col)
            if not _metadata_value_matches(actual_value, expected_value):
                return f"harmonization artifact metadata mismatch for {col}"
    except Exception as exc:
        return f"invalid harmonization artifact: {exc}"
    return None


def _persisted_seed_artifacts_exist(run_name: str, target: str, seed: int, row: dict | None = None) -> bool:
    if not _persist_seed_artifacts_for_run(run_name):
        return True

    stem = _seed_artifact_stem(run_name, target, seed)
    pred_path = results_dir / f"predictions_{stem}.csv"
    harm_path = results_dir / f"harmonization_{stem}.json"
    model_matches = list((project_root / "models").glob(f"ebm_{stem}_*.joblib"))
    if not pred_path.exists() or len(model_matches) == 0:
        return False
    if _run_applies_harmonization(run_name) and not harm_path.exists():
        return False
    if row is None:
        return True

    pred_issue = _seed_artifact_metadata_issue(row, pred_path, target, seed)
    if pred_issue is not None:
        logger.warning(
            f"Discarding persisted seed artifacts for run={run_name}, target={target}, seed={seed}: {pred_issue}."
        )
        return False

    if not any(pipeline_master._model_metadata_issue(model_path, row) is None for model_path in model_matches):
        logger.warning(
            f"Discarding persisted seed artifacts for run={run_name}, target={target}, seed={seed}: "
            "no model artifact had matching metadata."
        )
        return False

    if _run_applies_harmonization(run_name):
        harm_issue = _seed_harmonization_metadata_issue(row, harm_path, seed)
        if harm_issue is not None:
            logger.warning(
                f"Discarding persisted seed artifacts for run={run_name}, target={target}, seed={seed}: {harm_issue}."
            )
            return False
    return True


def _split_feasibility_row(target: str, seed: int, train_df: pl.DataFrame, val_df: pl.DataFrame, test_df: pl.DataFrame, split_meta: dict) -> dict:
    return {
        "Grouped_Stability_Schema_Version": GROUPED_STABILITY_SCHEMA_VERSION,
        "Code_Fingerprint": pipeline_master.CURRENT_CODE_FINGERPRINT,
        "Pipeline_Code_Fingerprint": pipeline_master.CURRENT_CODE_FINGERPRINT,
        "Grouped_Stability_Code_Fingerprint": CURRENT_GROUPED_STABILITY_FINGERPRINT,
        "Data_Fingerprint": pipeline_master.get_current_data_fingerprint(),
        "Target": target,
        "Seed": int(seed),
        "Requested_Random_State": int(split_meta["requested_random_state"]),
        "Split_Strategy": str(split_meta["split_strategy"]),
        "Status": str(split_meta["status"]),
        "Coverage_OK": int(split_meta["coverage_ok"]),
        "Grouped_Split_Feasible": int(split_meta["grouped_feasible"]),
        "Missing_Train_Coverage": str(split_meta["missing_train_coverage"]),
        "Train_N": int(train_df.height),
        "Val_N": int(val_df.height),
        "Test_N": int(test_df.height),
        "Test_Cohort_SHA256": _cohort_sha_from_ids(test_df["ecg_id"].to_list()) if "ecg_id" in test_df.columns else "",
    }


def _split_override_tuple(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    split_meta: dict,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """
    Preserve seed-level split provenance when reusing a prespecified grouped
    split inside the master pipeline.
    """
    override_meta = dict(split_meta)
    override_meta.setdefault("requested_split_strategy", "target_aware_grouped")
    override_meta.setdefault("split_search_attempts", 1)
    return train_df, val_df, test_df, override_meta


def _metric_values(df: pd.DataFrame, spec: dict) -> np.ndarray:
    if spec["column"] not in df.columns:
        return np.array([], dtype=float)
    vals = pd.to_numeric(df[spec["column"]], errors="coerce").to_numpy(dtype=float)
    if spec["abs_value"]:
        vals = np.abs(vals)
    return vals


def build_summary(metrics_rows: list[dict], feasibility_rows: list[dict], seeds_requested: list[int]) -> pd.DataFrame:
    if not metrics_rows:
        return pd.DataFrame()

    metrics_df = pd.DataFrame(_dedupe_rows(metrics_rows, ["Run", "Target", "Seed"]))
    feasibility_df = pd.DataFrame(_dedupe_rows(feasibility_rows, ["Target", "Seed"]))
    summary_rows = []

    feasible_by_target = {}
    if not feasibility_df.empty:
        for target, sub in feasibility_df.groupby("Target"):
            feasible_by_target[target] = int(sub["Grouped_Split_Feasible"].sum())

    for (run, target), sub in metrics_df.groupby(["Run", "Target"], sort=True):
        seeds_feasible = feasible_by_target.get(target, int(sub["Seed"].nunique()))
        for spec in SUMMARY_METRICS:
            vals = _metric_values(sub, spec)
            finite_mask = np.isfinite(vals)
            if finite_mask.sum() == 0:
                continue
            finite_vals = vals[finite_mask]
            finite_seeds = sub.loc[finite_mask, "Seed"].to_numpy(dtype=int)
            q1, median, q3 = np.nanpercentile(finite_vals, [25, 50, 75])
            if spec["direction"] == "higher":
                best_idx = int(np.nanargmax(finite_vals))
                worst_idx = int(np.nanargmin(finite_vals))
            else:
                best_idx = int(np.nanargmin(finite_vals))
                worst_idx = int(np.nanargmax(finite_vals))
            summary_rows.append(
                {
                    "Run": run,
                    "Target": target,
                    "Metric": spec["metric"],
                    "Direction": spec["direction"],
                    "Seeds_Requested": int(len(seeds_requested)),
                    "Seeds_Feasible": int(seeds_feasible),
                    "Metric_N": int(finite_mask.sum()),
                    "Mean": float(np.nanmean(finite_vals)),
                    "Median": float(median),
                    "Q1": float(q1),
                    "Q3": float(q3),
                    "IQR": float(q3 - q1),
                    "Min": float(np.nanmin(finite_vals)),
                    "Max": float(np.nanmax(finite_vals)),
                    "Best_Case": float(finite_vals[best_idx]),
                    "Best_Seed": int(finite_seeds[best_idx]),
                    "Worst_Case": float(finite_vals[worst_idx]),
                    "Worst_Seed": int(finite_seeds[worst_idx]),
                }
            )
    return pd.DataFrame(summary_rows)


def write_summary_report(summary_df: pd.DataFrame, feasibility_rows: list[dict], seeds_requested: list[int]) -> None:
    feasibility_df = pd.DataFrame(feasibility_rows)
    lines = [
        "# Grouped Seed Stability Summary",
        "",
        f"- Seeds requested: {len(seeds_requested)}",
        f"- Seed list: {', '.join(str(s) for s in seeds_requested)}",
        f"- Seed-level persisted model runs: {', '.join(_persist_seed_run_names())}",
        "- This analysis is separate from the legacy single-split grouped helper used by pipeline_master.py.",
        "",
        "## Split feasibility",
        "",
    ]

    if feasibility_df.empty:
        lines.append("No feasibility rows were generated.")
    else:
        feasible_tbl = (
            feasibility_df.groupby("Target", as_index=False)
            .agg(
                Seeds_Requested=("Seed", "nunique"),
                Seeds_Feasible=("Grouped_Split_Feasible", "sum"),
                Fallback_To_Canonical=("Status", lambda s: int((s == "fallback_to_canonical").sum())),
                Missing_Train_Coverage=("Status", lambda s: int((s == "grouped_missing_train_coverage").sum())),
            )
            .sort_values("Target")
        )
        lines.append("```")
        lines.append(feasible_tbl.to_string(index=False))
        lines.append("```")

    lines.extend(["", "## Headline metrics", ""])
    if summary_df.empty:
        lines.append("No stability metrics were generated.")
    else:
        headline = summary_df[summary_df["Metric"].isin(["AUROC", "MCC", "PPV", "sex_gap_abs", "age_gap_abs", "fpr_lbbb", "fpr_lvh", "omi_fpr_on_acute_target"])].copy()
        headline = headline.sort_values(["Target", "Run", "Metric"])
        lines.append("```")
        lines.append(headline.to_string(index=False))
        lines.append("```")

    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Grouped stability report saved to {report_out}")


def main() -> None:
    _configure_logging()
    results_dir.mkdir(parents=True, exist_ok=True)

    seeds = _seed_list()
    logger.info(
        f"Running grouped seed stability study for {len(GROUPED_TARGETS)} targets, "
        f"{len(GROUPED_RUN_SPECS)} grouped model arms, and {len(seeds)} prespecified seeds."
    )

    metrics_rows = _load_existing_rows(
        metrics_out,
        unique_cols=["Run", "Target", "Seed"],
        schema_col="Grouped_Stability_Schema_Version",
        schema_version=GROUPED_STABILITY_SCHEMA_VERSION,
    )
    feasibility_rows = _load_existing_rows(
        feasibility_out,
        unique_cols=["Target", "Seed"],
        schema_col="Grouped_Stability_Schema_Version",
        schema_version=GROUPED_STABILITY_SCHEMA_VERSION,
    )
    completed_metrics = {
        (str(r["Run"]), str(r["Target"]), int(r["Seed"]))
        for r in metrics_rows
        if _persisted_seed_artifacts_exist(str(r["Run"]), str(r["Target"]), int(r["Seed"]), r)
    }
    completed_feasibility = {
        (str(r["Target"]), int(r["Seed"]))
        for r in feasibility_rows
    }

    df = load_data()
    df = engineer_targets(df)
    if "is_Paced" in df.columns:
        df = df.filter(pl.col("is_Paced") == 0)

    feasibility_lookup = {
        (str(r["Target"]), int(r["Seed"])): r
        for r in feasibility_rows
    }

    for target in GROUPED_TARGETS:
        for seed in seeds:
            split_tuple = None
            if (target, seed) not in completed_feasibility:
                train_df, val_df, test_df, split_meta = evaluate_grouped_split_candidate(
                    df,
                    target_col=target,
                    random_state=seed,
                )
                split_row = _split_feasibility_row(target, seed, train_df, val_df, test_df, split_meta)
                _upsert_row(feasibility_rows, split_row, ["Target", "Seed"])
                feasibility_lookup[(target, seed)] = split_row
                completed_feasibility.add((target, seed))
                _write_rows(feasibility_rows, feasibility_out)
                split_tuple = _split_override_tuple(train_df, val_df, test_df, split_meta)
                logger.info(
                    f"Seed feasibility: target={target}, seed={seed}, status={split_row['Status']}, "
                    f"train={split_row['Train_N']}, val={split_row['Val_N']}, test={split_row['Test_N']}."
                )

            split_row = feasibility_lookup[(target, seed)]
            if int(split_row["Grouped_Split_Feasible"]) != 1:
                logger.warning(
                    f"Skipping grouped stability training for target={target}, seed={seed} because "
                    f"status={split_row['Status']}."
                )
                continue

            pending_runs = [
                (run_name, run_ablation, apply_harmonization)
                for run_name, run_ablation, apply_harmonization in GROUPED_RUN_SPECS
                if (run_name, target, seed) not in completed_metrics
            ]
            if not pending_runs:
                continue

            if split_tuple is None:
                train_df, val_df, test_df, split_meta = evaluate_grouped_split_candidate(
                    df,
                    target_col=target,
                    random_state=seed,
                )
                split_tuple = _split_override_tuple(train_df, val_df, test_df, split_meta)

            for run_name, run_ablation, apply_harmonization in pending_runs:
                logger.info(f"Running grouped stability row: Run={run_name}, Target={target}, Seed={seed}")
                persist_seed_artifacts = _persist_seed_artifacts_for_run(run_name)
                result = pipeline_master.run_pipeline(
                    run_name,
                    df,
                    run_ablation=run_ablation,
                    target_col=target,
                    splits_override=split_tuple,
                    apply_harmonization=apply_harmonization,
                    artifact_suffix=f"seed{seed}",
                    persist_model=persist_seed_artifacts,
                    persist_predictions=persist_seed_artifacts,
                    persist_harmonization=persist_seed_artifacts,
                )
                result["Grouped_Stability_Schema_Version"] = GROUPED_STABILITY_SCHEMA_VERSION
                result["Pipeline_Code_Fingerprint"] = result["Code_Fingerprint"]
                result["Grouped_Stability_Code_Fingerprint"] = CURRENT_GROUPED_STABILITY_FINGERPRINT
                result["Seed"] = int(seed)
                result["Requested_Random_State"] = str(seed)
                result["Grouped_Split_Status"] = str(split_row["Status"])
                result["Grouped_Split_Feasible"] = int(split_row["Grouped_Split_Feasible"])
                result["Grouped_Coverage_OK"] = int(split_row["Coverage_OK"])
                result["Grouped_Missing_Train_Coverage"] = str(split_row["Missing_Train_Coverage"])
                _upsert_row(metrics_rows, result, ["Run", "Target", "Seed"])
                completed_metrics.add((run_name, target, seed))
                _write_rows(metrics_rows, metrics_out)

    summary_df = build_summary(metrics_rows, feasibility_rows, seeds)
    if not summary_df.empty:
        summary_df.to_csv(summary_out, index=False)
        logger.info(f"Grouped stability summary saved to {summary_out}")
    write_summary_report(summary_df, feasibility_rows, seeds)
    logger.info(f"Grouped stability metrics saved to {metrics_out}")
    logger.info(f"Grouped stability feasibility saved to {feasibility_out}")


if __name__ == "__main__":
    main()
