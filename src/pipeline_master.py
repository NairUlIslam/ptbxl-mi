import importlib.metadata
import sys
from pathlib import Path
import logging
import datetime
import polars as pl
import numpy as np
import joblib
import json
import hashlib
import time
import tempfile
from functools import lru_cache
from sklearn import metrics as sk_metrics

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import (
    load_data,
    engineer_targets,
    get_split_with_coverage,
    get_split_with_coverage_details,
    validate_splits,
)
from src.pipeline_trainer import GLOBAL_BLACKLIST, get_feature_lists, train_ebm, impute_morph_absence
from src.pipeline_auditor import (
    calculate_global_metrics, audit_clinical_subgroups, 
    audit_confounders, audit_fairness, audit_device_bias,
    audit_omi_false_positives_for_acute, audit_sex_fpr_gap
)
from src.pipeline_binary_utils import (
    build_harmonized_selection_frame,
    finalize_binary_decisions,
    fit_device_harmonizer,
)

logger = logging.getLogger(__name__)
_LOGGING_CONFIGURED = False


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

    file_handler, log_file = _build_log_file("run_master", timestamp)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    _LOGGING_CONFIGURED = True
    logger.info(f"Master logger initialized at {log_file}")


PIPELINE_SCHEMA_VERSION = 12
TARGETS_TO_RUN = [
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
    "target_benchmark_multi",
]
BINARY_TARGETS = {
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
}
RUN_SPECS = [
    ("Benchmark_Canonical", False, False, False),
    ("Rigorous_CanonicalAblation", True, False, False),
    ("Benchmark_Paired", False, True, False),
    ("Rigorous_AblationOnly", True, True, False),
    ("Rigorous_Full", True, True, True),
]

RUNTIME_PACKAGE_CANDIDATES = {
    "numpy": ("numpy",),
    "polars": ("polars",),
    "scikit-learn": ("scikit-learn",),
    "interpret": ("interpret", "interpret-core"),
    "joblib": ("joblib",),
    "pyarrow": ("pyarrow",),
}

PROVENANCE_FILES = [
    project_root / "src" / "__init__.py",
    project_root / "src" / "pipeline_master.py",
    project_root / "src" / "pipeline_loader.py",
    project_root / "src" / "pipeline_trainer.py",
    project_root / "src" / "pipeline_binary_utils.py",
    project_root / "src" / "pipeline_auditor.py",
    # The final paper-facing defensibility score is computed here, so changes
    # to report logic must invalidate prior code fingerprints as well.
    project_root / "src" / "18_defensibility_report.py",
    project_root / "requirements.txt",
]

DATA_PROVENANCE_FILES = [
    project_root / "ptbxl_database.csv",
    project_root / "features" / "12sl_features.csv",
    project_root / "features" / "unig_features.csv",
    project_root / "features" / "ecgdeli_features.csv",
]


def _update_hash_with_file(hasher, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing provenance file required for fingerprinting: {path}")
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)


def _fingerprint_paths(paths: list[Path], namespace: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(namespace.encode("utf-8"))
    for path in sorted(paths, key=lambda p: str(p)):
        try:
            path_label = str(path.relative_to(project_root))
        except ValueError:
            path_label = str(path.resolve())
        hasher.update(path_label.encode("utf-8"))
        _update_hash_with_file(hasher, path)
    return hasher.hexdigest()


def _resolve_runtime_package_version(*candidates: str) -> str:
    for candidate in candidates:
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "missing"


def _environment_fingerprint_payload() -> str:
    payload = {
        "python_implementation": sys.implementation.name,
        "python_version": sys.version.split()[0],
        "packages": {
            logical_name: _resolve_runtime_package_version(*candidates)
            for logical_name, candidates in sorted(RUNTIME_PACKAGE_CANDIDATES.items())
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@lru_cache(maxsize=1)
def _current_code_fingerprint() -> str:
    base_fingerprint = _fingerprint_paths(
        PROVENANCE_FILES,
        namespace=f"schema:{PIPELINE_SCHEMA_VERSION}:code",
    )
    hasher = hashlib.sha256()
    hasher.update(base_fingerprint.encode("utf-8"))
    hasher.update(_environment_fingerprint_payload().encode("utf-8"))
    return hasher.hexdigest()


@lru_cache(maxsize=1)
def _current_data_fingerprint() -> str:
    return _fingerprint_paths(
        DATA_PROVENANCE_FILES,
        namespace=f"schema:{PIPELINE_SCHEMA_VERSION}:data",
    )


def get_current_code_fingerprint() -> str:
    return _current_code_fingerprint()


def get_current_data_fingerprint() -> str:
    return _current_data_fingerprint()


def __getattr__(name: str):
    if name == "CURRENT_CODE_FINGERPRINT":
        return get_current_code_fingerprint()
    if name == "CURRENT_DATA_FINGERPRINT":
        return get_current_data_fingerprint()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _run_requests_target_aware_split(run_name: str, target_col: str, run_ablation: bool) -> bool:
    """
    Keep split intent explicit by run name.
    This lets us compare the firewall on the official PTB-XL test cohort
    without accidentally relabeling a canonical rigorous arm as target-aware.
    """
    if "Canonical" in run_name:
        return False
    if "Paired" in run_name:
        return True
    return bool(run_ablation)


def _load_existing_results(out_path: Path) -> list[dict]:
    """
    Resume helper: reuse completed run/target rows only when they match the
    current metrics schema, code provenance, and input data provenance.
    Old rows are dropped so logic or input changes force a rerun.
    """
    if not out_path.exists() or out_path.stat().st_size == 0:
        return []

    existing_df = pl.read_csv(out_path)
    required = {"Run", "Target"}
    if not required.issubset(set(existing_df.columns)):
        raise ValueError(
            f"Existing metrics file {out_path} is missing required columns {sorted(required)}."
        )

    rows = existing_df.to_dicts()
    deduped = []
    seen = set()
    dropped = 0
    dropped_schema = 0
    dropped_fingerprint = 0
    dropped_data_fingerprint = 0
    dropped_artifacts = 0
    for row in rows:
        version = row.get("Pipeline_Schema_Version")
        fingerprint = row.get("Code_Fingerprint")
        data_fingerprint = row.get("Data_Fingerprint")
        try:
            version_ok = int(version) == PIPELINE_SCHEMA_VERSION
        except Exception:
            version_ok = False
        if not version_ok:
            dropped_schema += 1
            continue
        if fingerprint != get_current_code_fingerprint():
            dropped_fingerprint += 1
            continue
        if data_fingerprint != get_current_data_fingerprint():
            dropped_data_fingerprint += 1
            continue
        artifact_issues = _artifact_issues_for_existing_row(row)
        if artifact_issues:
            dropped_artifacts += 1
            logger.warning(
                f"Resume cleanup: dropping {row.get('Run', 'Unknown')}/{row.get('Target', 'Unknown')} "
                f"because artifacts are incomplete or stale: {'; '.join(artifact_issues)}."
            )
            continue
        key = (str(row["Run"]), str(row["Target"]))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        deduped.append(row)

    if dropped_schema > 0:
        logger.warning(
            f"Resume cleanup: dropped {dropped_schema} stale rows from {out_path.name} "
            f"because Pipeline_Schema_Version != {PIPELINE_SCHEMA_VERSION}."
        )
    if dropped > 0:
        logger.warning(
            f"Resume cleanup: dropped {dropped} duplicate existing rows from {out_path.name} "
            "based on (Run, Target)."
        )
    if dropped_fingerprint > 0:
        logger.warning(
            f"Resume cleanup: dropped {dropped_fingerprint} stale rows from {out_path.name} "
            "because Code_Fingerprint no longer matches the current pipeline code."
        )
    if dropped_data_fingerprint > 0:
        logger.warning(
            f"Resume cleanup: dropped {dropped_data_fingerprint} stale rows from {out_path.name} "
            "because Data_Fingerprint no longer matches the current input data files."
        )
    if dropped_artifacts > 0:
        logger.warning(
            f"Resume cleanup: dropped {dropped_artifacts} rows from {out_path.name} "
            "because required prediction/model/harmonization artifacts were missing or stale."
        )
    return deduped


def _write_results(results: list[dict], out_path: Path) -> None:
    pl.DataFrame(results).write_csv(out_path)


def _artifact_stem(run_name: str, target_col: str, artifact_suffix: str | None = None) -> str:
    stem = f"{run_name.lower()}_{target_col}"
    if artifact_suffix is None:
        return stem
    suffix = str(artifact_suffix).strip().replace(" ", "_")
    if not suffix:
        return stem
    return f"{stem}_{suffix}"


def _artifact_suffix_from_row(row: dict) -> str | None:
    value = row.get("Artifact_Suffix", "")
    if value is None:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    suffix = str(value).strip()
    return suffix or None


def _artifact_stem_from_row(row: dict) -> str:
    return _artifact_stem(
        str(row["Run"]),
        str(row["Target"]),
        artifact_suffix=_artifact_suffix_from_row(row),
    )


def _single_artifact_value(df: pl.DataFrame, col: str):
    if col not in df.columns:
        raise ValueError(f"Artifact is missing metadata column '{col}'.")
    vals = df[col].drop_nulls().unique().to_list()
    if len(vals) != 1:
        raise ValueError(f"Artifact column '{col}' must contain exactly one unique non-null value.")
    return vals[0]


def _cohort_sha_from_ids(ids) -> str:
    ecg_ids = sorted(str(x) for x in ids)
    return hashlib.sha256("|".join(ecg_ids).encode("utf-8")).hexdigest()


def _metadata_matches(actual, expected) -> bool:
    if isinstance(expected, (int, np.integer)):
        try:
            return int(actual) == int(expected)
        except Exception:
            return False
    return str(actual) == str(expected)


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


def _cohort_metadata(df: pl.DataFrame, prefix: str) -> dict:
    cohort_sha = ""
    if "ecg_id" in df.columns:
        cohort_sha = _cohort_sha_from_ids(df["ecg_id"].to_list())
    return {
        f"{prefix}_Cohort_SHA256": cohort_sha,
        f"{prefix}_Cohort_N": int(df.height),
    }


def _artifact_expected_metadata(row: dict) -> dict:
    return {
        "Run": str(row["Run"]),
        "Target": str(row["Target"]),
        "Artifact_Suffix": _artifact_suffix_from_row(row) or "",
        "Code_Fingerprint": str(row["Code_Fingerprint"]),
        "Data_Fingerprint": str(row["Data_Fingerprint"]),
        "Requested_Split_Strategy": str(row.get("Requested_Split_Strategy", "")),
        "Split_Strategy": str(row.get("Split_Strategy", "")),
        "Requested_Random_State": _optional_metadata_int_str(row.get("Requested_Random_State")),
        "Split_Search_Attempts": int(float(row.get("Split_Search_Attempts", 0))),
        "Split_Selection_Status": str(row.get("Split_Selection_Status", "")),
        "Train_Cohort_SHA256": str(row.get("Train_Cohort_SHA256", "")),
        "Train_Cohort_N": int(float(row.get("Train_Cohort_N", 0))),
        "Val_Cohort_SHA256": str(row.get("Val_Cohort_SHA256", "")),
        "Val_Cohort_N": int(float(row.get("Val_Cohort_N", 0))),
        "Test_Cohort_SHA256": str(row["Test_Cohort_SHA256"]),
        "Test_Cohort_N": int(float(row["Test_Cohort_N"])),
    }


def _split_provenance_from_override(
    split_meta,
    requested_split_strategy: str,
    actual_split_strategy: str,
) -> dict:
    if isinstance(split_meta, dict):
        return {
            "requested_split_strategy": str(split_meta.get("requested_split_strategy", requested_split_strategy)),
            "split_strategy": str(split_meta.get("split_strategy", actual_split_strategy)),
            "requested_random_state": split_meta.get("requested_random_state"),
            "split_search_attempts": int(split_meta.get("split_search_attempts", 0)),
            "coverage_ok": int(bool(split_meta.get("coverage_ok", True))),
            "grouped_feasible": int(bool(split_meta.get("grouped_feasible", actual_split_strategy == "target_aware_grouped"))),
            "missing_train_coverage": str(split_meta.get("missing_train_coverage", "")),
            "status": str(split_meta.get("status", "override")),
        }
    if isinstance(split_meta, str):
        return {
            "requested_split_strategy": requested_split_strategy,
            "split_strategy": split_meta,
            "requested_random_state": None,
            "split_search_attempts": 0,
            "coverage_ok": 1,
            "grouped_feasible": int(split_meta == "target_aware_grouped"),
            "missing_train_coverage": "",
            "status": "override",
        }
    if isinstance(split_meta, bool):
        actual = "canonical_ptbxl_fallback" if split_meta else actual_split_strategy
        return {
            "requested_split_strategy": requested_split_strategy,
            "split_strategy": actual,
            "requested_random_state": None,
            "split_search_attempts": 0,
            "coverage_ok": 1,
            "grouped_feasible": int(actual == "target_aware_grouped"),
            "missing_train_coverage": "",
            "status": "override",
        }
    raise TypeError(f"Unsupported split metadata type: {type(split_meta)}")


def _prediction_probability_columns(pred_df: pl.DataFrame, target_col: str) -> list[str]:
    if target_col in BINARY_TARGETS:
        col = f"prob_{target_col}"
        return [col] if col in pred_df.columns else []

    prefix = f"prob_{target_col}_c"
    cols = [col for col in pred_df.columns if col.startswith(prefix)]

    def sort_key(name: str):
        suffix = name[len(prefix):]
        try:
            return (0, int(suffix))
        except Exception:
            return (1, suffix)

    return sorted(cols, key=sort_key)


def _prediction_artifact_issue(row: dict) -> str | None:
    stem = _artifact_stem_from_row(row)
    pred_path = project_root / "results" / f"predictions_{stem}.csv"
    if not pred_path.exists():
        return f"missing prediction artifact {pred_path.name}"
    if pred_path.stat().st_size == 0:
        return f"empty prediction artifact {pred_path.name}"

    try:
        pred_df = pl.read_csv(pred_path)
        target_col = str(row["Target"])
        required_cols = {"ecg_id", f"pred_{target_col}", *list(_artifact_expected_metadata(row).keys())}
        missing_cols = sorted(required_cols - set(pred_df.columns))
        if missing_cols:
            return f"prediction artifact {pred_path.name} missing columns {missing_cols}"
        if not _prediction_probability_columns(pred_df, target_col):
            return f"prediction artifact {pred_path.name} missing probability columns"
        dup_count = pred_df.group_by("ecg_id").len().filter(pl.col("len") > 1).height
        if dup_count > 0:
            return f"prediction artifact {pred_path.name} has duplicated ecg_id values"

        expected = _artifact_expected_metadata(row)
        for col, expected_value in expected.items():
            actual_value = _single_artifact_value(pred_df, col)
            if not _metadata_matches(actual_value, expected_value):
                return f"prediction artifact {pred_path.name} metadata mismatch for {col}"

        actual_sha = _cohort_sha_from_ids(pred_df["ecg_id"].to_list())
        if actual_sha != expected["Test_Cohort_SHA256"]:
            return f"prediction artifact {pred_path.name} cohort SHA mismatch"
        if pred_df.height != expected["Test_Cohort_N"]:
            return f"prediction artifact {pred_path.name} row-count mismatch"
    except Exception as exc:
        return f"invalid prediction artifact {pred_path.name}: {exc}"
    return None


def _model_artifact_issue(row: dict) -> str | None:
    stem = _artifact_stem_from_row(row)
    model_matches = sorted((project_root / "models").glob(f"ebm_{stem}_*.joblib"))
    if not model_matches:
        return f"missing model artifact ebm_{stem}_*.joblib"
    issues = []
    for model_path in model_matches:
        issue = _model_metadata_issue(model_path, row)
        if issue is None:
            return None
        issues.append(issue)
    preview = "; ".join(issues[:3])
    tail = "; ..." if len(issues) > 3 else ""
    return f"no model artifact for ebm_{stem}_*.joblib had matching metadata: {preview}{tail}"


def _row_requires_harmonization_artifact(row: dict) -> bool:
    run_name = str(row["Run"])
    for spec_run_name, _, _, apply_harmonization in RUN_SPECS:
        if spec_run_name == run_name and apply_harmonization:
            return True
    basis = str(row.get("Harmonization_Basis", "none")).strip().lower()
    return basis not in {"", "none", "nan"}


def _harmonization_artifact_issue(row: dict) -> str | None:
    if not _row_requires_harmonization_artifact(row):
        return None

    stem = _artifact_stem_from_row(row)
    harm_path = project_root / "results" / f"harmonization_{stem}.json"
    if not harm_path.exists():
        return f"missing harmonization artifact {harm_path.name}"

    try:
        with open(harm_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = _artifact_expected_metadata(row)
        expected_map = {
            "run": expected["Run"],
            "target": expected["Target"],
            "artifact_suffix": expected["Artifact_Suffix"],
            "code_fingerprint": expected["Code_Fingerprint"],
            "data_fingerprint": expected["Data_Fingerprint"],
            "requested_split_strategy": expected["Requested_Split_Strategy"],
            "split_strategy": expected["Split_Strategy"],
            "requested_random_state": expected["Requested_Random_State"],
            "split_search_attempts": expected["Split_Search_Attempts"],
            "split_selection_status": expected["Split_Selection_Status"],
            "train_cohort_sha256": expected["Train_Cohort_SHA256"],
            "train_cohort_n": expected["Train_Cohort_N"],
            "val_cohort_sha256": expected["Val_Cohort_SHA256"],
            "val_cohort_n": expected["Val_Cohort_N"],
            "test_cohort_sha256": expected["Test_Cohort_SHA256"],
            "test_cohort_n": expected["Test_Cohort_N"],
        }
        for col, expected_value in expected_map.items():
            actual_value = meta.get(col)
            if not _metadata_matches(actual_value, expected_value):
                return f"harmonization artifact {harm_path.name} metadata mismatch for {col}"
    except Exception as exc:
        return f"invalid harmonization artifact {harm_path.name}: {exc}"
    return None


def _model_metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(".metadata.json")


def _model_metadata_issue(model_path: Path, row: dict) -> str | None:
    meta_path = _model_metadata_path(model_path)
    if not meta_path.exists():
        return f"missing model metadata sidecar {meta_path.name}"
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = _artifact_expected_metadata(row)
        expected["Probability_Classes"] = str(row.get("Probability_Classes", ""))
        expected["Model_Artifact_Name"] = model_path.name
        for col, expected_value in expected.items():
            actual_value = meta.get(col)
            if not _metadata_matches(actual_value, expected_value):
                return f"model metadata {meta_path.name} mismatch for {col}"
    except Exception as exc:
        return f"invalid model metadata {meta_path.name}: {exc}"
    return None


def _artifact_issues_for_existing_row(row: dict) -> list[str]:
    issues = []
    for checker in (_prediction_artifact_issue, _model_artifact_issue, _harmonization_artifact_issue):
        issue = checker(row)
        if issue is not None:
            issues.append(issue)
    return issues


def _model_class_labels(model, expected_n_cols: int, target_col: str) -> list[int]:
    raw_classes = getattr(model, "classes_", None)
    if raw_classes is None:
        raise ValueError(
            f"Model for {target_col} does not expose classes_; cannot map predict_proba columns safely."
        )
    class_arr = np.asarray(raw_classes)
    if class_arr.ndim != 1 or class_arr.size != expected_n_cols:
        raise ValueError(
            f"Model classes_ do not match predict_proba columns for {target_col}: "
            f"classes={class_arr.tolist()}, n_prob_cols={expected_n_cols}."
        )

    labels = []
    for raw_label in class_arr:
        try:
            label_float = float(raw_label)
        except Exception as exc:
            raise ValueError(f"Non-numeric class label for {target_col}: {raw_label!r}") from exc
        if not np.isfinite(label_float) or not label_float.is_integer() or label_float < 0:
            raise ValueError(f"Unsupported class label for {target_col}: {raw_label!r}")
        labels.append(int(label_float))
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate class labels for {target_col}: {labels}")
    return labels


def _validate_eval_classes_are_model_classes(
    class_labels: list[int],
    y_val: pl.Series,
    y_test: pl.Series,
    target_col: str,
) -> None:
    def finite_label_set(series: pl.Series) -> set[int]:
        labels = set()
        for raw_label in series.drop_nulls().unique().to_list():
            label_float = float(raw_label)
            if not np.isfinite(label_float):
                raise ValueError(f"Evaluation split for {target_col} contains non-finite labels.")
            if not label_float.is_integer():
                raise ValueError(f"Evaluation split for {target_col} contains non-integer labels.")
            labels.add(int(label_float))
        return labels

    model_class_set = set(class_labels)
    eval_classes = finite_label_set(y_val)
    eval_classes.update(finite_label_set(y_test))
    missing = sorted(eval_classes - model_class_set)
    if missing:
        raise ValueError(
            f"Evaluation split for {target_col} contains classes not present in model.classes_: {missing}"
        )


def _align_binary_probability_matrices(
    val_probs_raw: np.ndarray,
    probs_raw: np.ndarray,
    class_labels: list[int],
    target_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    if sorted(class_labels) != [0, 1]:
        raise ValueError(
            f"Binary target {target_col} expected model.classes_ [0, 1], found {class_labels}."
        )
    ordered_indices = [class_labels.index(0), class_labels.index(1)]
    return val_probs_raw[:, ordered_indices], probs_raw[:, ordered_indices]


def _known_label_space_for_target(target_col: str) -> list[int]:
    if target_col == "target_stage_multi":
        return [0, 1, 2, 3, 4]
    if target_col == "target_benchmark_multi":
        return [0, 1, 2, 3, 4, 5, 6]
    return []


def _dense_multiclass_probabilities(
    probs_raw: np.ndarray,
    class_labels: list[int],
    target_col: str,
) -> np.ndarray:
    n_rows = probs_raw.shape[0]
    label_space = class_labels + _known_label_space_for_target(target_col)
    n_dense_classes = max(label_space) + 1
    dense_probs = np.full((n_rows, n_dense_classes), np.nan, dtype=float)
    valid_prob_rows = np.all(np.isfinite(probs_raw), axis=1)
    if np.any(valid_prob_rows):
        dense_probs[valid_prob_rows, :] = 0.0
        for source_idx, class_label in enumerate(class_labels):
            dense_probs[valid_prob_rows, class_label] = probs_raw[valid_prob_rows, source_idx]
    return dense_probs


def _multiclass_predictions_from_probabilities(probs_raw: np.ndarray, class_labels: list[int]) -> np.ndarray:
    valid_prob_rows = np.all(np.isfinite(probs_raw), axis=1)
    preds = np.full(probs_raw.shape[0], np.nan, dtype=float)
    if np.any(valid_prob_rows):
        labels = np.asarray(class_labels, dtype=float)
        pred_indices = np.argmax(probs_raw[valid_prob_rows], axis=1)
        preds[valid_prob_rows] = labels[pred_indices]
    return preds


def _multiclass_probability_column_name(target_col: str, class_label: int) -> str:
    return f"prob_{target_col}_c{class_label}"


def _positive_states_for_target(target_col: str) -> list[int]:
    if target_col in BINARY_TARGETS:
        return [1]
    if target_col == "target_stage_multi":
        # Any explicit or unknown MI-stage class is condition-positive.
        return [1, 2, 3, 4]
    if target_col == "target_benchmark_multi":
        return [1]
    raise ValueError(
        f"Unknown target '{target_col}' for positive-state auditing. "
        "Declare explicit positive classes before computing derived metrics."
    )


def _get_split_with_coverage(
    df: pl.DataFrame,
    target_col: str,
    use_target_aware: bool,
    max_attempts: int = 12
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, str]:
    return get_split_with_coverage(
        df,
        target_col=target_col,
        use_target_aware=use_target_aware,
        max_attempts=max_attempts,
    )


def _get_split_with_coverage_details(
    df: pl.DataFrame,
    target_col: str,
    use_target_aware: bool,
    max_attempts: int = 12,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    return get_split_with_coverage_details(
        df,
        target_col=target_col,
        use_target_aware=use_target_aware,
        max_attempts=max_attempts,
    )

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    if valid.sum() == 0:
        return np.nan
    y = y_true[valid].astype(int)
    p = np.clip(y_prob[valid], 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        left = edges[i]
        right = edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        if not np.any(mask):
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)

def run_pipeline(
    run_name,
    df,
    run_ablation,
    target_col="target_MI",
    splits_override=None,
    apply_harmonization: bool = False,
    artifact_suffix: str | None = None,
    persist_model: bool = True,
    persist_predictions: bool = True,
    persist_harmonization: bool = True,
):
    """
    Executes one pipeline run (Benchmark or Rigorous).
    """
    _configure_logging()
    logger.info(f"--- Starting Run: {run_name} (Ablation={run_ablation}, Target={target_col}) ---")
    t0 = time.time()
    
    # Remove paced rhythms to avoid nonsensical ST/QRS learning
    if "is_Paced" in df.columns:
        df = df.filter(pl.col("is_Paced") == 0)
    
    # 1. Split FIRST (to avoid leaking test/val info into feature selection)
    # Benchmark keeps canonical PTB-XL folds for literature comparability.
    use_target_aware_requested = _run_requests_target_aware_split(
        run_name,
        target_col=target_col,
        run_ablation=run_ablation
    )
    requested_split_strategy = "target_aware_grouped" if use_target_aware_requested else "canonical_ptbxl"
    actual_split_strategy = requested_split_strategy
    artifact_stem = _artifact_stem(run_name, target_col, artifact_suffix=artifact_suffix)
    current_code_fingerprint = get_current_code_fingerprint()
    current_data_fingerprint = get_current_data_fingerprint()
    split_provenance = {
        "requested_split_strategy": requested_split_strategy,
        "split_strategy": actual_split_strategy,
        "requested_random_state": None,
        "split_search_attempts": 0,
        "coverage_ok": 1,
        "grouped_feasible": int(actual_split_strategy == "target_aware_grouped"),
        "missing_train_coverage": "",
        "status": "override",
    }
    if splits_override is not None:
        if len(splits_override) == 4:
            train_df, val_df, test_df, split_meta = splits_override
            if isinstance(split_meta, str):
                actual_split_strategy = split_meta
            elif isinstance(split_meta, bool):
                actual_split_strategy = "canonical_ptbxl_fallback" if split_meta else requested_split_strategy
            elif isinstance(split_meta, dict):
                actual_split_strategy = str(split_meta.get("split_strategy", requested_split_strategy))
            else:
                raise TypeError(f"Unsupported split metadata type: {type(split_meta)}")
            split_provenance = _split_provenance_from_override(
                split_meta,
                requested_split_strategy=requested_split_strategy,
                actual_split_strategy=actual_split_strategy,
            )
        else:
            train_df, val_df, test_df = splits_override
        train_df = train_df.clone()
        val_df = val_df.clone()
        test_df = test_df.clone()
        if "is_Paced" in train_df.columns:
            train_df = train_df.filter(pl.col("is_Paced") == 0)
        if "is_Paced" in val_df.columns:
            val_df = val_df.filter(pl.col("is_Paced") == 0)
        if "is_Paced" in test_df.columns:
            test_df = test_df.filter(pl.col("is_Paced") == 0)
    else:
        train_df, val_df, test_df, split_provenance = _get_split_with_coverage_details(
            df,
            target_col=target_col,
            use_target_aware=use_target_aware_requested
        )
        actual_split_strategy = str(split_provenance["split_strategy"])
        train_df = train_df.clone()
        val_df = val_df.clone()
        test_df = test_df.clone()
    validate_splits(train_df, val_df, test_df, expected_total_rows=df.height)
    if train_df.height == 0 or val_df.height == 0 or test_df.height == 0:
        raise ValueError("One or more splits are empty; cannot run pipeline.")
    if train_df[target_col].n_unique() < 2:
        raise ValueError(f"Training split for {target_col} has a single class; cannot train classifier.")
    train_cohort_meta = _cohort_metadata(train_df, "Train")
    val_cohort_meta = _cohort_metadata(val_df, "Val")
    test_cohort_meta = _cohort_metadata(test_df, "Test")
    test_cohort_sha = test_cohort_meta["Test_Cohort_SHA256"]
    test_cohort_n = test_cohort_meta["Test_Cohort_N"]
    logger.info(
        f"Split sizes for {target_col}: train={train_df.height}, val={val_df.height}, test={test_df.height}"
    )

    # 2. Feature Selection (using TRAIN ONLY for garbage collector thresholds)
    selection_df = train_df
    if apply_harmonization and "device" in train_df.columns:
        selection_candidate_cols = [col for col in train_df.columns if col not in GLOBAL_BLACKLIST]
        selection_df, selection_harm_meta = build_harmonized_selection_frame(
            train_df,
            selection_candidate_cols,
        )
        if selection_harm_meta is None:
            logger.info(
                "Device harmonization requested, but feature selection is using the raw train representation "
                "because harmonization was unavailable for the candidate columns."
            )
        else:
            logger.info(
                "Feature selection is using the harmonized train representation so pruning matches the "
                f"device-normalized model inputs (basis={selection_harm_meta.get('basis', 'unknown')})."
            )

    features, feature_selection_meta = get_feature_lists(
        selection_df,
        run_ablation=run_ablation,
        target_col=target_col,
        return_metadata=True,
    )
    logger.info(
        f"Selected {len(features)} features (based on train split; "
        f"pre_corr={feature_selection_meta['surviving_feature_count_pre_corr']}, "
        f"corr_drop={feature_selection_meta['corr_dropped_feature_count']})."
    )
    
    # 3. Train
    train_df_model = impute_morph_absence(train_df, features)
    val_df_model = impute_morph_absence(val_df, features)
    test_df_model = impute_morph_absence(test_df, features)

    harmonization_basis = "none"
    if apply_harmonization and "device" in train_df_model.columns:
        harmonizer = fit_device_harmonizer(train_df_model, features)
        if harmonizer is None:
            X_train = train_df_model.select(features).to_pandas()
            X_val = val_df_model.select(features).to_pandas()
            X_test = test_df_model.select(features).to_pandas()
        else:
            transform, harm_meta, _ = harmonizer
            X_train = transform(train_df_model)
            X_val = transform(val_df_model)
            X_test = transform(test_df_model)
            harmonization_basis = harm_meta.get("basis", "unknown")
            harm_meta = {
                **harm_meta,
                "run": run_name,
                "target": target_col,
                "artifact_suffix": artifact_suffix or "",
                "code_fingerprint": current_code_fingerprint,
                "data_fingerprint": current_data_fingerprint,
                "requested_split_strategy": requested_split_strategy,
                "split_strategy": actual_split_strategy,
                "requested_random_state": _optional_metadata_int_str(split_provenance.get("requested_random_state")),
                "split_search_attempts": int(split_provenance.get("split_search_attempts", 0)),
                "split_selection_status": str(split_provenance.get("status", "override")),
                "train_cohort_sha256": train_cohort_meta["Train_Cohort_SHA256"],
                "train_cohort_n": train_cohort_meta["Train_Cohort_N"],
                "val_cohort_sha256": val_cohort_meta["Val_Cohort_SHA256"],
                "val_cohort_n": val_cohort_meta["Val_Cohort_N"],
                "test_cohort_sha256": test_cohort_sha,
                "test_cohort_n": test_cohort_n,
            }
            if persist_harmonization:
                harm_path = project_root / "results" / f"harmonization_{artifact_stem}.json"
                harm_path.parent.mkdir(parents=True, exist_ok=True)
                with open(harm_path, "w", encoding="utf-8") as f:
                    json.dump(harm_meta, f, indent=2)
                logger.info(f"Harmonization metadata saved to {harm_path}")
    else:
        X_train = train_df_model.select(features).to_pandas()
        X_val = val_df_model.select(features).to_pandas()
        X_test = test_df_model.select(features).to_pandas()
    y_train = train_df[target_col]
    y_val = val_df[target_col]
    
    model = train_ebm(X_train, y_train, feature_names=features)
    model_path: Path | None = None
    if persist_model:
        model_dir = project_root / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = model_dir / f"ebm_{artifact_stem}_{run_timestamp}.joblib"
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
    
    # 4. Predict (Fold 10)
    logger.info("Predicting on Test Set...")
    # Get probabilities
    val_probs_raw = np.asarray(model.predict_proba(X_val), dtype=float)
    probs_raw = np.asarray(model.predict_proba(X_test), dtype=float)
    if val_probs_raw.ndim != 2 or probs_raw.ndim != 2 or val_probs_raw.shape[1] < 2 or probs_raw.shape[1] < 2:
        raise ValueError(
            f"Unexpected predict_proba output shape for {target_col}: "
            f"val={getattr(val_probs_raw, 'shape', None)}, test={getattr(probs_raw, 'shape', None)}"
        )
    if val_probs_raw.shape[1] != probs_raw.shape[1]:
        raise ValueError(
            f"Validation/test predict_proba class-count mismatch for {target_col}: "
            f"val={val_probs_raw.shape[1]}, test={probs_raw.shape[1]}."
        )
    class_labels = _model_class_labels(model, expected_n_cols=probs_raw.shape[1], target_col=target_col)
    _validate_eval_classes_are_model_classes(class_labels, y_val, test_df[target_col], target_col)
    probability_classes = "|".join(str(label) for label in class_labels)
    if model_path is not None:
        model_meta = {
            "Model_Artifact_Name": model_path.name,
            "Run": run_name,
            "Target": target_col,
            "Artifact_Suffix": artifact_suffix or "",
            "Probability_Classes": probability_classes,
            "Code_Fingerprint": current_code_fingerprint,
            "Data_Fingerprint": current_data_fingerprint,
            "Requested_Split_Strategy": requested_split_strategy,
            "Split_Strategy": actual_split_strategy,
            "Requested_Random_State": _optional_metadata_int_str(split_provenance.get("requested_random_state")),
            "Split_Search_Attempts": int(split_provenance.get("split_search_attempts", 0)),
            "Split_Selection_Status": str(split_provenance.get("status", "override")),
            "Train_Cohort_SHA256": train_cohort_meta["Train_Cohort_SHA256"],
            "Train_Cohort_N": train_cohort_meta["Train_Cohort_N"],
            "Val_Cohort_SHA256": val_cohort_meta["Val_Cohort_SHA256"],
            "Val_Cohort_N": val_cohort_meta["Val_Cohort_N"],
            "Test_Cohort_SHA256": test_cohort_sha,
            "Test_Cohort_N": test_cohort_n,
        }
        model_meta_path = _model_metadata_path(model_path)
        with open(model_meta_path, "w", encoding="utf-8") as f:
            json.dump(model_meta, f, indent=2)
        logger.info(f"Model metadata saved to {model_meta_path}")
    calibration_method = "none_multiclass"
    decision_threshold = np.nan
    decision_threshold_raw = np.nan
    decision_threshold_status = "not_applicable_multiclass"
    if target_col in BINARY_TARGETS:
        val_probs_binary, probs_binary = _align_binary_probability_matrices(
            val_probs_raw,
            probs_raw,
            class_labels=class_labels,
            target_col=target_col,
        )
        binary_eval = finalize_binary_decisions(
            y_val.to_numpy(),
            val_probs_binary,
            probs_binary,
            target_col=target_col,
        )
        probs = binary_eval["prob_target_cal"]
        preds = binary_eval["pred_target"]
        threshold_y = binary_eval["threshold_y"]
        threshold_probs_raw = binary_eval["threshold_probs_raw"]
        threshold_probs_cal = binary_eval["threshold_probs_cal"]
        calibration_method = binary_eval["calibration_method"]
        decision_threshold = binary_eval["decision_threshold"]
        decision_threshold_raw = binary_eval["decision_threshold_raw"]
        decision_threshold_status = binary_eval["decision_threshold_status"]
        logger.info(
            f"Binary operating point for {target_col}: calibration={calibration_method}, threshold={decision_threshold:.3f}"
        )
        prob_series = pl.Series(f"prob_{target_col}", probs)
        pred_df = pl.DataFrame({
            "ecg_id": test_df["ecg_id"],
            f"prob_{target_col}": probs,
            f"pred_{target_col}": preds
        })
    else:
        # Multiclass rows with any non-finite probability are abstentions, not
        # forced class calls. This preserves missingness for downstream audits.
        dense_probs = _dense_multiclass_probabilities(probs_raw, class_labels, target_col=target_col)
        preds = _multiclass_predictions_from_probabilities(probs_raw, class_labels)
        probs_list = dense_probs.tolist()
        prob_series = pl.Series(f"prob_{target_col}", probs_list, dtype=pl.List(pl.Float64))
    
    # Persist raw predictions immediately
    if target_col not in BINARY_TARGETS:
        prob_cols = {
            _multiclass_probability_column_name(target_col, class_label): probs_raw[:, i]
            for i, class_label in enumerate(class_labels)
        }
        pred_df = pl.DataFrame({
            "ecg_id": test_df["ecg_id"],
            f"pred_{target_col}": preds,
            **prob_cols
        })
    pred_df = pred_df.with_columns([
        pl.lit(run_name).alias("Run"),
        pl.lit(target_col).alias("Target"),
        pl.lit(artifact_suffix or "").alias("Artifact_Suffix"),
        pl.lit(probability_classes).alias("Probability_Classes"),
        pl.lit(current_code_fingerprint).alias("Code_Fingerprint"),
        pl.lit(current_data_fingerprint).alias("Data_Fingerprint"),
        pl.lit(requested_split_strategy).alias("Requested_Split_Strategy"),
        pl.lit(actual_split_strategy).alias("Split_Strategy"),
        pl.lit(_optional_metadata_int_str(split_provenance.get("requested_random_state"))).alias("Requested_Random_State"),
        pl.lit(int(split_provenance.get("split_search_attempts", 0))).alias("Split_Search_Attempts"),
        pl.lit(str(split_provenance.get("status", "override"))).alias("Split_Selection_Status"),
        pl.lit(train_cohort_meta["Train_Cohort_SHA256"]).alias("Train_Cohort_SHA256"),
        pl.lit(train_cohort_meta["Train_Cohort_N"]).alias("Train_Cohort_N"),
        pl.lit(val_cohort_meta["Val_Cohort_SHA256"]).alias("Val_Cohort_SHA256"),
        pl.lit(val_cohort_meta["Val_Cohort_N"]).alias("Val_Cohort_N"),
        pl.lit(test_cohort_sha).alias("Test_Cohort_SHA256"),
        pl.lit(test_cohort_n).alias("Test_Cohort_N"),
    ])
    if persist_predictions:
        pred_path = project_root / "results" / f"predictions_{artifact_stem}.csv"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        if any(isinstance(dt, pl.List) for dt in pred_df.dtypes):
            raise ValueError(f"Refusing to write nested List columns to CSV for {target_col}; flatten probabilities first.")
        pred_df.write_csv(pred_path)
        logger.info(f"Predictions saved to {pred_path}")
    
    # Attach predictions to test_df for auditing
    s_preds = pl.Series(f"pred_{target_col}", preds)
    test_df_audit = test_df.with_columns([
        prob_series,
        s_preds
    ])
    
    # 5. Audit
    metrics = {}
    metrics['Pipeline_Schema_Version'] = PIPELINE_SCHEMA_VERSION
    metrics['Code_Fingerprint'] = current_code_fingerprint
    metrics['Data_Fingerprint'] = current_data_fingerprint
    metrics['Run'] = run_name
    metrics['Target'] = target_col
    metrics['Num_Features'] = len(features)
    metrics['Num_Features_PreCorr'] = int(feature_selection_meta["surviving_feature_count_pre_corr"])
    metrics['Corr_Dropped_Features'] = int(feature_selection_meta["corr_dropped_feature_count"])
    metrics['Corr_Candidate_Features'] = int(feature_selection_meta["corr_candidate_count"])
    metrics['Corr_Sample_Rows'] = int(feature_selection_meta["corr_sample_rows"])
    metrics['Corr_Sampling_Strategy'] = feature_selection_meta["corr_sampling_strategy"]
    metrics['Requested_Split_Strategy'] = requested_split_strategy
    metrics['Split_Strategy'] = actual_split_strategy
    metrics['Requested_Random_State'] = _optional_metadata_int_str(split_provenance.get("requested_random_state"))
    metrics['Split_Search_Attempts'] = int(split_provenance.get("split_search_attempts", 0))
    metrics['Split_Selection_Status'] = str(split_provenance.get("status", "override"))
    metrics['Artifact_Suffix'] = artifact_suffix or ""
    metrics['Probability_Classes'] = probability_classes
    metrics['Train_N'] = int(train_df.height)
    metrics['Val_N'] = int(val_df.height)
    metrics.update(train_cohort_meta)
    metrics.update(val_cohort_meta)
    metrics['Test_Cohort_SHA256'] = test_cohort_sha
    metrics['Test_Cohort_N'] = test_cohort_n
    metrics['Calibration_Method'] = calibration_method
    metrics['Decision_Threshold'] = float(decision_threshold) if np.isfinite(decision_threshold) else np.nan
    metrics['Decision_Threshold_Raw'] = decision_threshold_raw
    metrics['Decision_Threshold_Status'] = decision_threshold_status
    metrics['Harmonization_Basis'] = harmonization_basis
    if target_col in BINARY_TARGETS:
        metrics['Val_Brier_Raw'] = float(sk_metrics.brier_score_loss(threshold_y, threshold_probs_raw)) if len(threshold_y) > 0 else np.nan
        cal_valid = np.isfinite(threshold_y) & np.isfinite(threshold_probs_cal)
        if np.any(cal_valid):
            metrics['Val_Brier_Calibrated'] = float(sk_metrics.brier_score_loss(threshold_y[cal_valid], threshold_probs_cal[cal_valid]))
            metrics['Val_ECE_Calibrated'] = expected_calibration_error(threshold_y[cal_valid], threshold_probs_cal[cal_valid])
        else:
            metrics['Val_Brier_Calibrated'] = np.nan
            metrics['Val_ECE_Calibrated'] = np.nan
        metrics['Val_ECE_Raw'] = expected_calibration_error(threshold_y, threshold_probs_raw)
    
    # Global
    # Keep raw probabilities, including NaNs, so the auditor can measure real
    # probability coverage and apply its own neutral-imputation policy.
    test_df_metrics = test_df_audit
    g_mets = calculate_global_metrics(test_df_metrics, target_col=target_col, prob_col=f"prob_{target_col}", pred_col=f"pred_{target_col}")
    metrics.update(g_mets)
    
    # Clinical
    c_mets = audit_clinical_subgroups(
        test_df_metrics,
        pred_col=f"pred_{target_col}",
        target_col=target_col,
        prob_col=f"prob_{target_col}"
    )
    metrics.update(c_mets)
    
    # Confounders
    cf_mets = audit_confounders(
        test_df_metrics,
        pred_col=f"pred_{target_col}",
        target_col=target_col,
        prob_col=f"prob_{target_col}"
    )
    metrics.update(cf_mets)
    
    # Fairness
    f_mets = audit_fairness(
        test_df_metrics,
        target_col=target_col,
        prob_col=f"prob_{target_col}",
        pred_col=f"pred_{target_col}",
    )
    metrics.update(f_mets)
    sex_fpr_mets = audit_sex_fpr_gap(
        test_df_metrics,
        target_col=target_col,
        pred_col=f"pred_{target_col}",
    )
    metrics.update(sex_fpr_mets)

    # Acute vs Old MI specific FPR audit
    omi_fp = audit_omi_false_positives_for_acute(test_df_metrics, pred_col=f"pred_{target_col}", target_col=target_col)
    metrics.update(omi_fp)
    
    # Device Bias (AUROC/Sensitivity, prevalence-agnostic)
    d_mets = audit_device_bias(test_df_metrics, target_col=target_col, pred_col=f"pred_{target_col}", prob_col=f"prob_{target_col}")
    if d_mets:
        device_aurocs = [m["auroc"] for m in d_mets.values() if not np.isnan(m.get("auroc", np.nan))]
        metrics["device_auroc_total_devices"] = int(len(d_mets))
        metrics["device_auroc_supported_devices"] = int(
            sum(1 for m in d_mets.values() if m.get("coverage", "") == "ok")
        )
        metrics["device_auroc_low_support_devices"] = int(
            sum(1 for m in d_mets.values() if m.get("coverage", "") == "insufficient_n")
        )
        if len(device_aurocs) >= 2:
            metrics["device_auroc_min"] = float(np.min(device_aurocs))
            metrics["device_auroc_max"] = float(np.max(device_aurocs))
            metrics["device_auroc_spread"] = float(np.max(device_aurocs) - np.min(device_aurocs))
        else:
            metrics["device_auroc_min"] = np.nan
            metrics["device_auroc_max"] = np.nan
            metrics["device_auroc_spread"] = np.nan
    
    elapsed_min = (time.time() - t0) / 60.0
    metrics['Elapsed_Minutes'] = float(elapsed_min)
    logger.info(f"Run {run_name} Complete. AUROC: {g_mets['AUROC']:.4f}. Elapsed: {elapsed_min:.1f} min")
    return metrics

if __name__ == "__main__":
    try:
        _configure_logging()
        logger.info("Initializing Pipeline Master...")
        master_t0 = time.time()
        out_path = project_root / "results" / "final_foundation_metrics.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        results = _load_existing_results(out_path)
        completed_pairs = {(str(r["Run"]), str(r["Target"])) for r in results}
        expected_pairs = {
            (run_name, target)
            for target in TARGETS_TO_RUN
            for run_name, _, _, _ in RUN_SPECS
        }
        pending_pairs = expected_pairs - completed_pairs

        if pending_pairs:
            logger.info(
                f"Resume mode: found {len(completed_pairs)} completed rows and "
                f"{len(pending_pairs)} pending rows in {out_path.name}."
            )
        else:
            logger.info(
                f"Resume mode: all {len(expected_pairs)} configured rows already exist in {out_path.name}."
            )

        if pending_pairs:
            # Load Data Once only if work remains.
            df = load_data()
            df = engineer_targets(df)
            if "is_Paced" in df.columns:
                df = df.filter(pl.col("is_Paced") == 0)

            for target in TARGETS_TO_RUN:
                target_pending = [
                    (run_name, run_ablation, uses_paired_split, apply_harmonization)
                    for run_name, run_ablation, uses_paired_split, apply_harmonization in RUN_SPECS
                    if (run_name, target) in pending_pairs
                ]
                if not target_pending:
                    logger.info(f"Skipping {target}: all configured rows already completed.")
                    continue

                paired_splits = None
                if any(uses_paired_split for _, _, uses_paired_split, _ in target_pending):
                    paired_splits = _get_split_with_coverage_details(df, target_col=target, use_target_aware=True)

                for run_name, run_ablation, uses_paired_split, apply_harmonization in target_pending:
                    logger.info(f"Resume executing missing row: Run={run_name}, Target={target}")
                    res = run_pipeline(
                        run_name,
                        df,
                        run_ablation=run_ablation,
                        target_col=target,
                        splits_override=paired_splits if uses_paired_split else None,
                        apply_harmonization=apply_harmonization
                    )
                    results.append(res)
                    completed_pairs.add((run_name, target))
                    _write_results(results, out_path)
        
        # Create Summary DataFrame
        final_metrics = pl.DataFrame(results)
        
        # Save
        _write_results(results, out_path)
        total_elapsed_min = (time.time() - master_t0) / 60.0
        logger.info(f"Results saved to {out_path}")
        logger.info(f"Total pipeline elapsed: {total_elapsed_min:.1f} min")
        
        # Print Summary
        logger.info("\n=== MASTER PIPELINE SUMMARY ===")
        print(final_metrics.select([
            "Run", "Target", "Num_Features", "AUROC", "MCC"
        ]))
        
    except Exception as e:
        logger.exception(f"Pipeline Master FAILED: {e}")
        sys.exit(1)
