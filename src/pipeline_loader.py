import ast
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The dataset is expected to live inside the repository root.
BASE_PATH = PROJECT_ROOT

# -------------------------------------------------------------------------
# Exact MI code sets for strict target engineering
# -------------------------------------------------------------------------
# PTB-XL SCP labels such as AMI and ALMI are anatomic labels
# (anterior/anterolateral MI), not temporal acute-MI labels.
ANATOMIC_MI_CODES = {'IMI', 'ASMI', 'ILMI', 'AMI', 'ALMI', 'LMI', 'IPLMI', 'IPMI', 'PMI'}
INJURY_PATTERN_CODES = {'INJAS', 'INJAL', 'INJIN', 'INJLA', 'INJIL'}
MI_CODES = ANATOMIC_MI_CODES | INJURY_PATTERN_CODES
ANTERIOR_SEPTAL_MI_CODES = {'AMI', 'ASMI', 'ALMI', 'INJAS', 'INJAL'}
INFERIOR_MI_CODES = {'IMI', 'ILMI', 'IPMI', 'IPLMI', 'INJIN', 'INJIL'}
LATERAL_MI_CODES = {'LMI', 'ALMI', 'ILMI', 'IPLMI', 'INJAL', 'INJLA', 'INJIL'}
POSTERIOR_INFEROPOSTERIOR_MI_CODES = {'PMI', 'IPMI', 'IPLMI'}
PACED_CODES = {'PACE', 'PACING'}
LBBB_CODES = {'LBBB', 'CLBBB', 'ILBBB'}

ACUTE_STAGE_VALUES = {'Stadium I', 'Stadium I-II'}
RECENT_STAGE_VALUES = {'Stadium II'}
OLD_STAGE_VALUES = {'Stadium III'}
OLD_BROAD_STAGE_VALUES = {'Stadium II-III', 'Stadium III'}
TRANSITION_STAGE_VALUES = {'Stadium II-III'}
UNKNOWN_STAGE_VALUES = {'unknown'}

# Standard PTB-XL SUPERCLASSES
SUPERCLASS_MI = MI_CODES
SUPERCLASS_STTC = {'NST_', 'NDT', 'DIG', 'ISCA', 'ISCAL', 'ISC_', 'ISCAS', 'ISCI', 'ISCIL', 'ISCIN', 'ISCLA', 'EL', 'ANEUR'}
SUPERCLASS_CD = {'LAFB', 'IRBBB', 'IVCD', 'CRBBB', 'CLBBB', 'LPFB', 'ILBBB', 'WPW'}
SUPERCLASS_HYP = {'LVH', 'RVH', 'SEHYP'}
BENCHMARK_MULTI_MIXED_CLASS = 5
BENCHMARK_MULTI_UNMAPPED_CLASS = 6
CANONICAL_SPLIT_COUNT = 10
TARGET_AWARE_REQUIRED_SPLITS = CANONICAL_SPLIT_COUNT
CANONICAL_VAL_FOLD = 9
CANONICAL_TEST_FOLD = 10
TARGET_AWARE_SEED_START = 42


def _coerce_numeric_column_with_audit(
    df: pl.DataFrame,
    col: str,
    dtype: pl.DataType,
    context: str,
) -> pl.DataFrame:
    raw_alias = f"__raw_{col}"
    coerced_alias = f"__coerced_{col}"
    df = df.with_columns([
        pl.col(col).alias(raw_alias),
        pl.col(col).cast(dtype, strict=False).alias(coerced_alias),
    ])

    malformed_n = df.filter(
        pl.col(raw_alias).is_not_null() & pl.col(coerced_alias).is_null()
    ).height
    if malformed_n > 0:
        logger.warning(
            f"{context}: coerced {malformed_n} malformed non-null '{col}' values to null."
        )

    return df.with_columns(pl.col(coerced_alias).alias(col)).drop([raw_alias, coerced_alias])


def _derive_recording_year_with_audit(df: pl.DataFrame, col: str = "recording_date") -> pl.DataFrame:
    raw_alias = f"__raw_{col}"
    year_text_alias = "__recording_year_text"
    year_alias = "__recording_year"
    df = df.with_columns([
        pl.col(col).alias(raw_alias),
        pl.col(col).cast(pl.Utf8, strict=False).str.slice(0, 4).alias(year_text_alias),
        pl.col(col)
        .cast(pl.Utf8, strict=False)
        .str.slice(0, 4)
        .cast(pl.Int64, strict=False)
        .alias(year_alias),
    ])

    malformed_n = df.filter(
        pl.col(raw_alias).is_not_null()
        & pl.col(year_text_alias).is_not_null()
        & (pl.col(year_text_alias).str.strip_chars() != "")
        & pl.col(year_alias).is_null()
    ).height
    if malformed_n > 0:
        logger.warning(
            "load_data: coerced "
            f"{malformed_n} malformed non-null 'recording_date' values to null recording_year."
        )

    return df.with_columns(pl.col(year_alias).alias("recording_year")).drop(
        [raw_alias, year_text_alias, year_alias]
    )


def _coerce_strat_fold_with_validation(df: pl.DataFrame) -> pl.DataFrame:
    raw_alias = "__raw_strat_fold"
    coerced_alias = "__coerced_strat_fold"
    df = df.with_columns([
        pl.col("strat_fold").alias(raw_alias),
        pl.col("strat_fold").cast(pl.Int64, strict=False).alias(coerced_alias),
    ])

    invalid_n = df.filter(
        pl.col(raw_alias).is_not_null() & pl.col(coerced_alias).is_null()
    ).height
    if invalid_n > 0:
        raise ValueError(
            f"'strat_fold' contains {invalid_n} malformed non-null values; refusing to drop rows silently."
        )

    null_n = df.filter(pl.col(coerced_alias).is_null()).height
    if null_n > 0:
        raise ValueError(
            f"'strat_fold' contains {null_n} null rows after normalization; refusing to derive splits from incomplete fold metadata."
        )

    return df.with_columns(pl.col(coerced_alias).alias("strat_fold")).drop([raw_alias, coerced_alias])


def parse_scp_codes(val: str | None) -> dict:
    if val is None:
        return {}
    if not isinstance(val, str):
        raise ValueError(f"Expected scp_codes to be a string or None, got {type(val).__name__}.")
    stripped = val.strip()
    if stripped == "":
        return {}
    try:
        parsed = ast.literal_eval(stripped)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Malformed scp_codes literal: {val!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            "Malformed scp_codes literal: "
            f"expected dict, got {type(parsed).__name__}."
        )
    return parsed


def _validate_scp_codes_column(df: pl.DataFrame) -> None:
    if "scp_codes" not in df.columns:
        raise ValueError("'scp_codes' column missing! Cannot engineer targets.")

    ecg_ids = df["ecg_id"].to_list() if "ecg_id" in df.columns else [None] * df.height
    bad_examples = []
    for row_idx, (ecg_id, raw_val) in enumerate(zip(ecg_ids, df["scp_codes"].to_list()), start=1):
        try:
            parse_scp_codes(raw_val)
        except ValueError as exc:
            row_label = f"ecg_id={ecg_id}" if ecg_id is not None else f"row_index={row_idx}"
            bad_examples.append(f"{row_label}: {exc}")
            if len(bad_examples) >= 5:
                break

    if bad_examples:
        raise ValueError(
            "Malformed scp_codes rows detected; refusing to engineer targets. "
            f"Examples: {'; '.join(bad_examples)}"
        )


def _suffix_feature_columns(df: pl.DataFrame, suffix: str, source_name: str) -> pl.DataFrame:
    rename_map = {}
    seen_columns = set()
    for col in df.columns:
        new_col = col
        if col != "ecg_id" and not col.endswith(suffix):
            new_col = f"{col}{suffix}"
        if new_col in seen_columns:
            raise ValueError(
                f"{source_name} feature columns collide after suffix normalization: {new_col}"
            )
        seen_columns.add(new_col)
        if new_col != col:
            rename_map[col] = new_col

    if rename_map:
        logger.info(
            f"Normalizing {len(rename_map)} {source_name} feature columns with suffix '{suffix}'."
        )
        return df.rename(rename_map)
    return df


def _ensure_no_column_overlap(left_df: pl.DataFrame, right_df: pl.DataFrame, source_name: str) -> None:
    overlap = sorted((set(left_df.columns) & set(right_df.columns)) - {"ecg_id"})
    if overlap:
        preview = ", ".join(overlap[:5])
        tail = "..." if len(overlap) > 5 else ""
        raise ValueError(
            f"{source_name} feature columns still collide after schema normalization: {preview}{tail}"
        )


def has_positive_code(val, code_set: set[str]) -> int:
    d = parse_scp_codes(val)
    for k, v in d.items():
        if k in code_set and v > 0:
            return 1
    return 0


def has_positive_key(val, key: str) -> int:
    d = parse_scp_codes(val)
    return 1 if (key in d and d[key] > 0) else 0


def has_positive_any_key(val, keys: set[str]) -> int:
    d = parse_scp_codes(val)
    for k in keys:
        if k in d and d[k] > 0:
            return 1
    return 0


def _normalize_stage_value(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    return text


def has_stage_value(stage1, stage2, values: set[str]) -> int:
    observed = {_normalize_stage_value(stage1), _normalize_stage_value(stage2)}
    return 1 if any(value in values for value in observed) else 0


def has_mi_stage_value(scp_codes, stage1, stage2, values: set[str]) -> int:
    if has_positive_code(scp_codes, MI_CODES) == 0:
        return 0
    return has_stage_value(stage1, stage2, values)


def has_unknown_or_unstaged_mi(scp_codes, stage1, stage2) -> int:
    if has_positive_code(scp_codes, MI_CODES) == 0:
        return 0
    observed = [_normalize_stage_value(stage1), _normalize_stage_value(stage2)]
    explicit_known = [value for value in observed if value and value not in UNKNOWN_STAGE_VALUES]
    if not explicit_known:
        return 1
    return 1 if any(value in UNKNOWN_STAGE_VALUES for value in observed) else 0


def get_stage_multi(scp_codes, stage1, stage2) -> int:
    if has_positive_code(scp_codes, MI_CODES) == 0:
        return 0
    acute = has_stage_value(stage1, stage2, ACUTE_STAGE_VALUES)
    old = has_stage_value(stage1, stage2, OLD_STAGE_VALUES)
    if acute and old:
        return 3
    if acute:
        return 1
    if old:
        return 2
    return 4


def load_data(
    base_path: Path = BASE_PATH,
    ptbxl_file: str = "ptbxl_database.csv",
    feat_12sl: str = "features/12sl_features.csv",
    feat_unig: str = "features/unig_features.csv",
    feat_deli: str = "features/ecgdeli_features.csv"
) -> pl.DataFrame:
    """
    Loads PTB-XL database and performs Left Joins with feature datasets
    from the repository root.
    """
    logger.info("Loading PTB-XL database and features...")
    
    # Paths
    p_base = base_path / ptbxl_file
    p_12sl = base_path / feat_12sl
    p_unig = base_path / feat_unig
    p_deli = base_path / feat_deli

    missing_paths = [p for p in [p_base, p_12sl, p_unig, p_deli] if not p.exists()]
    if missing_paths:
        missing_str = ", ".join(str(p) for p in missing_paths)
        raise FileNotFoundError(
            "Missing required dataset files under the project root: "
            f"{missing_str}"
        )
    
    # Load Base
    # Handling potential NULLs in csv reading if necessary, but defaults usually fine
    df_base = pl.read_csv(p_base, null_values=["NaN", "nan", ""])
    logger.info(f"Loaded base database: {df_base.shape[0]} rows")
    base_dup_count = df_base.group_by("ecg_id").len().filter(pl.col("len") > 1).height
    if base_dup_count > 0:
        raise ValueError(f"Base PTB-XL file has {base_dup_count} duplicated ecg_id values; input must be unique.")

    # Normalize benchmark metadata columns so the benchmark arm can actually
    # carry them as features when intended.
    if "height" in df_base.columns:
        df_base = df_base.with_columns(
            pl.col("height").cast(pl.Utf8, strict=False).str.strip_chars().alias("height")
        )
        df_base = _coerce_numeric_column_with_audit(
            df_base,
            col="height",
            dtype=pl.Float64,
            context="load_data",
        )
    if "recording_date" in df_base.columns:
        df_base = _derive_recording_year_with_audit(df_base, col="recording_date")
    
    # Load Features
    # We strip potential whitespace from headers if needed, but Polars reads as is.
    # We assume 'ecg_id' exists in all.
    try:
        df_12sl = pl.read_csv(p_12sl)
        df_unig = pl.read_csv(p_unig)
        df_deli = pl.read_csv(p_deli)
    except Exception as e:
        logger.error(f"Failed to load feature files: {e}")
        raise e
        
    # Validation of key presence
    for name, df in [("12SL", df_12sl), ("Uni-G", df_unig), ("ECG-Deli", df_deli)]:
        if "ecg_id" not in df.columns:
            logger.warning(f"'ecg_id' column not found in {name} features! Checking for alternatives or common misspellings...")
            # Fallback or strict error? User said "Perform LEFT JOINS on ecg_id". I'll error if missing.
            raise ValueError(f"'ecg_id' column missing in {name} feature file.")
        dup_count = df.group_by("ecg_id").len().filter(pl.col("len") > 1).height
        if dup_count > 0:
            raise ValueError(f"{name} feature file has {dup_count} duplicated ecg_id values; refusing unsafe join.")

    df_unig = _suffix_feature_columns(df_unig, suffix="_unig", source_name="Uni-G")
    df_deli = _suffix_feature_columns(df_deli, suffix="_deli", source_name="ECG-Deli")

    # Joins
    # We want to keep all 21799 rows from base (Left Join)
    
    logger.info("Performing Left Joins...")
    
    # 12SL
    _ensure_no_column_overlap(df_base, df_12sl, "12SL")
    df_merged = df_base.join(df_12sl, on="ecg_id", how="left")
    
    # Uni-G (columns normalized to end with _unig)
    _ensure_no_column_overlap(df_merged, df_unig, "Uni-G")
    df_merged = df_merged.join(df_unig, on="ecg_id", how="left")
    
    # ECG-Deli (columns normalized to end with _deli)
    _ensure_no_column_overlap(df_merged, df_deli, "ECG-Deli")
    df_merged = df_merged.join(df_deli, on="ecg_id", how="left")

    if df_merged.height != df_base.height:
        raise ValueError(
            f"Row-count mismatch after joins: base={df_base.height}, merged={df_merged.height}. "
            "This indicates duplicate ecg_id keys in feature files."
        )

    logger.info(f"Merged DataFrame shape: {df_merged.shape}")
    
    return df_merged


def _clean_age(split_df: pl.DataFrame) -> pl.DataFrame:
    # Keep true missingness so downstream EBM can route NaNs in dedicated bins.
    # PTB-XL top-codes ages >=90 as 300, so preserve them as an elderly bucket.
    return split_df.with_columns(
        pl.when(pl.col("age") == 300)
        .then(90)
        .when((pl.col("age") > 100) | (pl.col("age") < 0))
        .then(None)
        .otherwise(pl.col("age"))
        .alias("age")
    )


def _finalize_splits(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    train_df = _clean_age(train_df)
    val_df = _clean_age(val_df)
    test_df = _clean_age(test_df)
    logger.info(
        "Age missingness after cleaning: "
        f"train={train_df['age'].null_count()}, "
        f"val={val_df['age'].null_count()}, "
        f"test={test_df['age'].null_count()}"
    )
    return train_df, val_df, test_df


def _return_canonical_splits(
    df: pl.DataFrame,
    return_strategy: bool = False,
    strategy: str = "canonical_ptbxl",
):
    train_df, val_df, test_df = get_splits(df)
    if return_strategy:
        return train_df, val_df, test_df, strategy
    return train_df, val_df, test_df


def _missing_train_coverage(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    target_col: str,
) -> list[int]:
    train_classes = set(train_df[target_col].drop_nulls().unique().to_list())
    eval_classes = set(val_df[target_col].drop_nulls().unique().to_list()) | set(
        test_df[target_col].drop_nulls().unique().to_list()
    )
    return sorted(eval_classes - train_classes)


def _has_train_coverage(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    target_col: str,
) -> bool:
    return len(_missing_train_coverage(train_df, val_df, test_df, target_col)) == 0


def _split_provenance_metadata(
    requested_split_strategy: str,
    split_strategy: str,
    requested_random_state: int | None,
    split_search_attempts: int,
    coverage_ok: bool,
    grouped_feasible: bool,
    missing_train_coverage: list[int] | str,
    status: str,
) -> dict:
    if isinstance(missing_train_coverage, str):
        missing_str = missing_train_coverage
    else:
        missing_str = "|".join(str(x) for x in missing_train_coverage)
    return {
        "requested_split_strategy": str(requested_split_strategy),
        "split_strategy": str(split_strategy),
        "requested_random_state": requested_random_state,
        "split_search_attempts": int(split_search_attempts),
        "coverage_ok": int(bool(coverage_ok)),
        "grouped_feasible": int(bool(grouped_feasible)),
        "missing_train_coverage": missing_str,
        "status": str(status),
    }

def engineer_targets(df: pl.DataFrame) -> pl.DataFrame:
    """
    Parses 'scp_codes' and infarction-stadium fields to create targets.

    SCP MI labels are used as anatomy/injury-pattern labels. Temporal labels
    are derived only from PTB-XL infarction_stadium1/2 fields.
    """
    logger.info("Engineering target columns from scp_codes and infarction-stage fields...")
    _validate_scp_codes_column(df)

    for stage_col in ("infarction_stadium1", "infarction_stadium2"):
        if stage_col not in df.columns:
            df = df.with_columns(pl.lit(None).alias(stage_col))

    def get_benchmark_multi(val):
        d = parse_scp_codes(val)
        found_super = set()
        for k, v in d.items():
            if v > 0:
                if k == 'NORM': found_super.add(0)
                elif k in SUPERCLASS_MI: found_super.add(1)
                elif k in SUPERCLASS_STTC: found_super.add(2)
                elif k in SUPERCLASS_CD: found_super.add(3)
                elif k in SUPERCLASS_HYP: found_super.add(4)

        # Preserve single-label semantics without conflating mixed pathology with unmapped cases.
        if len(found_super) == 1:
            return next(iter(found_super))
        if len(found_super) > 1:
            return BENCHMARK_MULTI_MIXED_CLASS
        return BENCHMARK_MULTI_UNMAPPED_CLASS

    logger.info("Creating broad MI, territory, injury-pattern, and stage-derived targets...")
    df = df.with_columns([
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, MI_CODES), return_dtype=pl.Int64).alias("target_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, ANATOMIC_MI_CODES), return_dtype=pl.Int64).alias("anatomic_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, INJURY_PATTERN_CODES), return_dtype=pl.Int64).alias("injury_pattern_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, ANTERIOR_SEPTAL_MI_CODES), return_dtype=pl.Int64).alias("anterior_septal_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, INFERIOR_MI_CODES), return_dtype=pl.Int64).alias("inferior_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, LATERAL_MI_CODES), return_dtype=pl.Int64).alias("lateral_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, POSTERIOR_INFEROPOSTERIOR_MI_CODES), return_dtype=pl.Int64).alias("posterior_inferoposterior_MI"),
        pl.col("scp_codes").map_elements(lambda x: has_positive_code(x, PACED_CODES), return_dtype=pl.Int64).alias("is_Paced"),
        pl.col("scp_codes").map_elements(get_benchmark_multi, return_dtype=pl.Int64).alias("target_benchmark_multi"),
    ])

    df = df.with_columns([
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_mi_stage_value(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"], ACUTE_STAGE_VALUES),
            return_dtype=pl.Int64,
        ).alias("acute_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_mi_stage_value(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"], RECENT_STAGE_VALUES),
            return_dtype=pl.Int64,
        ).alias("recent_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_mi_stage_value(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"], OLD_STAGE_VALUES),
            return_dtype=pl.Int64,
        ).alias("old_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_mi_stage_value(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"], OLD_BROAD_STAGE_VALUES),
            return_dtype=pl.Int64,
        ).alias("old_broad_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_mi_stage_value(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"], TRANSITION_STAGE_VALUES),
            return_dtype=pl.Int64,
        ).alias("transition_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: has_unknown_or_unstaged_mi(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"]),
            return_dtype=pl.Int64,
        ).alias("unknown_stage_MI"),
        pl.struct(["scp_codes", "infarction_stadium1", "infarction_stadium2"]).map_elements(
            lambda row: get_stage_multi(row["scp_codes"], row["infarction_stadium1"], row["infarction_stadium2"]),
            return_dtype=pl.Int64,
        ).alias("target_stage_multi"),
    ])

    # Backward-compatible anatomy aliases used by existing subgroup audits.
    df = df.with_columns([
        pl.col("anterior_septal_MI").alias("is_Anterior"),
        pl.col("inferior_MI").alias("is_Inferior"),
    ])

    logger.info("Creating non-target rhythm/comorbidity flags...")
    df = df.with_columns(
        pl.col("scp_codes").map_elements(lambda x: has_positive_any_key(x, LBBB_CODES), return_dtype=pl.Int64).alias("is_LBBB")
    )
    for target, key in [("is_LVH", "LVH"), ("is_NORM", "NORM")]:
        df = df.with_columns(
            pl.col("scp_codes").map_elements(lambda x, k=key: has_positive_key(x, k), return_dtype=pl.Int64).alias(target)
        )

    inconsistent_anatomic = df.filter((pl.col("anatomic_MI") == 1) & (pl.col("target_MI") != 1)).height
    inconsistent_injury = df.filter((pl.col("injury_pattern_MI") == 1) & (pl.col("target_MI") != 1)).height
    inconsistent_stage = df.filter(
        ((pl.col("acute_stage_MI") == 1) | (pl.col("old_stage_MI") == 1) | (pl.col("old_broad_stage_MI") == 1))
        & (pl.col("target_MI") != 1)
    ).height
    if inconsistent_anatomic or inconsistent_injury or inconsistent_stage:
        raise ValueError(
            "MI target ontology inconsistency detected: "
            f"anatomic={inconsistent_anatomic}, injury={inconsistent_injury}, stage={inconsistent_stage}"
        )

    return df

def get_splits(df: pl.DataFrame):
    logger.info("Splitting data and applying range cleaning...")
    if "strat_fold" not in df.columns:
        raise ValueError("'strat_fold' column missing! Cannot split data.")

    df = _coerce_strat_fold_with_validation(df)

    train_df = df.filter(pl.col("strat_fold").is_between(1, 8))
    val_df = df.filter(pl.col("strat_fold") == CANONICAL_VAL_FOLD)
    test_df = df.filter(pl.col("strat_fold") == CANONICAL_TEST_FOLD)
    return _finalize_splits(train_df, val_df, test_df)


def get_target_splits(
    df: pl.DataFrame,
    target_col: str,
    random_state: int = 42,
    return_strategy: bool = False,
):
    """
    Target-aware grouped stratification by patient_id.
    Falls back to canonical PTB-XL folds if stratification is not feasible.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing from dataframe.")
    if "patient_id" not in df.columns:
        logger.warning("patient_id missing; falling back to canonical strat_fold split.")
        return _return_canonical_splits(
            df,
            return_strategy=return_strategy,
            strategy="canonical_ptbxl_fallback",
        )

    y = df[target_col].to_numpy()
    groups = df["patient_id"].to_numpy()
    valid = np.isfinite(y)
    if valid.sum() < len(y):
        raise ValueError(
            f"{target_col}: encountered {len(y) - valid.sum()} non-finite labels during "
            "target-aware split generation; refusing to silently drop rows."
        )

    y = y.astype(int)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2:
        logger.warning(f"{target_col}: only one class found; using canonical split.")
        return _return_canonical_splits(
            df,
            return_strategy=return_strategy,
            strategy="canonical_ptbxl_fallback",
        )

    n_groups = np.unique(groups).size
    min_class = int(counts.min())
    n_splits = min(TARGET_AWARE_REQUIRED_SPLITS, n_groups, min_class)
    if n_splits < TARGET_AWARE_REQUIRED_SPLITS:
        logger.warning(
            f"{target_col}: target-aware split needs {TARGET_AWARE_REQUIRED_SPLITS} patient-disjoint folds "
            f"to preserve the canonical 80/10/10 design, but only {n_splits} are available; "
            "using canonical split."
        )
        return _return_canonical_splits(
            df,
            return_strategy=return_strategy,
            strategy="canonical_ptbxl_fallback",
        )

    logger.info(
        f"Generating target-aware grouped splits for {target_col} "
        f"(classes={classes.tolist()}, min_class={min_class}, n_splits={n_splits})."
    )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_ids = np.zeros(df.height, dtype=np.int64)
    try:
        for fold_id, (_, test_idx) in enumerate(sgkf.split(np.zeros(df.height), y, groups), start=1):
            fold_ids[test_idx] = fold_id
    except ValueError as e:
        logger.warning(f"{target_col}: target-aware split failed ({e}); using canonical split.")
        return _return_canonical_splits(
            df,
            return_strategy=return_strategy,
            strategy="canonical_ptbxl_fallback",
        )

    if np.any(fold_ids == 0):
        raise RuntimeError(f"{target_col}: split generation produced unassigned rows.")

    split_col = "__target_fold"
    df_s = df.with_columns(pl.Series(split_col, fold_ids))
    test_fold = n_splits
    val_fold = n_splits - 1
    train_df = df_s.filter(pl.col(split_col) < val_fold).drop(split_col)
    val_df = df_s.filter(pl.col(split_col) == val_fold).drop(split_col)
    test_df = df_s.filter(pl.col(split_col) == test_fold).drop(split_col)

    if train_df.height == 0 or val_df.height == 0 or test_df.height == 0:
        logger.warning(f"{target_col}: target-aware split produced empty partition; using canonical split.")
        return _return_canonical_splits(
            df,
            return_strategy=return_strategy,
            strategy="canonical_ptbxl_fallback",
        )

    # Reuse age cleaning and logging behavior from canonical split path.
    train_df, val_df, test_df = get_splits(
        df_s.with_columns(
            pl.when(pl.col(split_col) < val_fold).then(1)
            .when(pl.col(split_col) == val_fold).then(CANONICAL_VAL_FOLD)
            .otherwise(CANONICAL_TEST_FOLD)
            .alias("strat_fold")
        ).drop(split_col)
    )
    if return_strategy:
        return train_df, val_df, test_df, "target_aware_grouped"
    return train_df, val_df, test_df


def evaluate_grouped_split_candidate(
    df: pl.DataFrame,
    target_col: str,
    random_state: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """
    Evaluate one prespecified grouped split candidate without searching across
    multiple seeds.

    This keeps split-selection logic explicit for seed-stability studies: each
    requested random_state maps to exactly one grouped attempt, which is then
    classified as feasible or infeasible.
    """
    train_df, val_df, test_df, split_strategy = get_target_splits(
        df,
        target_col=target_col,
        random_state=random_state,
        return_strategy=True,
    )
    missing = _missing_train_coverage(train_df, val_df, test_df, target_col)
    coverage_ok = len(missing) == 0
    grouped_feasible = split_strategy == "target_aware_grouped" and coverage_ok
    if split_strategy != "target_aware_grouped":
        status = "fallback_to_canonical"
    elif coverage_ok:
        status = "grouped_feasible"
    else:
        status = "grouped_missing_train_coverage"
    meta = {
        "requested_random_state": int(random_state),
        "split_strategy": split_strategy,
        "coverage_ok": int(coverage_ok),
        "grouped_feasible": int(grouped_feasible),
        "missing_train_coverage": "|".join(str(x) for x in missing),
        "status": status,
    }
    return train_df, val_df, test_df, meta


def get_split_with_coverage(
    df: pl.DataFrame,
    target_col: str,
    use_target_aware: bool,
    max_attempts: int = 12,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, str]:
    train_df, val_df, test_df, split_meta = get_split_with_coverage_details(
        df,
        target_col=target_col,
        use_target_aware=use_target_aware,
        max_attempts=max_attempts,
    )
    return train_df, val_df, test_df, str(split_meta["split_strategy"])


def get_split_with_coverage_details(
    df: pl.DataFrame,
    target_col: str,
    use_target_aware: bool,
    max_attempts: int = 12,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """
    Legacy single-split helper used by the main pipeline.

    This searches up to ``max_attempts`` grouped candidates and returns the
    first class-covered feasible split. It is distinct from the prespecified
    seed-by-seed stability study in ``19_grouped_seed_stability.py``, which
    evaluates one explicit seed at a time without searching.

    When target-aware decile splitting is infeasible, return an explicit
    canonical fallback strategy instead of silently changing split semantics.
    """
    requested_split_strategy = "target_aware_grouped" if use_target_aware else "canonical_ptbxl"
    if not use_target_aware:
        train_df, val_df, test_df = get_splits(df)
        missing = _missing_train_coverage(train_df, val_df, test_df, target_col)
        if missing:
            raise ValueError(
                f"Canonical split has unseen eval classes for {target_col}: {missing}. "
                "This target cannot be evaluated reliably on canonical folds."
            )
        split_meta = _split_provenance_metadata(
            requested_split_strategy=requested_split_strategy,
            split_strategy="canonical_ptbxl",
            requested_random_state=None,
            split_search_attempts=0,
            coverage_ok=True,
            grouped_feasible=False,
            missing_train_coverage=missing,
            status="canonical_fixed",
        )
        return train_df, val_df, test_df, split_meta

    for i in range(max_attempts):
        random_state = TARGET_AWARE_SEED_START + i
        train_df, val_df, test_df, split_meta = evaluate_grouped_split_candidate(
            df,
            target_col=target_col,
            random_state=random_state,
        )
        split_strategy = str(split_meta["split_strategy"])
        missing = [m for m in str(split_meta["missing_train_coverage"]).split("|") if m]
        split_details = _split_provenance_metadata(
            requested_split_strategy=requested_split_strategy,
            split_strategy=split_strategy,
            requested_random_state=split_meta.get("requested_random_state"),
            split_search_attempts=i + 1,
            coverage_ok=bool(split_meta["coverage_ok"]),
            grouped_feasible=bool(split_meta["grouped_feasible"]),
            missing_train_coverage=str(split_meta["missing_train_coverage"]),
            status=str(split_meta["status"]),
        )
        if split_strategy != "target_aware_grouped":
            if missing:
                raise ValueError(
                    f"Canonical fallback split has unseen eval classes for {target_col}: {missing}. "
                    "Unable to construct defensible split with full class coverage."
                )
            return train_df, val_df, test_df, split_details
        if bool(split_meta["grouped_feasible"]):
            logger.info(
                f"{target_col}: selected first class-covered target-aware split "
                f"from attempt {i + 1}/{max_attempts}."
            )
            return train_df, val_df, test_df, split_details

    logger.warning(
        f"{target_col}: no class-covered target-aware split found in {max_attempts} attempts; "
        "falling back to canonical strat_fold split."
    )
    train_df, val_df, test_df = get_splits(df)
    missing = _missing_train_coverage(train_df, val_df, test_df, target_col)
    if missing:
        raise ValueError(
            f"Unseen target classes in val/test for {target_col}: {missing}. "
            "Unable to construct defensible split with full class coverage."
        )
    split_meta = _split_provenance_metadata(
        requested_split_strategy=requested_split_strategy,
        split_strategy="canonical_ptbxl_fallback",
        requested_random_state=None,
        split_search_attempts=max_attempts,
        coverage_ok=True,
        grouped_feasible=False,
        missing_train_coverage=missing,
        status="exhausted_grouped_search_fallback",
    )
    return train_df, val_df, test_df, split_meta


def validate_splits(
    train: pl.DataFrame,
    val: pl.DataFrame,
    test: pl.DataFrame,
    expected_total_rows: int | None = None,
):
    """
    Rigorous verification:
      - No patient_id overlap
      - Row sum consistency
      - Anterior/Inferior counts
    """
    logger.info("--- Starting Validation ---")
    
    # 1. Row Sum
    n_train = train.height
    n_val = val.height
    n_test = test.height
    total = n_train + n_val + n_test
    
    logger.info(f"Counts: Train={n_train}, Val={n_val}, Test={n_test}, Total={total}")
    
    if total == 0:
        raise ValueError("Total rows is 0. Data loading failed significantly.")
    if expected_total_rows is not None and total != expected_total_rows:
        raise ValueError(
            f"CRITICAL SPLIT ERROR:\nSplit row-sum mismatch: expected {expected_total_rows} rows, got {total}."
        )
        
    # Check against raw load if possible, but here we assume passed DFs are the split result of the full set.
    
    # 2. Patient Overlap
    # Use sets of patient_id
    logger.info("Checking patient overlap...")
    
    p_train = set(train["patient_id"].unique().to_list())
    p_val = set(val["patient_id"].unique().to_list())
    p_test = set(test["patient_id"].unique().to_list())
    
    ov_tv = p_train.intersection(p_val)
    ov_tt = p_train.intersection(p_test)
    ov_vt = p_val.intersection(p_test)
    
    errors = []
    if ov_tv: errors.append(f"Train-Val Overlap: {len(ov_tv)} patients")
    if ov_tt: errors.append(f"Train-Test Overlap: {len(ov_tt)} patients")
    if ov_vt: errors.append(f"Val-Test Overlap: {len(ov_vt)} patients")
    
    if errors:
        error_msg = "CRITICAL SPLIT ERROR:\n" + "\n".join(errors)
        logger.error(error_msg)
        raise ValueError(error_msg)
    else:
        logger.info("SUCCESS: No patient overlap detected.")

    # 3. Class Balance (Anterior vs Inferior)
    for split_name, split_df in [("Train", train), ("Val", val), ("Test", test)]:
        if "is_Anterior" in split_df.columns and "is_Inferior" in split_df.columns:
            n_ant = split_df["is_Anterior"].sum()
            n_inf = split_df["is_Inferior"].sum()
            logger.info(f"Split {split_name}: Anterior={n_ant}, Inferior={n_inf}")
        else:
            logger.warning(f"Split {split_name}: Target columns missing (is_Anterior/is_Inferior).")

if __name__ == "__main__":
    # Self-running verification
    try:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        df = load_data()
        df = engineer_targets(df)
        train, val, test = get_splits(df)
        validate_splits(train, val, test, expected_total_rows=df.height)
        print("\nPipeline Loader Verification Passed!")
    except Exception as e:
        logger.error(f"Pipeline Loader Verification FAILED: {e}")
        sys.exit(1)
