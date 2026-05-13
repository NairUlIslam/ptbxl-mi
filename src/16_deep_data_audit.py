import polars as pl
import numpy as np
import sys
import logging
from pathlib import Path
# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from src.pipeline_loader import load_data, engineer_targets, parse_scp_codes

PTBXL_BASE_PATH = project_root / "ptbxl_database.csv"
LOADER_DERIVED_BASE_COLUMNS = {"recording_year"}
ENGINEERED_TARGET_COLUMNS = {
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
    "acute_stage_MI",
    "recent_stage_MI",
    "old_stage_MI",
    "old_broad_stage_MI",
    "transition_stage_MI",
    "unknown_stage_MI",
    "target_stage_multi",
    "is_Anterior",
    "is_Inferior",
    "is_Paced",
    "target_benchmark_multi",
    "is_LBBB",
    "is_LVH",
    "is_NORM",
}


def _raw_base_columns() -> set[str]:
    if not PTBXL_BASE_PATH.exists():
        raise FileNotFoundError(f"Missing PTB-XL base file: {PTBXL_BASE_PATH}")
    return set(pl.read_csv(PTBXL_BASE_PATH, n_rows=0).columns)


def _twelve_sl_feature_columns(df: pl.DataFrame) -> list[str]:
    excluded = _raw_base_columns() | LOADER_DERIVED_BASE_COLUMNS | ENGINEERED_TARGET_COLUMNS
    return [
        col for col in df.columns
        if col not in excluded
        and not col.endswith("_unig")
        and not col.endswith("_deli")
    ]


def audit_sex_consistency(df):
    logger.info("\n=== 1. SEX COLUMN CONSISTENCY ===")
   
    if "sex" not in df.columns:
        raise ValueError("'sex' column is required for the deep data audit.")
    counts = df["sex"].value_counts()
    nulls = df["sex"].null_count()
   
    logger.info(f"Nulls: {nulls}")
    logger.info("Value Counts:")
    print(counts)
   
    # Check Encoding
    vals = df["sex"].unique().to_list()
    if 0 in vals and 1 in vals:
        logger.info("✅ Binary Encoding (0/1) detected.")
    elif "M" in vals or "F" in vals:
        logger.warning("⚠️ String Encoding (M/F) detected. Pipeline requires mapping to 0/1!")
    else:
        logger.error(f"❌ Unknown Encoding: {vals}")
def audit_join_quality(df):
    logger.info("\n=== 2. LEFT JOIN QUALITY (The 'Holes' Check) ===")
    n_total = df.height
    
    # Heuristics for feature sets
    deli_cols = [c for c in df.columns if c.endswith("_deli")]
    unig_cols = [c for c in df.columns if c.endswith("_unig")]
    sl12_cols = _twelve_sl_feature_columns(df)
    
    def check_set(name, cols):
        if not cols:
            logger.warning(f"⚠️ {name}: No columns found.")
            return
            
        # Calculate row-wise null fractions across the entire feature subset
        null_expr = pl.sum_horizontal([pl.col(c).is_null() for c in cols])
        null_fraction = null_expr / len(cols)
        
        df_with_frac = df.with_columns(null_fraction.alias("null_frac"))
        failed_count = df_with_frac.filter(pl.col("null_frac") > 0.2).height
        
        logger.info(f"{name:<10} | Cols: {len(cols):<4} | Failed (>20% nulls): {failed_count:>5} ({failed_count/n_total:.1%})")
        
        if failed_count > 0:
            logger.warning(
                f"  ⚠️ {failed_count} records in {name} exceed the 20% null threshold. "
                "This audit is read-only; no rows are dropped."
            )
        
    check_set("ECG-Deli", deli_cols)
    check_set("Uni-G", unig_cols)
    check_set("12SL", sl12_cols)
    return df
def audit_target_ontology_and_errors(df):
    logger.info("\n=== 3. TARGET ONTOLOGY & PARSING ERRORS ===")
   
    raw_codes = df["scp_codes"].to_list()
    all_keys = []
    malformed_count = 0
    empty_count = 0
   
    for row in raw_codes:
        if row is None or (isinstance(row, str) and row.strip() == ""):
            empty_count += 1
            continue
        try:
            d = parse_scp_codes(row)
            all_keys.extend(d.keys())
        except ValueError:
            malformed_count += 1
           
    logger.info(f"Parsing Errors (Malformed Strings): {malformed_count}")
    logger.info(f"Empty/None Rows: {empty_count}")
   
    from collections import Counter
    counts = Counter(all_keys)
   
    # The "MI" Cluster
    mi_keys = {k:v for k,v in counts.items() if "MI" in k}
    logger.info("\nMI-Related Keys Found (Anatomy vs Acuity):")
    # Sort by count
    for k, v in sorted(mi_keys.items(), key=lambda x: x[1], reverse=True):
        logger.info(f" {k:<8}: {v}")
       
    # Check for "OMI" specifically again
    if "OMI" not in counts:
        logger.warning("\n❌ 'OMI' is missing. You cannot use it as a target.")
        logger.info("   Temporal targets are now derived only from infarction_stadium1/2 fields.")
        logger.info("   SCP MI codes are treated as anatomy or injury-pattern labels.")
def audit_numeric_nulls(df):
    logger.info("\n=== 4. PRE-TRAINING NULL SCAN ===")
    # Scan ALL numeric columns
    numeric_cols = [c for c in df.columns if df[c].dtype.is_numeric()]
   
    # Sum of nulls
    null_counts = df.select([pl.col(c).null_count() for c in numeric_cols])
    total_nulls = null_counts.sum_horizontal().sum()
   
    logger.info(f"Total NaNs in Numeric Features: {total_nulls}")
   
    # Top 10 worst columns
    # Transpose for easier sorting
    nc_dict = {c: null_counts[c][0] for c in numeric_cols}
    sorted_nc = sorted(nc_dict.items(), key=lambda x: x[1], reverse=True)
   
    logger.info("Top 10 High-Null Columns:")
    for c, v in sorted_nc[:10]:
        logger.info(f" {c:<30}: {v}")
def audit_demographics_and_fairness(df):
    logger.info("\n=== 5. DEMOGRAPHICS & INTERSECTIONALITY ===")
   
    # Age Analysis
    if "age" in df.columns:
        ages = df["age"].drop_nulls().to_numpy()
        logger.info(f"Age Range: {ages.min()} - {ages.max()}")
        logger.info(f"Mean Age: {ages.mean():.1f}")
        logger.info(f"Median: {np.median(ages)}")
       
        # Check 60 cutoff validity
        n_young = (ages < 60).sum()
        n_old = (ages >= 60).sum()
        logger.info(f"Split <60: {n_young} ({n_young/len(ages):.1%})")
        logger.info(f"Split >=60: {n_old} ({n_old/len(ages):.1%})")
       
        # Histogram (ASCII style)
        counts, bins = np.histogram(ages, bins=[0,20,40,60,80,100])
        logger.info(f"Age Dist: {counts} (Bins: 0-20-40-60-80-100)")
    else:
        raise ValueError("'age' column is required for the demographics and fairness audit.")
    # Intersectionality
    if "age" in df.columns and "sex" in df.columns:
        # Assuming sex 0=M, 1=F (Verify with step 1 output)
        old_female_df = df.filter((pl.col("age") >= 60) & (pl.col("sex") == 1))
        old_male_df = df.filter((pl.col("age") >= 60) & (pl.col("sex") == 0))
        
        logger.info("\nIntersectional Base Counts:")
        logger.info(f" Old Females (>=60, Sex=1): {old_female_df.height}")
        logger.info(f" Old Males (>=60, Sex=0): {old_male_df.height}")
        
        target_col = "target_MI" if "target_MI" in df.columns else None
        
        if target_col:
            old_female_pos = old_female_df.filter(pl.col(target_col) == 1).height
            old_male_pos = old_male_df.filter(pl.col(target_col) == 1).height
            logger.info(f" Positive Condition ({target_col}) Counts:")
            logger.info(f"  Old Females: {old_female_pos}")
            logger.info(f"  Old Males: {old_male_pos}")
            
            if old_female_pos < 100:
                logger.warning(f"⚠️ Warning: Low sample size of positive condition ({target_col}) instances for Old Females ({old_female_pos}). Fairness metrics will be pure statistical noise.")
        else:
            if old_female_df.height < 100:
                logger.warning("⚠️ Warning: Low sample size for Old Females. Fairness metrics may be unstable.")
def audit_device_distribution(df):
    logger.info("\n=== 6. DEVICE LOW-COUNT CHECK ===")
    if "device" not in df.columns:
        return
       
    counts = df["device"].value_counts().sort("count", descending=True)
    logger.info("Device Counts:")
    print(counts)
   
    # Check for < 10
    rare_devices = counts.filter(pl.col("count") < 10)
    if rare_devices.height > 0:
        logger.warning(f"⚠️ Found {rare_devices.height} devices with <10 samples. Audit metrics will crash/noisy.")
        print(rare_devices.head(5))
def audit_feature_names(df):
    logger.info("\n=== 7. FEATURE NAME LEAKAGE ===")
    leak_terms = ["diag", "interpret", "class", "risk", "prob"]
   
    leaks = []
    for c in df.columns:
        for term in leak_terms:
            if term in c.lower() and not (c.startswith("prob_") or c.startswith("pred_")):
                leaks.append(c)
               
    if leaks:
        logger.warning("⚠️ Potential Feature Name Leaks (Check these!):")
        logger.warning(f" {leaks[:10]} ... ({len(leaks)} total)")
    else:
        logger.info("✅ No obvious keywords (diag, interpret) found in feature names.")
def audit_nan_propagation():
    logger.info("\n=== 8. AUDIT ARRAY NAN HANDLING SIMULATION ===")
    try:
        from sklearn.metrics import roc_auc_score
        # Mock data with NaNs
        y_true = np.array([0, 1, 0, 1])
        y_prob_nan = np.array([0.1, np.nan, 0.8, 0.6])
        try:
            roc_auc_score(y_true, y_prob_nan)
            logger.warning("⚠️ Unexpected: roc_auc_score accepted NaNs in this environment.")
            logger.warning("   Keep explicit probability sanitization in pipeline_auditor.py.")
        except ValueError as e:
            logger.info(f"Expected sklearn failure on raw NaNs: {e}")
            logger.info("Current pipeline_auditor.py already neutral-imputes and masks probabilities before scoring.")
    except ImportError:
        logger.error("❌ sklearn not available for simulation. Install or skip.")
def audit_fairness_bias(df):
    logger.info("\n=== 9. FAIRNESS REFERENCE BIAS CHECK ===")
    # No real preds, so log recommendation
    logger.info("Current gaps: male-minus-female (assumes male reference).")
    logger.warning("⚠️ Potential Bias: If females perform better, gap is negative—use absolute |M-F| for neutrality.")
    # Sample demo stats for illustration
    if "sex" in df.columns and "age" in df.columns:
        logger.info("Demo: Sex balance ~50/50, but check post-audit if gaps flip signs.")
def audit_dtype_enforcement(df):
    logger.info("\n=== 10. DTYPE SELECTOR STRESS TEST ===")
    # Old hardcoded
    numeric_types = (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                     pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                     pl.Float32, pl.Float64)
    detected_old = [c for c, t in zip(df.columns, df.dtypes) if t in numeric_types]
    # New robust
    detected_new = [c for c in df.columns if df[c].dtype.is_numeric()]
    logger.info(f"Old Count: {len(detected_old)}")
    logger.info(f"New Count: {len(detected_new)}")
    diff = set(detected_new) - set(detected_old)
    if diff:
        logger.warning(f"❌ Old missed {len(diff)} columns! Examples: {list(diff)[:5]}")
        logger.warning(" FIX: Switch to dtype.is_numeric() in pipeline_trainer.py.")
    else:
        logger.info("✅ Match, but hardcoded is fragile—recommend switch.")
def main() -> None:
    df = load_data()
    df = engineer_targets(df)

    audit_sex_consistency(df)
    df = audit_join_quality(df)
    audit_target_ontology_and_errors(df)
    audit_numeric_nulls(df)
    audit_demographics_and_fairness(df)
    audit_device_distribution(df)
    audit_feature_names(df)
    audit_nan_propagation()
    audit_fairness_bias(df)
    audit_dtype_enforcement(df)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"Deep Audit FAILED: {e}")
        sys.exit(1)
