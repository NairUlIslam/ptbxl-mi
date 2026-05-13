import polars as pl
import sys
import logging
from pathlib import Path
from collections import Counter

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Fix path to import from src
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipeline_loader import load_data, parse_scp_codes

PTBXL_BASE_PATH = project_root / "ptbxl_database.csv"
LOADER_DERIVED_BASE_COLUMNS = {"recording_year"}


def _raw_base_columns() -> set[str]:
    if not PTBXL_BASE_PATH.exists():
        raise FileNotFoundError(f"Missing PTB-XL base file: {PTBXL_BASE_PATH}")
    return set(pl.read_csv(PTBXL_BASE_PATH, n_rows=0).columns)


def _twelve_sl_feature_columns(df: pl.DataFrame) -> list[str]:
    base_columns = _raw_base_columns() | LOADER_DERIVED_BASE_COLUMNS
    return [
        col for col in df.columns
        if col not in base_columns
        and not col.endswith("_unig")
        and not col.endswith("_deli")
    ]

def analyze_targets(df):
    logger.info("\n=== 1. TARGET ONTOLOGY CHECK ===")
    
    # Extract all keys from scp_codes
    all_keys = []
    malformed_count = 0
    empty_count = 0
    
    # We grab the raw string column
    raw_codes = df["scp_codes"].to_list()
    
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
            
    counts = Counter(all_keys)
    
    # Check for "MI" variants
    mi_related = {k: v for k, v in counts.items() if "MI" in k}
    
    logger.info(f"Total Unique Diagnostic Codes: {len(counts)}")
    logger.info("Top 10 Codes:")
    for k, v in counts.most_common(10):
        logger.info(f"  {k}: {v}")
        
    logger.info("\nMI-Related Codes Found (Check for 'OMI'):")
    if not mi_related:
        logger.warning("  ⚠️ NO keys containing 'MI' found! Target logic will fail.")
    else:
        # Sort by count
        for k, v in sorted(mi_related.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {k}: {v}")

    # Specific check for stale assumptions about a distinct OMI code
    if "OMI" not in counts:
        logger.warning("\n⚠️ No distinct 'OMI' key exists in this dataset.")
        logger.info("   This is expected for PTB-XL.")
        logger.info("   The live pipeline avoids this pitfall by engineering")
        logger.info("   target_MI and territory/injury targets from SCP code sets; temporal targets only from infarction-stage fields.")
    else:
        logger.info("\n✅ 'OMI' exists as a distinct key.")

def analyze_missingness(df):
    logger.info("\n=== 2. MISSINGNESS (NaN) PROPAGATION CHECK ===")
    
    # Check dimensions
    n_rows = df.height
    logger.info(f"Total Rows: {n_rows}")
    
    # Check features from the 3 sources
    # We infer source by suffix/prefix logic used in loader
    
    # 1. ECG-Deli (ends with _deli)
    deli_cols = [c for c in df.columns if c.endswith("_deli")]
    if deli_cols:
        nulls = df.select(pl.col(deli_cols[0]).null_count()).item()
        logger.info(f"ECG-Deli Missingness (Proxy '{deli_cols[0]}'): {nulls} ({nulls/n_rows:.1%})")
    else:
        logger.warning("⚠️ No _deli columns found.")

    # 2. Uni-G (ends with _unig)
    unig_cols = [c for c in df.columns if c.endswith("_unig")]
    if unig_cols:
        nulls = df.select(pl.col(unig_cols[0]).null_count()).item()
        logger.info(f"Uni-G Missingness (Proxy '{unig_cols[0]}'): {nulls} ({nulls/n_rows:.1%})")
    else:
        logger.warning("⚠️ No _unig columns found.")
        
    # 3. 12SL (loader-owned, unsuffixed joined features only)
    sl12_cols = _twelve_sl_feature_columns(df)
    if sl12_cols:
        nulls = df.select(pl.col(sl12_cols[0]).null_count()).item()
        logger.info(f"12SL Missingness (Proxy '{sl12_cols[0]}'): {nulls} ({nulls/n_rows:.1%})")
    else:
        logger.warning("⚠️ No 12SL feature columns found after schema-based family selection.")
    
    # Check for rows with ALL features missing
    # (Just a heuristic check on the first deli col found)
    if deli_cols:
        deli_nulls = df.filter(pl.col(deli_cols[0]).is_null())
        if deli_nulls.height > 0:
            logger.info("\nExample of Row with Missing ECG-Deli:")
            # Show scp_codes of these rows to see if they are valid patients
            print(deli_nulls.select(["ecg_id", "scp_codes"]).head(3))

def analyze_dtypes(df):
    logger.info("\n=== 3. POLARS DTYPE SELECTOR STRESS TEST ===")
    
    # Simulation of the code in pipeline_trainer.py
    # Old logic: checking against list
    # New logic suggestion: .is_numeric()
    
    # Old Logic (Hardcoded Tuple)
    numeric_types = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, 
                     pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, 
                     pl.Float32, pl.Float64)
    
    detected_old = [c for c, t in zip(df.columns, df.dtypes) if t in numeric_types]
    
    # New Logic (Polars Built-in)
    # We need to loop because pl.col().is_numeric() is an expression
    detected_new = []
    for c in df.columns:
        if df[c].dtype.is_numeric():
            detected_new.append(c)
            
    logger.info(f"Old Selector Count: {len(detected_old)}")
    logger.info(f"New Selector Count: {len(detected_new)}")
    
    diff = set(detected_new) - set(detected_old)
    if diff:
        logger.warning(f"❌ CRITICAL: The old selector missed {len(diff)} numeric columns!")
        logger.warning(f"   Examples: {list(diff)[:5]}")
        logger.warning("   Action: Update pipeline_trainer.py to use `dtype.is_numeric()`")
    else:
        logger.info("✅ Selectors match. The hardcoded list is currently safe (but fragile).")

def main() -> None:
    # Load Raw Data (Post-Join)
    df = load_data()

    analyze_targets(df)
    analyze_missingness(df)
    analyze_dtypes(df)

    print("\nPre-Flight Check Complete. Review logs above to decide mitigation strategy.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"Check Failed: {e}")
        sys.exit(1)
