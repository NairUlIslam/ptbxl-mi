import polars as pl
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline_loader import (
    PROJECT_ROOT as DATA_ROOT,
    engineer_targets,
)

RESULTS_DIR = PROJECT_ROOT / "results" / "sanity_checks"


def load_zero_train_data():
    print("--- Loading Data (Zero-Train Mode) ---")
    return pl.read_csv(DATA_ROOT / "ptbxl_database.csv").pipe(engineer_targets)


def check_missingness_leak(df):
    print("\n" + "=" * 60)
    print("TEST 1: WEIGHT-MISSINGNESS LABEL INFORMATION")
    print("=" * 60)

    no_weight = df.filter(pl.col("weight").is_null())
    yes_weight = df.filter(pl.col("weight").is_not_null())

    rate_missing = no_weight["target_MI"].mean() * 100
    rate_present = yes_weight["target_MI"].mean() * 100
    ratio = rate_missing / rate_present if rate_present else float("nan")

    print(f"MI Rate when Weight is Missing: {rate_missing:.2f}% (N={len(no_weight)})")
    print(f"MI Rate when Weight is Known:   {rate_present:.2f}% (N={len(yes_weight)})")
    print(f"Risk ratio: {ratio:.2f}x")


def check_mi_ontology(df):
    print("\n" + "=" * 60)
    print("TEST 2: MI TARGET ONTOLOGY")
    print("=" * 60)

    n_mi = df.filter(pl.col("target_MI") == 1).height
    fields = [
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
    ]
    print(f"Total MI cases: {n_mi}")
    for col in fields:
        if col not in df.columns:
            continue
        n = df.filter(pl.col(col) == 1).height
        pct = (n / n_mi * 100) if n_mi else 0.0
        print(f"  - {col:<32} {n:>5} ({pct:>5.1f}% of MI)")


def check_device_bias(df):
    print("\n" + "=" * 60)
    print("TEST 3: DEVICE-LINKED MI PREVALENCE")
    print("=" * 60)

    devices = df["device"].unique().to_list()
    print(f"{'Device':<15} {'Count':<10} {'MI Rate (%)':<15}")
    print("-" * 45)

    rates = []
    for dev in devices:
        sub = df.filter(pl.col("device") == dev)
        rate = sub["target_MI"].mean() * 100
        count = sub.height
        if count > 100:
            print(f"{dev:<15} {count:<10} {rate:<15.1f}")
            rates.append(rate)

    if rates:
        min_rate, max_rate = min(rates), max(rates)
        print("-" * 45)
        print(f"Spread: {min_rate:.1f}% to {max_rate:.1f}%")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_zero_train_data()
    check_missingness_leak(df)
    check_mi_ontology(df)
    check_device_bias(df)
