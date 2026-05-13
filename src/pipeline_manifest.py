from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src import pipeline_master

grouped_seed_stability = importlib.import_module("src.19_grouped_seed_stability")

MANIFEST_COLUMNS = [
    "job_id",
    "target",
    "arm",
    "split_type",
    "seed",
    "priority",
    "required_for",
    "status",
    "started_at",
    "finished_at",
    "attempt",
    "code_fingerprint",
    "data_fingerprint",
    "config_fingerprint",
    "artifact_prefix",
    "metrics_path",
    "predictions_path",
    "model_path",
    "log_path",
    "failure_reason",
]

TIER_1_TARGETS = {"target_MI", "anterior_septal_MI", "inferior_MI", "lateral_MI"}
TIER_2_TARGETS = {"anatomic_MI", "injury_pattern_MI", "posterior_inferoposterior_MI", "target_benchmark_multi"}
TIER_3_TARGETS = {"acute_stage_MI", "old_stage_MI", "old_broad_stage_MI", "transition_stage_MI", "target_stage_multi"}
MINIMUM_ARMS = {"Benchmark_Canonical", "Rigorous_CanonicalAblation", "Benchmark_Paired", "Rigorous_Full"}


def _seed_list() -> list[int]:
    return grouped_seed_stability._seed_list()


def _config_fingerprint() -> str:
    payload = {
        "pipeline_schema_version": pipeline_master.PIPELINE_SCHEMA_VERSION,
        "targets_to_run": pipeline_master.TARGETS_TO_RUN,
        "binary_targets": sorted(pipeline_master.BINARY_TARGETS),
        "run_specs": pipeline_master.RUN_SPECS,
        "grouped_stability_schema_version": grouped_seed_stability.GROUPED_STABILITY_SCHEMA_VERSION,
        "grouped_targets": grouped_seed_stability.GROUPED_TARGETS,
        "grouped_run_specs": grouped_seed_stability.GROUPED_RUN_SPECS,
        "grouped_seeds": _seed_list(),
        "grouped_persist_runs": sorted(grouped_seed_stability._persist_seed_run_names()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _priority(target: str) -> str:
    if target in TIER_1_TARGETS:
        return "tier1"
    if target in TIER_2_TARGETS:
        return "tier2"
    if target in TIER_3_TARGETS:
        return "tier3"
    return "unclassified"


def _required_for(arm: str, target: str, split_type: str) -> str:
    if arm in MINIMUM_ARMS and target in TIER_1_TARGETS:
        return "primary_claim"
    if target in TIER_2_TARGETS:
        return "secondary_support"
    if split_type == "grouped_seeded":
        return "stability"
    return "supplementary"


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _foundation_completed() -> dict[tuple[str, str], dict[str, Any]]:
    path = project_root / "results" / "final_foundation_metrics.csv"
    rows = pipeline_master._load_existing_results(path)
    return {(str(row["Run"]), str(row["Target"])): row for row in rows}


def _grouped_completed() -> dict[tuple[str, str, int], dict[str, Any]]:
    rows = grouped_seed_stability._load_existing_rows(
        grouped_seed_stability.metrics_out,
        unique_cols=["Run", "Target", "Seed"],
        schema_col="Grouped_Stability_Schema_Version",
        schema_version=grouped_seed_stability.GROUPED_STABILITY_SCHEMA_VERSION,
    )
    completed = {}
    for row in rows:
        run = str(row["Run"])
        target = str(row["Target"])
        seed = int(row["Seed"])
        if grouped_seed_stability._persisted_seed_artifacts_exist(run, target, seed, row):
            completed[(run, target, seed)] = row
    return completed


def _artifact_prefix(arm: str, target: str, seed: int | None = None) -> str:
    suffix = f"seed{seed}" if seed is not None else None
    return pipeline_master._artifact_stem(arm.lower(), target, suffix)


def _prediction_path(arm: str, target: str, seed: int | None = None) -> str:
    stem = _artifact_prefix(arm, target, seed)
    return f"results/predictions_{stem}.csv"


def _model_path(arm: str, target: str, seed: int | None = None) -> str:
    stem = _artifact_prefix(arm, target, seed)
    return f"models/ebm_{stem}_*.joblib"


def build_manifest() -> list[dict[str, Any]]:
    foundation_done = _foundation_completed()
    grouped_done = _grouped_completed()
    code_fp = pipeline_master.get_current_code_fingerprint()
    data_fp = pipeline_master.get_current_data_fingerprint()
    config_fp = _config_fingerprint()
    rows: list[dict[str, Any]] = []

    for target in pipeline_master.TARGETS_TO_RUN:
        for arm, _run_ablation, uses_paired_split, _apply_harmonization in pipeline_master.RUN_SPECS:
            split_type = "grouped_primary" if uses_paired_split else "official_fold"
            key = (arm, target)
            done = foundation_done.get(key)
            rows.append(
                {
                    "job_id": f"foundation::{arm}::{target}",
                    "target": target,
                    "arm": arm,
                    "split_type": split_type,
                    "seed": "",
                    "priority": _priority(target),
                    "required_for": _required_for(arm, target, split_type),
                    "status": "completed" if done else "planned",
                    "started_at": "",
                    "finished_at": "",
                    "attempt": "1" if done else "0",
                    "code_fingerprint": code_fp,
                    "data_fingerprint": data_fp,
                    "config_fingerprint": config_fp,
                    "artifact_prefix": _artifact_prefix(arm, target),
                    "metrics_path": "results/final_foundation_metrics.csv",
                    "predictions_path": _prediction_path(arm, target),
                    "model_path": _model_path(arm, target),
                    "log_path": "logs/",
                    "failure_reason": "",
                }
            )

    for target in grouped_seed_stability.GROUPED_TARGETS:
        for seed in _seed_list():
            for arm, _run_ablation, _apply_harmonization in grouped_seed_stability.GROUPED_RUN_SPECS:
                key = (arm, target, seed)
                done = grouped_done.get(key)
                rows.append(
                    {
                        "job_id": f"grouped_seed::{arm}::{target}::seed{seed}",
                        "target": target,
                        "arm": arm,
                        "split_type": "grouped_seeded",
                        "seed": str(seed),
                        "priority": _priority(target),
                        "required_for": _required_for(arm, target, "grouped_seeded"),
                        "status": "completed" if done else "planned",
                        "started_at": "",
                        "finished_at": "",
                        "attempt": "1" if done else "0",
                        "code_fingerprint": code_fp,
                        "data_fingerprint": data_fp,
                        "config_fingerprint": config_fp,
                        "artifact_prefix": _artifact_prefix(arm, target, seed),
                        "metrics_path": "results/grouped_seed_metrics.csv",
                        "predictions_path": _prediction_path(arm, target, seed),
                        "model_path": _model_path(arm, target, seed),
                        "log_path": "logs/",
                        "failure_reason": "",
                    }
                )

    return rows


def write_manifest(path: Path) -> list[dict[str, Any]]:
    rows = build_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Write or inspect the ECG MI run manifest.")
    parser.add_argument("command", choices=["write", "status"], nargs="?", default="write")
    parser.add_argument("--path", type=Path, default=project_root / "results" / "run_manifest.csv")
    args = parser.parse_args()

    rows = write_manifest(args.path)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    counts_text = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"Manifest written to {args.path} ({len(rows)} jobs; {counts_text})")


if __name__ == "__main__":
    main()
