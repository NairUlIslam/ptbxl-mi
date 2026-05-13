from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ecg_research_matplotlib")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "shape_functions"
DEFAULT_GROUPED_METRICS = DEFAULT_RESULTS_DIR / "grouped_seed_metrics.csv"
DEFAULT_PATTERN = "ebm_*.joblib"
DEFAULT_FIG_FORMATS = ("png", "pdf")
DEFAULT_DPI = 600
DEFAULT_TOP_K = 20

PRIMARY_BINARY_TARGETS = ("target_MI", "anatomic_MI", "anterior_septal_MI", "inferior_MI", "lateral_MI")
ALL_TARGETS = (
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
    "target_benchmark_multi",
)
RUN_STEMS = {
    "Benchmark_Canonical": "benchmark_canonical",
    "Rigorous_CanonicalAblation": "rigorous_canonicalablation",
    "Benchmark_Paired": "benchmark_paired",
    "Rigorous_AblationOnly": "rigorous_ablationonly",
    "Rigorous_Full": "rigorous_full",
}
RUN_NAMES_BY_STEM = {stem: run for run, stem in RUN_STEMS.items()}
TIMESTAMP_RE = re.compile(r"^(?P<stem>.+)_(?P<timestamp>\d{8}_\d{6})$")
SEED_SUFFIX_RE = re.compile(r"^(?P<target>.+)_seed(?P<seed>\d+)$")
REPRESENTATIVE_METRICS = ("AUROC", "MCC")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRecord:
    path: Path
    run: str
    target: str
    seed: int | None
    timestamp: str

    @property
    def model_name(self) -> str:
        return self.path.name

    @property
    def artifact_suffix(self) -> str:
        return "" if self.seed is None else f"seed{self.seed}"

    def manifest_payload(self, root: Path = PROJECT_ROOT) -> dict[str, Any]:
        try:
            model_path = str(self.path.resolve().relative_to(root.resolve()))
        except ValueError:
            model_path = str(self.path.resolve())
        return {
            "path": model_path,
            "model_name": self.model_name,
            "run": self.run,
            "target": self.target,
            "seed": self.seed,
            "artifact_suffix": self.artifact_suffix,
            "timestamp": self.timestamp,
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate shape-function figures from saved Explainable Boosting Models."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing saved .joblib EBM models.",
    )
    parser.add_argument(
        "--model-path",
        action="append",
        default=[],
        type=Path,
        help="Specific model file to plot. May be repeated. Overrides --selection and seed figure selection.",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="Glob pattern used inside --models-dir when no --model-path is supplied.",
    )
    parser.add_argument(
        "--selection",
        choices=("rigorous-full-all-targets", "primary-binary", "target-mi", "all-unsuffixed"),
        default="rigorous-full-all-targets",
        help="Model family to plot when --model-path is not supplied.",
    )
    parser.add_argument(
        "--seed-mode",
        choices=("representative", "stability-table-only", "fixed", "none"),
        default="representative",
        help=(
            "Seed interpretability behavior. The default plots one deterministic representative "
            "Rigorous_Full seed and writes seed stability summaries."
        ),
    )
    parser.add_argument(
        "--seed-number",
        type=int,
        default=None,
        help="Seed to plot when --seed-mode fixed is used.",
    )
    parser.add_argument(
        "--grouped-metrics",
        type=Path,
        default=DEFAULT_GROUPED_METRICS,
        help="Grouped seed metrics CSV used for representative seed selection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where figures and manifests will be written.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of highest-importance terms to plot per model.",
    )
    parser.add_argument(
        "--all-terms",
        action="store_true",
        help="Plot every available term instead of only the top-k terms.",
    )
    parser.add_argument(
        "--include-interactions",
        action="store_true",
        help="Include pairwise interaction heatmaps when they exist.",
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Optional cap on the number of selected models processed after sorting.",
    )
    parser.add_argument(
        "--fig-format",
        "--fig-formats",
        dest="fig_formats",
        nargs="+",
        choices=("png", "pdf", "svg"),
        default=list(DEFAULT_FIG_FORMATS),
        help="One or more figure formats. Defaults to publication-ready PNG and PDF.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Raster DPI for saved figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite figure files even if they already exist.",
    )
    args = parser.parse_args(argv)

    if not args.all_terms and args.top_k < 1:
        parser.error("--top-k must be at least 1 unless --all-terms is used.")
    if args.max_models is not None and args.max_models < 1:
        parser.error("--max-models must be at least 1 when provided.")
    if args.seed_mode == "fixed" and args.seed_number is None:
        parser.error("--seed-number is required when --seed-mode fixed is used.")
    if args.seed_number is not None and args.seed_number < 0:
        parser.error("--seed-number must be non-negative.")
    args.fig_formats = list(dict.fromkeys(args.fig_formats))
    return args


def _resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _safe_slug(text: str, max_len: int = 140) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return slug[:max_len] or "term"


def _coerce_float_vector(values: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0:
        return None
    return arr


def _parse_model_record(path: Path) -> ModelRecord | None:
    if path.suffix != ".joblib" or not path.name.startswith("ebm_"):
        return None
    body = path.stem[len("ebm_") :]
    match = TIMESTAMP_RE.match(body)
    if not match:
        return None
    artifact_stem = match.group("stem")
    timestamp = match.group("timestamp")
    for run_stem in sorted(RUN_NAMES_BY_STEM, key=len, reverse=True):
        prefix = f"{run_stem}_"
        if not artifact_stem.startswith(prefix):
            continue
        target_part = artifact_stem[len(prefix) :]
        seed_match = SEED_SUFFIX_RE.match(target_part)
        seed = None
        target = target_part
        if seed_match:
            target = seed_match.group("target")
            seed = int(seed_match.group("seed"))
        return ModelRecord(
            path=path.resolve(),
            run=RUN_NAMES_BY_STEM[run_stem],
            target=target,
            seed=seed,
            timestamp=timestamp,
        )
    return None


def _discover_model_records(models_dir: Path, pattern: str) -> list[ModelRecord]:
    models_dir = _resolve_project_path(models_dir)
    records = []
    for path in sorted(models_dir.glob(pattern)):
        record = _parse_model_record(path)
        if record is not None:
            records.append(record)
    return sorted(records, key=_record_sort_key)


def _record_sort_key(record: ModelRecord) -> tuple[str, str, int, str, str]:
    seed = -1 if record.seed is None else record.seed
    return (record.run, record.target, seed, record.timestamp, record.model_name)


def _targets_for_selection(selection: str) -> tuple[str, ...] | None:
    if selection == "rigorous-full-all-targets":
        return ALL_TARGETS
    if selection == "primary-binary":
        return PRIMARY_BINARY_TARGETS
    if selection == "target-mi":
        return ("target_MI",)
    if selection == "all-unsuffixed":
        return None
    raise ValueError(f"Unsupported selection mode: {selection}")


def _records_by_target(records: Sequence[ModelRecord]) -> dict[str, ModelRecord]:
    out: dict[str, ModelRecord] = {}
    for record in records:
        if record.target in out:
            raise ValueError(
                f"Multiple model files matched {record.run}/{record.target}/{record.artifact_suffix or 'unsuffixed'}."
            )
        out[record.target] = record
    return out


def _select_unsuffixed_records(records: Sequence[ModelRecord], selection: str) -> list[ModelRecord]:
    if selection == "all-unsuffixed":
        selected = [record for record in records if record.seed is None]
        if not selected:
            raise FileNotFoundError("No unsuffixed model files were found.")
        return sorted(selected, key=_record_sort_key)

    targets = _targets_for_selection(selection)
    if targets is None:
        raise ValueError(f"Unsupported selection mode: {selection}")
    selected = [
        record
        for record in records
        if record.run == "Rigorous_Full" and record.seed is None and record.target in targets
    ]
    by_target = _records_by_target(selected)
    missing = [target for target in targets if target not in by_target]
    if missing:
        raise FileNotFoundError(
            "Missing unsuffixed Rigorous_Full model(s): " + ", ".join(missing)
        )
    return [by_target[target] for target in targets]


def _select_seed_records(
    records: Sequence[ModelRecord],
    targets: Sequence[str],
    seed: int,
) -> list[ModelRecord]:
    selected = [
        record
        for record in records
        if record.run == "Rigorous_Full" and record.seed == seed and record.target in targets
    ]
    by_target = _records_by_target(selected)
    missing = [target for target in targets if target not in by_target]
    if missing:
        raise FileNotFoundError(
            f"Missing Rigorous_Full seed{seed} model(s): " + ", ".join(missing)
        )
    return [by_target[target] for target in targets]


def _seed_eligible_targets(records: Sequence[ModelRecord], targets: Sequence[str]) -> list[str]:
    available = {
        record.target
        for record in records
        if record.run == "Rigorous_Full" and record.seed is not None
    }
    return [target for target in targets if target in available]


def _load_grouped_metrics(grouped_metrics_path: Path) -> pd.DataFrame:
    grouped_metrics_path = _resolve_project_path(grouped_metrics_path)
    if not grouped_metrics_path.exists():
        raise FileNotFoundError(f"Missing grouped seed metrics file: {grouped_metrics_path}")
    df = pd.read_csv(grouped_metrics_path)
    required = {"Run", "Target", "Seed", *REPRESENTATIVE_METRICS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Grouped seed metrics file is missing required columns: {missing}")
    return df


def choose_representative_seed(
    grouped_metrics: pd.DataFrame,
    records: Sequence[ModelRecord],
    targets: Sequence[str],
) -> tuple[int, pd.DataFrame]:
    seed_df = grouped_metrics[
        (grouped_metrics["Run"] == "Rigorous_Full") & (grouped_metrics["Target"].isin(targets))
    ].copy()
    if seed_df.empty:
        raise ValueError("No Rigorous_Full grouped seed rows were found for selected targets.")

    available_seeds_by_target = {
        target: {
            record.seed
            for record in records
            if record.run == "Rigorous_Full" and record.target == target and record.seed is not None
        }
        for target in targets
    }
    complete_model_seeds = set.intersection(*available_seeds_by_target.values()) if targets else set()
    if not complete_model_seeds:
        raise FileNotFoundError("No seed has complete Rigorous_Full model files for all selected targets.")

    seed_df["Seed"] = seed_df["Seed"].astype(int)
    seed_df = seed_df[seed_df["Seed"].isin(complete_model_seeds)].copy()
    for metric in REPRESENTATIVE_METRICS:
        seed_df[metric] = pd.to_numeric(seed_df[metric], errors="coerce")
    seed_df = seed_df.dropna(subset=list(REPRESENTATIVE_METRICS))

    target_counts = seed_df.groupby("Seed")["Target"].nunique()
    complete_metric_seeds = set(target_counts[target_counts == len(targets)].index.astype(int))
    if not complete_metric_seeds:
        raise ValueError("No seed has complete AUROC/MCC metrics for all selected targets.")
    seed_df = seed_df[seed_df["Seed"].isin(complete_metric_seeds)].copy()

    medians = seed_df.groupby("Target")[list(REPRESENTATIVE_METRICS)].median()
    rows = []
    for seed, group in seed_df.groupby("Seed"):
        distances = []
        for row in group.itertuples(index=False):
            for metric in REPRESENTATIVE_METRICS:
                distances.append(abs(float(getattr(row, metric)) - float(medians.loc[row.Target, metric])))
        rows.append(
            {
                "Seed": int(seed),
                "Representative_Score": float(np.mean(distances)),
                "Targets_Represented": int(group["Target"].nunique()),
                "Metric_Count": int(len(distances)),
            }
        )
    score_df = pd.DataFrame(rows).sort_values(["Representative_Score", "Seed"]).reset_index(drop=True)
    return int(score_df.iloc[0]["Seed"]), score_df


def resolve_model_selection(args: argparse.Namespace) -> tuple[list[ModelRecord], int | None, pd.DataFrame | None]:
    explicit_paths = [_resolve_project_path(path) for path in args.model_path]
    if explicit_paths:
        missing = [str(path) for path in explicit_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("Model paths not found: " + ", ".join(missing))
        records = []
        for path in explicit_paths:
            record = _parse_model_record(path)
            if record is None:
                raise ValueError(f"Could not parse EBM model artifact name: {path.name}")
            records.append(record)
        if args.max_models is not None:
            records = records[: args.max_models]
        return sorted(records, key=_record_sort_key), None, None

    all_records = _discover_model_records(args.models_dir, args.pattern)
    if not all_records:
        raise FileNotFoundError("No model files matched the requested inputs.")

    selected = _select_unsuffixed_records(all_records, args.selection)
    selected_seed = None
    seed_scores = None
    targets = [record.target for record in selected if record.run == "Rigorous_Full" and record.seed is None]
    seed_targets = _seed_eligible_targets(all_records, targets)

    if args.seed_mode == "representative":
        if not seed_targets:
            raise FileNotFoundError("No seeded Rigorous_Full model files were found for the selected targets.")
        missing_seed_targets = sorted(set(targets) - set(seed_targets))
        if missing_seed_targets:
            logger.warning(
                "Skipping representative seed figures for targets without seed models: %s",
                ", ".join(missing_seed_targets),
            )
        grouped_metrics = _load_grouped_metrics(args.grouped_metrics)
        selected_seed, seed_scores = choose_representative_seed(grouped_metrics, all_records, seed_targets)
        selected.extend(_select_seed_records(all_records, seed_targets, selected_seed))
    elif args.seed_mode == "fixed":
        if not seed_targets:
            raise FileNotFoundError("No seeded Rigorous_Full model files were found for the selected targets.")
        missing_seed_targets = sorted(set(targets) - set(seed_targets))
        if missing_seed_targets:
            logger.warning(
                "Skipping fixed seed figures for targets without seed models: %s",
                ", ".join(missing_seed_targets),
            )
        selected_seed = int(args.seed_number)
        selected.extend(_select_seed_records(all_records, seed_targets, selected_seed))
    elif args.seed_mode == "stability-table-only":
        if not seed_targets:
            raise FileNotFoundError("No seeded Rigorous_Full model files were found for the selected targets.")
        grouped_metrics = _load_grouped_metrics(args.grouped_metrics)
        selected_seed, seed_scores = choose_representative_seed(grouped_metrics, all_records, seed_targets)
        selected_seed = None
    elif args.seed_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported seed mode: {args.seed_mode}")

    if args.max_models is not None:
        selected = selected[: args.max_models]
    return sorted(selected, key=_record_sort_key), selected_seed, seed_scores


def _term_importances(model: Any, explanation: Any) -> np.ndarray:
    n_terms = len(model.term_names_)
    try:
        importances = np.asarray(model.term_importances(), dtype=float).reshape(-1)
        if importances.size == n_terms:
            return importances
    except Exception:
        pass

    fallback = np.zeros(n_terms, dtype=float)
    for idx in range(n_terms):
        scores = explanation.data(idx).get("scores")
        if scores is None:
            continue
        arr = np.asarray(scores, dtype=float)
        if arr.size == 0:
            continue
        fallback[idx] = float(np.nanmean(np.abs(arr)))
    return fallback


def _collect_term_records(model: Any, explanation: Any, include_interactions: bool) -> list[dict[str, Any]]:
    term_features = getattr(model, "term_features_", [(idx,) for idx in range(len(model.term_names_))])
    importances = _term_importances(model, explanation)
    records: list[dict[str, Any]] = []

    for idx, (term_name, feature_ids) in enumerate(zip(model.term_names_, term_features)):
        term_data = explanation.data(idx)
        scores = term_data.get("scores")
        if scores is None:
            continue
        is_interaction = len(feature_ids) > 1 or term_data.get("type") == "interaction"
        if is_interaction and not include_interactions:
            continue
        records.append(
            {
                "index": idx,
                "name": str(term_name),
                "importance": float(importances[idx]),
                "type": term_data.get("type", "unknown"),
                "feature_ids": tuple(feature_ids),
            }
        )

    records.sort(key=lambda row: (-row["importance"], row["index"]))
    return records


def _step_band(values: Any, expected_size: int) -> np.ndarray | None:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size != expected_size:
        return None
    return np.concatenate([arr, arr[-1:]])


def _plot_numeric_univariate(
    ax: plt.Axes,
    edges: np.ndarray,
    scores: np.ndarray,
    lower_bounds: Any,
    upper_bounds: Any,
    class_labels: list[str],
) -> None:
    if scores.ndim == 1:
        y_step = np.concatenate([scores, scores[-1:]])
        ax.step(edges, y_step, where="post", linewidth=2.0, color="#1f5aa6")
        lower_step = _step_band(lower_bounds, scores.shape[0])
        upper_step = _step_band(upper_bounds, scores.shape[0])
        if lower_step is not None and upper_step is not None:
            ax.fill_between(
                edges,
                lower_step,
                upper_step,
                step="post",
                alpha=0.18,
                color="#1f5aa6",
            )
        return

    cmap = plt.get_cmap("tab10")
    for class_idx in range(scores.shape[1]):
        y_step = np.concatenate([scores[:, class_idx], scores[-1:, class_idx]])
        ax.step(
            edges,
            y_step,
            where="post",
            linewidth=1.8,
            color=cmap(class_idx % 10),
            label=f"class {class_labels[class_idx]}",
        )
    ax.legend(frameon=False, fontsize=8, ncol=min(4, scores.shape[1]))


def _plot_categorical_univariate(ax: plt.Axes, labels: list[str], scores: np.ndarray, class_labels: list[str]) -> None:
    x = np.arange(scores.shape[0])
    if scores.ndim == 1:
        ax.bar(x, scores, width=0.8, color="#1f5aa6")
    else:
        n_classes = scores.shape[1]
        width = 0.8 / max(n_classes, 1)
        cmap = plt.get_cmap("tab10")
        offsets = (np.arange(n_classes) - (n_classes - 1) / 2.0) * width
        for class_idx in range(n_classes):
            ax.bar(
                x + offsets[class_idx],
                scores[:, class_idx],
                width=width,
                color=cmap(class_idx % 10),
                label=f"class {class_labels[class_idx]}",
            )
        ax.legend(frameon=False, fontsize=8, ncol=min(4, n_classes))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")


def _interaction_edges(model: Any, feature_idx: int, axis_size: int) -> np.ndarray | None:
    bins_by_order = getattr(model, "bins_", None)
    feature_bounds = getattr(model, "feature_bounds_", None)
    if bins_by_order is None or feature_bounds is None:
        return None

    try:
        bounds = np.asarray(feature_bounds[feature_idx], dtype=float)
        bins = bins_by_order[feature_idx]
    except Exception:
        return None

    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
        return None
    if not isinstance(bins, list) or len(bins) < 2:
        return None

    cuts = np.asarray(bins[1], dtype=float)
    if cuts.ndim != 1 or cuts.size + 1 != axis_size:
        return None

    edges = np.concatenate([[bounds[0]], cuts, [bounds[1]]])
    if edges.size != axis_size + 1 or not np.all(np.diff(edges) > 0):
        return None
    return edges


def _plot_interaction(ax: plt.Axes, model: Any, term_name: str, scores: np.ndarray, feature_ids: tuple[int, ...]) -> None:
    if scores.ndim != 2 or len(feature_ids) != 2:
        raise ValueError(f"Unsupported interaction term layout for {term_name}.")

    y_feature_idx, x_feature_idx = feature_ids
    x_edges = _interaction_edges(model, x_feature_idx, scores.shape[1])
    y_edges = _interaction_edges(model, y_feature_idx, scores.shape[0])
    score_limit = float(np.nanmax(np.abs(scores))) if np.size(scores) else 1.0
    score_limit = score_limit if np.isfinite(score_limit) and score_limit > 0 else 1.0

    if x_edges is not None and y_edges is not None:
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            scores,
            shading="flat",
            cmap="coolwarm",
            vmin=-score_limit,
            vmax=score_limit,
        )
        ax.set_xlabel(str(model.feature_names_in_[x_feature_idx]))
        ax.set_ylabel(str(model.feature_names_in_[y_feature_idx]))
    else:
        mesh = ax.imshow(
            scores,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-score_limit,
            vmax=score_limit,
        )
        ax.set_xlabel(f"{model.feature_names_in_[x_feature_idx]} interaction bins")
        ax.set_ylabel(f"{model.feature_names_in_[y_feature_idx]} interaction bins")

    ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04, label="Additive score")


def _save_figure(fig: plt.Figure, output_stem: Path, fig_formats: Sequence[str], dpi: int) -> list[Path]:
    output_paths: list[Path] = []
    for fig_format in fig_formats:
        output_path = output_stem.with_suffix(f".{fig_format}")
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        output_paths.append(output_path)
    return output_paths


def _plot_term_figure(
    model: Any,
    explanation: Any,
    record: dict[str, Any],
    output_stem: Path,
    fig_formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    term_data = explanation.data(record["index"])
    scores = np.asarray(term_data.get("scores"), dtype=float)
    feature_ids = record["feature_ids"]
    class_labels = [str(label) for label in getattr(model, "classes_", range(scores.shape[-1] if scores.ndim > 1 else 2))]
    is_interaction = len(feature_ids) > 1 or record["type"] == "interaction"

    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    if is_interaction:
        _plot_interaction(ax, model, record["name"], scores, feature_ids)
    else:
        ax.axhline(0.0, color="#444444", linewidth=1.0, alpha=0.7)
        names = term_data.get("names") or []
        numeric_edges = _coerce_float_vector(names)
        if numeric_edges is not None and numeric_edges.size == scores.shape[0] + 1:
            _plot_numeric_univariate(
                ax,
                numeric_edges,
                scores,
                term_data.get("lower_bounds"),
                term_data.get("upper_bounds"),
                class_labels,
            )
            ax.set_xlabel(str(record["name"]))
        else:
            labels = [str(item) for item in names]
            if len(labels) != scores.shape[0]:
                labels = [f"bin_{idx}" for idx in range(scores.shape[0])]
            _plot_categorical_univariate(ax, labels, scores, class_labels)
            ax.set_xlabel(str(record["name"]))
        ax.set_ylabel("Additive score")

    ax.set_title(record["name"], loc="left", fontsize=12, fontweight="bold")
    ax.set_title(f"importance={record['importance']:.4f}", loc="right", fontsize=10)
    fig.tight_layout()
    output_paths = _save_figure(fig, output_stem, fig_formats, dpi=dpi)
    plt.close(fig)
    return output_paths


def _plot_importance_summary(
    records: list[dict[str, Any]],
    output_stem: Path,
    fig_formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    if not records:
        return []

    labels = [record["name"] for record in records]
    values = [record["importance"] for record in records]
    colors = ["#1f5aa6" if len(record["feature_ids"]) == 1 else "#c75b12" for record in records]

    height = max(4.0, 0.38 * len(records) + 1.0)
    fig, ax = plt.subplots(figsize=(10.0, height))
    y_pos = np.arange(len(records))
    ax.barh(y_pos, values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Global term importance")
    ax.set_title("Top plotted terms", loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_paths = _save_figure(fig, output_stem, fig_formats, dpi=dpi)
    plt.close(fig)
    return output_paths


def _write_manifest(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return

    fieldnames = [
        "model_name",
        "model_path",
        "run",
        "target",
        "artifact_suffix",
        "rank",
        "term_index",
        "term_name",
        "term_type",
        "importance",
        "figure_format",
        "figure_path",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_figures_for_model(
    record: ModelRecord,
    output_dir: Path,
    top_k: int,
    all_terms: bool,
    include_interactions: bool,
    fig_formats: Sequence[str],
    dpi: int,
    overwrite: bool,
) -> list[dict[str, Any]]:
    logger.info("Loading model: %s", record.model_name)
    model = joblib.load(record.path)
    explanation = model.explain_global()
    records = _collect_term_records(model, explanation, include_interactions=include_interactions)
    if not records:
        logger.warning("No plottable terms found in %s", record.model_name)
        return []

    selected = records if all_terms else records[:top_k]
    model_output_dir = output_dir / record.path.stem
    model_output_dir.mkdir(parents=True, exist_ok=True)

    summary_stem = model_output_dir / "top_terms"
    summary_paths = [summary_stem.with_suffix(f".{fig_format}") for fig_format in fig_formats]
    if overwrite or any(not path.exists() for path in summary_paths):
        _plot_importance_summary(selected, summary_stem, fig_formats, dpi=dpi)

    manifest_rows: list[dict[str, Any]] = []
    for rank, term_record in enumerate(selected, start=1):
        file_stem = model_output_dir / f"{rank:03d}_{term_record['index']:04d}_{_safe_slug(term_record['name'])}"
        expected_paths = [file_stem.with_suffix(f".{fig_format}") for fig_format in fig_formats]
        if overwrite or any(not path.exists() for path in expected_paths):
            _plot_term_figure(model, explanation, term_record, file_stem, fig_formats, dpi=dpi)
        for figure_path in expected_paths:
            manifest_rows.append(
                {
                    "model_name": record.model_name,
                    "model_path": str(record.path),
                    "run": record.run,
                    "target": record.target,
                    "artifact_suffix": record.artifact_suffix,
                    "rank": rank,
                    "term_index": term_record["index"],
                    "term_name": term_record["name"],
                    "term_type": term_record["type"],
                    "importance": f"{term_record['importance']:.8f}",
                    "figure_format": figure_path.suffix.lstrip("."),
                    "figure_path": str(figure_path),
                }
            )

    _write_manifest(manifest_rows, model_output_dir / "manifest.csv")
    logger.info("Wrote %d figure manifest rows for %s", len(manifest_rows), record.model_name)
    return manifest_rows


def _seed_records_for_stability(records: Sequence[ModelRecord], targets: Sequence[str]) -> list[ModelRecord]:
    return sorted(
        [
            record
            for record in records
            if record.run == "Rigorous_Full" and record.seed is not None and record.target in targets
        ],
        key=_record_sort_key,
    )


def build_seed_shape_stability_table(
    seed_records: Sequence[ModelRecord],
    top_k: int,
    include_interactions: bool,
) -> pd.DataFrame:
    rows = []
    for record in seed_records:
        logger.info("Loading seed model for shape stability: %s", record.model_name)
        model = joblib.load(record.path)
        explanation = model.explain_global()
        terms = _collect_term_records(model, explanation, include_interactions=include_interactions)[:top_k]
        for rank, term in enumerate(terms, start=1):
            rows.append(
                {
                    "Target": record.target,
                    "Seed": record.seed,
                    "Term_Name": term["name"],
                    "Term_Index": term["index"],
                    "Term_Type": term["type"],
                    "Rank": rank,
                    "Importance": term["importance"],
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "Target",
                "Term_Name",
                "Seed_Count",
                "Seeds_With_Term",
                "Presence_Fraction",
                "Mean_Importance",
                "Std_Importance",
                "Median_Rank",
                "Min_Rank",
                "Max_Rank",
            ]
        )

    detail = pd.DataFrame(rows)
    total_seeds = detail.groupby("Target")["Seed"].nunique().rename("Seed_Count")
    grouped = (
        detail.groupby(["Target", "Term_Name"])
        .agg(
            Seeds_With_Term=("Seed", "nunique"),
            Mean_Importance=("Importance", "mean"),
            Std_Importance=("Importance", "std"),
            Median_Rank=("Rank", "median"),
            Min_Rank=("Rank", "min"),
            Max_Rank=("Rank", "max"),
        )
        .reset_index()
        .merge(total_seeds.reset_index(), on="Target", how="left")
    )
    grouped["Presence_Fraction"] = grouped["Seeds_With_Term"] / grouped["Seed_Count"]
    return grouped[
        [
            "Target",
            "Term_Name",
            "Seed_Count",
            "Seeds_With_Term",
            "Presence_Fraction",
            "Mean_Importance",
            "Std_Importance",
            "Median_Rank",
            "Min_Rank",
            "Max_Rank",
        ]
    ].sort_values(["Target", "Presence_Fraction", "Mean_Importance"], ascending=[True, False, False])


def _pipeline_fingerprints(results_dir: Path) -> dict[str, str]:
    metrics_path = results_dir / "final_foundation_metrics.csv"
    if not metrics_path.exists():
        return {}
    try:
        fm = pd.read_csv(metrics_path, usecols=["Code_Fingerprint", "Data_Fingerprint"])
    except Exception:
        return {}
    out = {}
    if "Code_Fingerprint" in fm and not fm["Code_Fingerprint"].dropna().empty:
        out["Pipeline_Code_Fingerprint"] = str(fm["Code_Fingerprint"].dropna().iloc[0])
    if "Data_Fingerprint" in fm and not fm["Data_Fingerprint"].dropna().empty:
        out["Pipeline_Data_Fingerprint"] = str(fm["Data_Fingerprint"].dropna().iloc[0])
    return out


def _write_run_manifest(
    output_path: Path,
    args: argparse.Namespace,
    selected_records: Sequence[ModelRecord],
    selected_seed: int | None,
    seed_scores: pd.DataFrame | None,
    figure_manifest_rows: Sequence[dict[str, Any]],
    seed_stability_path: Path | None,
) -> None:
    results_dir = _resolve_project_path(DEFAULT_RESULTS_DIR)
    payload = {
        "Generated_At_UTC": datetime.now(timezone.utc).isoformat(),
        "Selection": args.selection,
        "Seed_Mode": args.seed_mode,
        "Selected_Seed": selected_seed,
        "Top_K": args.top_k,
        "All_Terms": bool(args.all_terms),
        "Include_Interactions": bool(args.include_interactions),
        "Figure_Formats": list(args.fig_formats),
        "DPI": int(args.dpi),
        "Model_Count": len(selected_records),
        "Figure_Manifest_Row_Count": len(figure_manifest_rows),
        "Selected_Models": [record.manifest_payload() for record in selected_records],
        "Seed_Stability_File": None if seed_stability_path is None else str(seed_stability_path),
        **_pipeline_fingerprints(results_dir),
    }
    if seed_scores is not None:
        payload["Representative_Seed_Scores"] = seed_scores.to_dict(orient="records")
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        logger.warning("Matplotlib style seaborn-v0_8-whitegrid unavailable; using default style.")

    output_dir = _resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_records, selected_seed, seed_scores = resolve_model_selection(args)
    logger.info("Selected %d model(s) for shape-function figures.", len(selected_records))
    if selected_seed is not None:
        logger.info("Selected representative/fixed seed for shape figures: seed%s", selected_seed)

    all_manifest_rows: list[dict[str, Any]] = []
    for record in selected_records:
        all_manifest_rows.extend(
            generate_figures_for_model(
                record=record,
                output_dir=output_dir,
                top_k=args.top_k,
                all_terms=args.all_terms,
                include_interactions=args.include_interactions,
                fig_formats=args.fig_formats,
                dpi=args.dpi,
                overwrite=args.overwrite,
            )
        )

    if all_manifest_rows:
        _write_manifest(all_manifest_rows, output_dir / "manifest_all_models.csv")

    seed_stability_path = None
    if args.seed_mode in {"representative", "stability-table-only"} and not args.model_path:
        all_records = _discover_model_records(args.models_dir, args.pattern)
        targets = [record.target for record in selected_records if record.run == "Rigorous_Full" and record.seed is None]
        seed_records = _seed_records_for_stability(all_records, _seed_eligible_targets(all_records, targets))
        if seed_records:
            seed_stability = build_seed_shape_stability_table(
                seed_records=seed_records,
                top_k=args.top_k,
                include_interactions=args.include_interactions,
            )
            seed_stability_path = output_dir / "seed_shape_stability.csv"
            seed_stability.to_csv(seed_stability_path, index=False)
            logger.info("Seed shape-stability table saved to %s", seed_stability_path)

    _write_run_manifest(
        output_path=output_dir / "shape_function_run_manifest.json",
        args=args,
        selected_records=selected_records,
        selected_seed=selected_seed,
        seed_scores=seed_scores,
        figure_manifest_rows=all_manifest_rows,
        seed_stability_path=seed_stability_path,
    )
    logger.info("Completed shape-function figure generation for %d model(s).", len(selected_records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
