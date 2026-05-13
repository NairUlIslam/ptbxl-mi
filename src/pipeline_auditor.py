import polars as pl
import numpy as np
import logging
import sys
from sklearn import metrics

logger = logging.getLogger(__name__)

# Minimum subgroup size for reliable metrics
MIN_SUBGROUP_SIZE = 50
MIN_DEVICE_AUDIT_SIZE = 100
BOOTSTRAP_RESAMPLES = 1000
BINARY_THRESHOLD_AUDIT_TARGETS = {
    "target_MI",
    "anatomic_MI",
    "injury_pattern_MI",
    "anterior_septal_MI",
    "inferior_MI",
    "lateral_MI",
    "posterior_inferoposterior_MI",
}


def _log_metric_suppression(context: str, exc: Exception) -> None:
    logger.debug(f"{context} suppressed due to {type(exc).__name__}: {exc}")


def _supports_binary_threshold_audits(target_col: str) -> bool:
    return target_col in BINARY_THRESHOLD_AUDIT_TARGETS

def _positive_states_for_target(target_col: str, df: pl.DataFrame | None = None) -> list[int]:
    """
    Canonical positive class mapping for each target to prevent metric contamination.
    """
    if target_col in BINARY_THRESHOLD_AUDIT_TARGETS:
        return [1]
    if target_col == "target_stage_multi":
        return [1, 2, 3, 4]
    if target_col == "target_benchmark_multi":
        return [1]     # MI superclass
    raise ValueError(
        f"Unknown target '{target_col}' for positive-state auditing. "
        "Declare explicit positive classes before computing threshold or fairness metrics."
    )


def _positive_pred_rate(pred_series: pl.Series, pos_states: list[int]) -> tuple[float, float]:
    """
    Returns (positive_rate_among_finite_preds, missing_pred_rate).
    """
    arr = _to_numeric_vector(pred_series)
    if arr.size == 0:
        return np.nan, np.nan
    valid = np.isfinite(arr)
    miss_rate = 1.0 - valid.mean()
    if valid.sum() == 0:
        return np.nan, float(miss_rate)
    pos_rate = np.isin(arr[valid].astype(int), np.array(pos_states, dtype=int)).mean()
    return float(pos_rate), float(miss_rate)


def _positive_pred_rate_itt(
    pred_series: pl.Series,
    pos_states: list[int],
    abstention_as_positive: bool,
) -> tuple[float, float]:
    """
    Returns (positive_rate_over_all_rows, missing_pred_rate).

    If `abstention_as_positive` is True, missing predictions are counted as
    harmful positive calls. Otherwise, missing predictions count as failures to
    emit a positive decision.
    """
    arr = _to_numeric_vector(pred_series)
    if arr.size == 0:
        return np.nan, np.nan
    valid = np.isfinite(arr)
    miss_rate = 1.0 - valid.mean()
    pos_valid = np.isin(arr[valid].astype(int), np.array(pos_states, dtype=int)).sum()
    numerator = pos_valid + int((~valid).sum()) if abstention_as_positive else pos_valid
    return float(numerator / arr.size), float(miss_rate)

def _to_numeric_vector(series: pl.Series) -> np.ndarray:
    arr = series.to_numpy()
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.dtype != object:
        return arr.astype(float, copy=False)

    out = np.full(arr.shape[0], np.nan, dtype=float)
    for i, val in enumerate(arr):
        if val is None:
            continue
        if np.isscalar(val):
            try:
                out[i] = float(val)
            except (TypeError, ValueError) as exc:
                _log_metric_suppression("numeric scalar coercion", exc)
                continue
            continue
        try:
            vec = np.asarray(val, dtype=float).reshape(-1)
            if vec.size > 0:
                out[i] = vec[0]
        except (TypeError, ValueError) as exc:
            _log_metric_suppression("numeric vector coercion", exc)
            continue
    return out


def _to_probability_array(series: pl.Series) -> np.ndarray:
    if isinstance(series.dtype, pl.List):
        lens = series.list.len().fill_null(0)
        max_len = int(lens.max() or 0)
        if max_len <= 1:
            return series.list.get(0, null_on_oob=True).cast(pl.Float64, strict=False).to_numpy()
        cols = [
            series.list.get(i, null_on_oob=True).cast(pl.Float64, strict=False).to_numpy()
            for i in range(max_len)
        ]
        return np.column_stack(cols).astype(float, copy=False)

    arr = series.to_numpy()
    if arr.dtype != object:
        return arr.astype(float, copy=False)

    if arr.ndim == 1 and all((x is None or np.isscalar(x)) for x in arr):
        return np.array([np.nan if x is None else x for x in arr], dtype=float)

    rows = [None] * len(arr)
    max_len = 0
    for i, val in enumerate(arr):
        if val is None:
            continue
        try:
            vec = np.asarray(val, dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            _log_metric_suppression("probability vector coercion", exc)
            vec = np.array([], dtype=float)
        rows[i] = vec
        if vec.size > max_len:
            max_len = vec.size

    if max_len <= 1:
        out = np.full(len(arr), np.nan, dtype=float)
        for i, vec in enumerate(rows):
            if vec is not None and vec.size > 0:
                out[i] = vec[0]
        return out

    out = np.full((len(arr), max_len), np.nan, dtype=float)
    for i, vec in enumerate(rows):
        if vec is not None and vec.size > 0:
            out[i, :vec.size] = vec
    return out


def _infer_class_count(y_true: np.ndarray, y_pred_raw: np.ndarray | None, y_prob_raw: np.ndarray) -> int:
    max_label = -1
    for arr in [y_true, y_pred_raw]:
        if arr is None:
            continue
        valid = arr[np.isfinite(arr)]
        if valid.size > 0:
            max_label = max(max_label, int(np.nanmax(valid)))

    prob_classes = y_prob_raw.shape[1] if y_prob_raw.ndim == 2 else 2
    return max(2, max_label + 1, prob_classes)


def _prepare_probabilities(y_prob_raw: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    if n_classes <= 2:
        if y_prob_raw.ndim == 2:
            if y_prob_raw.shape[1] >= 2:
                y_prob = y_prob_raw[:, 1]
            else:
                y_prob = y_prob_raw[:, 0]
        else:
            y_prob = y_prob_raw.reshape(-1)
        y_prob = y_prob.astype(float, copy=False)
        prob_missing = ~np.isfinite(y_prob)
        y_prob = np.clip(y_prob, 0.0, 1.0)
        y_prob[prob_missing] = 0.5
        return y_prob, prob_missing

    if y_prob_raw.ndim == 1:
        y_prob = np.full((len(y_prob_raw), n_classes), np.nan, dtype=float)
        y_prob[:, 0] = y_prob_raw
    else:
        y_prob = y_prob_raw.astype(float, copy=False)

    if y_prob.shape[1] < n_classes:
        y_prob = np.pad(y_prob, ((0, 0), (0, n_classes - y_prob.shape[1])), constant_values=np.nan)
    elif y_prob.shape[1] > n_classes:
        y_prob = y_prob[:, :n_classes]

    finite_mask = np.isfinite(y_prob)
    prob_missing = np.any(~finite_mask, axis=1)
    finite_counts = finite_mask.sum(axis=1)
    finite_sums = np.where(finite_mask, y_prob, 0.0).sum(axis=1)
    row_means = np.divide(
        finite_sums,
        finite_counts,
        out=np.full(y_prob.shape[0], np.nan, dtype=float),
        where=finite_counts > 0
    )
    row_means[~np.isfinite(row_means)] = 1.0 / n_classes
    y_prob = np.where(np.isfinite(y_prob), y_prob, row_means[:, None])
    y_prob = np.clip(y_prob, 0.0, None)
    row_sums = y_prob.sum(axis=1, keepdims=True)
    bad = (~np.isfinite(row_sums[:, 0])) | (row_sums[:, 0] <= 0.0)
    if np.any(bad):
        y_prob[bad] = 1.0 / n_classes
        row_sums = y_prob.sum(axis=1, keepdims=True)
    y_prob = y_prob / row_sums
    return y_prob, prob_missing


def _score_ready_arrays(parsed: dict) -> tuple[np.ndarray, np.ndarray]:
    y_true = parsed["y_true"]
    y_prob = parsed["y_prob"]
    score_valid_mask = parsed.get("score_valid_mask")
    if score_valid_mask is None:
        return y_true, y_prob
    return y_true[score_valid_mask], y_prob[score_valid_mask]


def _prepare_predictions(
    y_pred_raw: np.ndarray | None,
    y_prob: np.ndarray,
    n_classes: int,
    prob_missing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if n_classes <= 2:
        # Use a strict comparison so neutral-imputed 0.5 scores do not become
        # silent positive calls.
        derived = (y_prob > 0.5).astype(int)
    else:
        derived = np.zeros(y_prob.shape[0], dtype=int)
        valid_prob_rows = ~prob_missing
        if np.any(valid_prob_rows):
            derived[valid_prob_rows] = np.argmax(y_prob[valid_prob_rows], axis=1).astype(int)

    if y_pred_raw is None:
        return derived, prob_missing.copy()

    y_pred_raw = y_pred_raw.astype(float, copy=False).reshape(-1)
    raw_missing = ~np.isfinite(y_pred_raw)
    y_pred = derived.copy()
    # Missing or invalid hard predictions remain abstentions even when a
    # usable probability is present for score-based metrics.
    pred_missing = raw_missing.copy()
    if n_classes > 2:
        # For multiclass rows, a non-finite probability vector means the
        # probability simplex is corrupted, so any accompanying hard label is
        # treated as an abstention rather than a trusted class decision.
        pred_missing = pred_missing | prob_missing.copy()
    if np.any(~raw_missing):
        valid_preds = y_pred_raw[~raw_missing].astype(int)
        invalid_labels = (valid_preds < 0) | (valid_preds >= n_classes)
        if np.any(invalid_labels):
            fallback = derived[~raw_missing]
            valid_preds[invalid_labels] = fallback[invalid_labels]
            pred_missing[~raw_missing] = pred_missing[~raw_missing] | invalid_labels
        y_pred[~raw_missing] = valid_preds
    return y_pred, pred_missing


def _apply_abstention_penalty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_missing: np.ndarray,
    n_classes: int,
    y_prob: np.ndarray | None = None,
    prob_missing: np.ndarray | None = None,
) -> np.ndarray:
    """
    For threshold metrics, count true abstentions as errors rather than letting
    neutral fallbacks score as accidental true negatives or positives.
    """
    if not np.any(pred_missing):
        return y_pred

    y_pred_eval = y_pred.copy()
    if n_classes <= 2:
        y_pred_eval[pred_missing] = 1 - y_true[pred_missing]
    else:
        y_pred_eval[pred_missing] = (y_true[pred_missing] + 1) % n_classes
        if y_prob is not None and np.ndim(y_prob) == 2:
            for idx in np.where(pred_missing)[0]:
                if prob_missing is not None and prob_missing[idx]:
                    continue
                row = np.asarray(y_prob[idx], dtype=float).reshape(-1)
                if row.size != n_classes or not np.all(np.isfinite(row)):
                    continue
                true_cls = int(y_true[idx])
                row = row.copy()
                row[true_cls] = -np.inf
                wrong_cls = int(np.argmax(row))
                if wrong_cls != true_cls and np.isfinite(row[wrong_cls]):
                    y_pred_eval[idx] = wrong_cls
    return y_pred_eval


def _compute_multiclass_ovr_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> tuple[float, float, float]:
    y_bins = np.zeros((len(y_true), n_classes), dtype=int)
    for c in range(n_classes):
        y_bins[:, c] = (y_true == c).astype(int)

    aurocs, auprcs, briers = [], [], []
    for c in range(n_classes):
        if len(np.unique(y_bins[:, c])) < 2:
            continue
        try:
            aurocs.append(metrics.roc_auc_score(y_bins[:, c], y_prob[:, c]))
        except ValueError as exc:
            _log_metric_suppression(f"multiclass OVR AUROC class={c}", exc)
        try:
            auprcs.append(metrics.average_precision_score(y_bins[:, c], y_prob[:, c]))
        except ValueError as exc:
            _log_metric_suppression(f"multiclass OVR AUPRC class={c}", exc)
        try:
            briers.append(metrics.brier_score_loss(y_bins[:, c], y_prob[:, c]))
        except ValueError as exc:
            _log_metric_suppression(f"multiclass OVR Brier class={c}", exc)

    auroc = float(np.mean(aurocs)) if aurocs else np.nan
    auprc = float(np.mean(auprcs)) if auprcs else np.nan
    brier = float(np.mean(briers)) if briers else np.nan
    return auroc, auprc, brier


def _extract_scoring_arrays(
    df_sub: pl.DataFrame,
    target_col: str,
    prob_col: str,
    pred_col: str | None = None
) -> dict | None:
    y_true_raw = _to_numeric_vector(df_sub[target_col])
    if y_true_raw.size == 0:
        return None

    label_mask = np.isfinite(y_true_raw)
    if not np.any(label_mask):
        return None

    y_true = y_true_raw[label_mask].astype(int)
    y_prob_raw = _to_probability_array(df_sub[prob_col])
    y_prob_raw = y_prob_raw[label_mask] if y_prob_raw.ndim == 1 else y_prob_raw[label_mask, :]

    y_pred_raw = None
    if pred_col is not None:
        pred_vec = _to_numeric_vector(df_sub[pred_col])
        y_pred_raw = pred_vec[label_mask]

    n_classes = _infer_class_count(y_true, y_pred_raw, y_prob_raw)
    y_prob, prob_missing = _prepare_probabilities(y_prob_raw, n_classes)

    out = {
        "y_true": y_true,
        "y_prob": y_prob,
        "n_classes": n_classes,
        "label_mask": label_mask,
        "prob_missing": prob_missing,
        "score_valid_mask": (~prob_missing.copy()) if n_classes > 2 else np.ones(len(y_true), dtype=bool),
    }

    if pred_col is not None:
        y_pred, pred_missing = _prepare_predictions(y_pred_raw, y_prob, n_classes, prob_missing)
        out["y_pred"] = y_pred
        out["pred_missing"] = pred_missing
    return out


def _extract_missingness_rates(
    df_sub: pl.DataFrame,
    target_col: str,
    prob_col: str,
    pred_col: str | None = None,
) -> dict[str, float]:
    """
    Summarize subgroup probability missingness, hard-prediction missingness,
    and combined abstention using the same scoring parser as the global audit.
    """
    parsed = _extract_scoring_arrays(df_sub, target_col=target_col, prob_col=prob_col, pred_col=pred_col)
    if parsed is None:
        return {
            "prob_missing_rate": np.nan,
            "pred_missing_rate": np.nan,
            "abstention_rate": np.nan,
        }

    prob_missing = parsed["prob_missing"]
    prob_missing_rate = float(np.mean(prob_missing)) if prob_missing.size > 0 else np.nan
    if pred_col is None:
        pred_missing = np.zeros_like(prob_missing, dtype=bool)
        pred_missing_rate = np.nan
    else:
        pred_missing = parsed["pred_missing"]
        pred_missing_rate = float(np.mean(pred_missing)) if pred_missing.size > 0 else np.nan
    abstention_rate = float(np.mean(prob_missing | pred_missing)) if prob_missing.size > 0 else np.nan
    return {
        "prob_missing_rate": prob_missing_rate,
        "pred_missing_rate": pred_missing_rate,
        "abstention_rate": abstention_rate,
    }


def _compute_auroc(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    if n_classes <= 2:
        try:
            return float(metrics.roc_auc_score(y_true, y_prob))
        except ValueError as exc:
            _log_metric_suppression("binary AUROC", exc)
            return np.nan
    auroc, _, _ = _compute_multiclass_ovr_metrics(y_true, y_prob, n_classes)
    return auroc


def calculate_global_metrics(test_df: pl.DataFrame, target_col: str = 'target_MI', prob_col: str = 'prob_MI', pred_col: str = 'pred_MI') -> dict:
    """
    Computes global metrics with Bootstrap 95% CIs for AUROC, MCC, and F1.
    Missing probabilities are neutral-imputed for score-based metrics, while
    true abstentions are counted as errors for threshold metrics.
    """
    logger.info("Computing global metrics...")
    n_raw = test_df.height
    parsed = _extract_scoring_arrays(test_df, target_col=target_col, prob_col=prob_col, pred_col=pred_col)
    if parsed is None:
        return {
            'AUROC': np.nan, 'AUPRC': np.nan, 'Accuracy': np.nan, 'Balanced_Acc': np.nan,
            'F1': np.nan, 'MCC': np.nan, 'Sensitivity': np.nan, 'Specificity': np.nan,
            'Macro_Sensitivity': np.nan, 'Macro_Specificity': np.nan,
            'Sensitivity_Pos': np.nan, 'Specificity_Neg': np.nan,
            'Brier': np.nan, 'Abstention_Rate': 1.0,
            'Coverage_Rate': 0.0, 'Label_Missing_Rate': 1.0,
            'Prob_Missing_Rate': 1.0, 'Pred_Missing_Rate': 1.0,
            'Test_N': np.nan, 'Test_Pos_N': np.nan, 'Test_Neg_N': np.nan,
            'Test_Pos_Rate': np.nan, 'Test_Class_Counts': "",
            'AUPRC_Note': "",
            'AUROC_CI_Low': np.nan, 'AUROC_CI_High': np.nan,
            'MCC_CI_Low': np.nan, 'MCC_CI_High': np.nan,
            'F1_CI_Low': np.nan, 'F1_CI_High': np.nan
        }

    y_true = parsed["y_true"]
    y_prob = parsed["y_prob"]
    y_pred = parsed["y_pred"]
    n_global_classes = parsed["n_classes"]
    prob_missing = parsed["prob_missing"]
    score_valid_mask = parsed["score_valid_mask"]
    pred_missing = parsed["pred_missing"]
    patient_ids = None
    if "patient_id" in test_df.columns:
        pid_raw = test_df["patient_id"].to_numpy()
        patient_ids = pid_raw[parsed["label_mask"]]
    n_labeled = len(y_true)
    abstention_mask = prob_missing | pred_missing
    abstention_rate = float(abstention_mask.mean()) if n_labeled > 0 else 1.0
    coverage_rate = 1.0 - abstention_rate
    label_missing_rate = 1.0 - (n_labeled / n_raw if n_raw > 0 else 0.0)
    prob_missing_rate = float(prob_missing.mean()) if n_labeled > 0 else 1.0
    pred_missing_rate = float(pred_missing.mean()) if n_labeled > 0 else 1.0
    y_pred_eval = _apply_abstention_penalty(
        y_true,
        y_pred,
        pred_missing,
        n_global_classes,
        y_prob=y_prob if n_global_classes > 2 else None,
        prob_missing=prob_missing if n_global_classes > 2 else None,
    )

    if n_labeled == 0:
        return {
            'AUROC': np.nan, 'AUPRC': np.nan, 'Accuracy': np.nan, 'Balanced_Acc': np.nan,
            'F1': np.nan, 'MCC': np.nan, 'PPV': np.nan, 'NPV': np.nan,
            'Sensitivity': np.nan, 'Specificity': np.nan,
            'Macro_Sensitivity': np.nan, 'Macro_Specificity': np.nan,
            'Macro_PPV': np.nan,
            'Sensitivity_Pos': np.nan, 'Specificity_Neg': np.nan,
            'Brier': np.nan, 'Abstention_Rate': 1.0,
            'Coverage_Rate': 0.0, 'Label_Missing_Rate': label_missing_rate,
            'Prob_Missing_Rate': 1.0, 'Pred_Missing_Rate': 1.0,
            'Test_N': 0, 'Test_Pos_N': 0 if n_global_classes <= 2 else np.nan, 'Test_Neg_N': 0 if n_global_classes <= 2 else np.nan,
            'Test_Pos_Rate': 0.0 if n_global_classes <= 2 else np.nan,
            'Test_Class_Counts': "|".join([f"{i}:0" for i in range(n_global_classes)]) if n_global_classes > 2 else "",
            'AUPRC_Note': "AUPRC depends on prevalence; compare with Test_Pos_Rate" if n_global_classes <= 2 else "",
            'AUROC_CI_Low': np.nan, 'AUROC_CI_High': np.nan,
            'MCC_CI_Low': np.nan, 'MCC_CI_High': np.nan,
            'F1_CI_Low': np.nan, 'F1_CI_High': np.nan
        }

    if n_global_classes <= 2:
        all_global_classes = np.array([0, 1])
    else:
        all_global_classes = np.arange(n_global_classes)
    cm = metrics.confusion_matrix(y_true, y_pred_eval, labels=all_global_classes)

    if n_global_classes <= 2:
        try:
            auroc = metrics.roc_auc_score(y_true, y_prob)
        except ValueError as exc:
            _log_metric_suppression("global binary AUROC", exc)
            auroc = np.nan
        try:
            auprc = metrics.average_precision_score(y_true, y_prob)
        except ValueError as exc:
            _log_metric_suppression("global binary AUPRC", exc)
            auprc = np.nan
        try:
            brier = metrics.brier_score_loss(y_true, y_prob)
        except ValueError as exc:
            _log_metric_suppression("global binary Brier", exc)
            brier = np.nan
        f1 = metrics.f1_score(y_true, y_pred_eval, zero_division=0)
        ppv = metrics.precision_score(y_true, y_pred_eval, zero_division=0)
        macro_ppv = np.nan
    else:
        y_true_score, y_prob_score = _score_ready_arrays(parsed)
        if len(y_true_score) == 0:
            auroc, auprc, brier = np.nan, np.nan, np.nan
        else:
            auroc, auprc, brier = _compute_multiclass_ovr_metrics(y_true_score, y_prob_score, n_global_classes)
        f1 = metrics.f1_score(y_true, y_pred_eval, average='macro', zero_division=0)
        ppv = np.nan
        macro_ppv = metrics.precision_score(y_true, y_pred_eval, average='macro', zero_division=0)

    acc = metrics.accuracy_score(y_true, y_pred_eval)
    bal_acc = metrics.balanced_accuracy_score(y_true, y_pred_eval)
    mcc = metrics.matthews_corrcoef(y_true, y_pred_eval)

    col_sums = cm.sum(axis=0)
    row_sums = cm.sum(axis=1)
    diagonals = cm.diagonal()

    sens_per_class = np.divide(diagonals, row_sums, out=np.zeros_like(diagonals, dtype=float), where=row_sums != 0)
    total_sum = cm.sum()
    tn_per_class = total_sum - row_sums - col_sums + diagonals
    fp_per_class = col_sums - diagonals

    spec_denom = tn_per_class + fp_per_class
    spec_per_class = np.divide(tn_per_class, spec_denom, out=np.zeros_like(tn_per_class, dtype=float), where=spec_denom != 0)

    sens = np.nan_to_num(np.mean(sens_per_class), nan=0.0)
    spec = np.nan_to_num(np.mean(spec_per_class), nan=0.0)
    macro_sens = sens
    macro_spec = spec

    test_n = int(n_labeled)
    sens_pos = np.nan
    spec_neg = np.nan
    test_pos_n = np.nan
    test_neg_n = np.nan
    test_pos_rate = np.nan
    test_class_counts = ""
    auprc_note = ""
    if n_global_classes <= 2:
        tn, fp, fn, tp = cm.ravel()
        sens_pos = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec_neg = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
        test_pos_n = int(np.sum(y_true == 1))
        test_neg_n = int(np.sum(y_true == 0))
        test_pos_rate = float(test_pos_n / test_n) if test_n > 0 else 0.0
        auprc_note = "AUPRC depends on prevalence; compare with Test_Pos_Rate"
    else:
        npv = np.nan
        test_class_counts = "|".join([f"{i}:{int(np.sum(y_true == i))}" for i in range(n_global_classes)])

    results = {
        'AUROC': auroc,
        'AUPRC': auprc,
        'Accuracy': acc,
        'Balanced_Acc': bal_acc,
        'F1': f1,
        'MCC': mcc,
        'PPV': ppv,
        'NPV': npv,
        'Sensitivity': sens,
        'Specificity': spec,
        'Macro_Sensitivity': macro_sens,
        'Macro_Specificity': macro_spec,
        'Macro_PPV': macro_ppv,
        'Sensitivity_Pos': sens_pos,
        'Specificity_Neg': spec_neg,
        'Brier': brier,
        'Abstention_Rate': abstention_rate,
        'Coverage_Rate': coverage_rate,
        'Label_Missing_Rate': label_missing_rate,
        'Prob_Missing_Rate': prob_missing_rate,
        'Pred_Missing_Rate': pred_missing_rate,
        'Test_N': test_n,
        'Test_Pos_N': test_pos_n,
        'Test_Neg_N': test_neg_n,
        'Test_Pos_Rate': test_pos_rate,
        'Test_Class_Counts': test_class_counts,
        'AUPRC_Note': auprc_note
    }

    # Bootstrap CIs (AUROC, MCC, F1)
    # Prefer patient-level resampling to preserve within-patient correlation structure.
    rng = np.random.default_rng(42)
    n_resamples = BOOTSTRAP_RESAMPLES
    boot_scores = []
    use_patient_bootstrap = patient_ids is not None and len(np.unique(patient_ids)) >= 20
    if use_patient_bootstrap:
        unique_pid = np.unique(patient_ids)
        pid_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in unique_pid}
        results['Bootstrap_Unit'] = 'patient_cluster'
        for _ in range(n_resamples):
            sampled_pid = rng.choice(unique_pid, size=len(unique_pid), replace=True)
            sample_idx = np.concatenate([pid_to_idx[pid] for pid in sampled_pid]) if len(sampled_pid) > 0 else np.array([], dtype=int)
            if sample_idx.size == 0:
                boot_scores.append([np.nan, np.nan, np.nan])
                continue
            yt_b = y_true[sample_idx]
            yp_b = y_pred_eval[sample_idx]
            yprob_b = y_prob[sample_idx]
            try:
                if n_global_classes <= 2:
                    boot_auroc = _compute_auroc(yt_b, yprob_b, n_global_classes)
                else:
                    score_mask_b = score_valid_mask[sample_idx]
                    boot_auroc = _compute_auroc(yt_b[score_mask_b], yprob_b[score_mask_b], n_global_classes)
                if n_global_classes <= 2:
                    boot_f1 = metrics.f1_score(yt_b, yp_b, zero_division=0)
                else:
                    boot_f1 = metrics.f1_score(yt_b, yp_b, average='macro', zero_division=0)
                boot_mcc = metrics.matthews_corrcoef(yt_b, yp_b)
            except ValueError as exc:
                _log_metric_suppression("patient bootstrap metric sample", exc)
                boot_auroc, boot_mcc, boot_f1 = np.nan, np.nan, np.nan
            boot_scores.append([boot_auroc, boot_mcc, boot_f1])
    else:
        results['Bootstrap_Unit'] = 'row_stratified'
        class_indices = {c: np.where(y_true == c)[0] for c in np.unique(y_true)}
        for _ in range(n_resamples):
            sample_idx = []
            for _, idxs in class_indices.items():
                if len(idxs) == 0:
                    break
                sample_idx.append(rng.choice(idxs, size=len(idxs), replace=True))
            if not sample_idx:
                boot_scores.append([np.nan, np.nan, np.nan])
                continue
            sample_idx = np.concatenate(sample_idx)
            yt_b = y_true[sample_idx]
            yp_b = y_pred_eval[sample_idx]
            yprob_b = y_prob[sample_idx]
            try:
                if n_global_classes <= 2:
                    boot_auroc = _compute_auroc(yt_b, yprob_b, n_global_classes)
                else:
                    score_mask_b = score_valid_mask[sample_idx]
                    boot_auroc = _compute_auroc(yt_b[score_mask_b], yprob_b[score_mask_b], n_global_classes)
                if n_global_classes <= 2:
                    boot_f1 = metrics.f1_score(yt_b, yp_b, zero_division=0)
                else:
                    boot_f1 = metrics.f1_score(yt_b, yp_b, average='macro', zero_division=0)
                boot_mcc = metrics.matthews_corrcoef(yt_b, yp_b)
            except ValueError as exc:
                _log_metric_suppression("row bootstrap metric sample", exc)
                boot_auroc, boot_mcc, boot_f1 = np.nan, np.nan, np.nan
            boot_scores.append([boot_auroc, boot_mcc, boot_f1])

    if boot_scores:
        boot_arr = np.array(boot_scores)
        auroc_valid = np.isfinite(boot_arr[:, 0]).mean()
        mcc_valid = np.isfinite(boot_arr[:, 1]).mean()
        f1_valid = np.isfinite(boot_arr[:, 2]).mean()
        results['Bootstrap_Valid_Ratio_AUROC'] = auroc_valid
        results['Bootstrap_Valid_Ratio_MCC'] = mcc_valid
        results['Bootstrap_Valid_Ratio_F1'] = f1_valid
        if auroc_valid >= 0.90:
            results['AUROC_CI_Low'], results['AUROC_CI_High'] = np.nanpercentile(boot_arr[:, 0], [2.5, 97.5])
        else:
            logger.warning(f"AUROC bootstrap validity too low ({auroc_valid:.2f}); CI suppressed.")
            results['AUROC_CI_Low'], results['AUROC_CI_High'] = np.nan, np.nan
        if mcc_valid >= 0.90:
            results['MCC_CI_Low'], results['MCC_CI_High'] = np.nanpercentile(boot_arr[:, 1], [2.5, 97.5])
        else:
            logger.warning(f"MCC bootstrap validity too low ({mcc_valid:.2f}); CI suppressed.")
            results['MCC_CI_Low'], results['MCC_CI_High'] = np.nan, np.nan
        if f1_valid >= 0.90:
            results['F1_CI_Low'], results['F1_CI_High'] = np.nanpercentile(boot_arr[:, 2], [2.5, 97.5])
        else:
            logger.warning(f"F1 bootstrap validity too low ({f1_valid:.2f}); CI suppressed.")
            results['F1_CI_Low'], results['F1_CI_High'] = np.nan, np.nan
    else:
        results['AUROC_CI_Low'] = results['AUROC_CI_High'] = np.nan
        results['MCC_CI_Low'] = results['MCC_CI_High'] = np.nan
        results['F1_CI_Low'] = results['F1_CI_High'] = np.nan

    return results

def audit_clinical_subgroups(
    test_df: pl.DataFrame,
    pred_col: str = 'pred_MI',
    target_col: str = 'target_MI',
    prob_col: str = 'prob_MI'
) -> dict:
    """
    Sensitivity analysis for Anterior vs Inferior MI.
    Calculates sensitivity only among true positives for the active target to avoid
    penalizing correct negatives (e.g., Old MI while targeting Acute MI).
    Primary sensitivity is intention-to-treat: missing predictions count as
    missed positive calls.
    """
    logger.info("Auditing clinical subgroups...")
    if not _supports_binary_threshold_audits(target_col):
        logger.info(
            f"Skipping threshold-based clinical subgroup audit for multiclass target {target_col}."
        )
        return {
            'anterior_n': np.nan,
            'inferior_n': np.nan,
            'anterior_total_n': int(test_df.filter(pl.col("is_Anterior") == 1).height) if "is_Anterior" in test_df.columns else np.nan,
            'inferior_total_n': int(test_df.filter(pl.col("is_Inferior") == 1).height) if "is_Inferior" in test_df.columns else np.nan,
            'anterior_sens': np.nan,
            'anterior_sens_conditional': np.nan,
            'inferior_sens': np.nan,
            'inferior_sens_conditional': np.nan,
            'location_gap': np.nan,
            'anterior_pred_missing_rate': np.nan,
            'inferior_pred_missing_rate': np.nan,
            'anterior_auroc': np.nan,
            'inferior_auroc': np.nan,
            'location_gap_auroc': np.nan,
            'location_gap_auroc_abs': np.nan
        }
    pos_states = _positive_states_for_target(target_col, test_df)
    df_anterior_all = test_df.filter(pl.col("is_Anterior") == 1)
    df_inferior_all = test_df.filter(pl.col("is_Inferior") == 1)

    # Anterior Sensitivity
    df_anterior = test_df.filter((pl.col("is_Anterior") == 1) & (pl.col(target_col).is_in(pos_states)))
    n_anterior = df_anterior.height
    if n_anterior < MIN_SUBGROUP_SIZE:
        logger.warning(f"Anterior subgroup size ({n_anterior}) < {MIN_SUBGROUP_SIZE}. Metrics may be unreliable.")
    if n_anterior > 0:
        anterior_sens_conditional, anterior_pred_missing = _positive_pred_rate(df_anterior[pred_col], pos_states)
        anterior_sens, _ = _positive_pred_rate_itt(
            df_anterior[pred_col],
            pos_states,
            abstention_as_positive=False,
        )
    else:
        anterior_sens = np.nan
        anterior_sens_conditional = np.nan
        anterior_pred_missing = np.nan
        
    # Inferior Sensitivity
    df_inferior = test_df.filter((pl.col("is_Inferior") == 1) & (pl.col(target_col).is_in(pos_states)))
    n_inferior = df_inferior.height
    if n_inferior < MIN_SUBGROUP_SIZE:
        logger.warning(f"Inferior subgroup size ({n_inferior}) < {MIN_SUBGROUP_SIZE}. Metrics may be unreliable.")
    if n_inferior > 0:
        inferior_sens_conditional, inferior_pred_missing = _positive_pred_rate(df_inferior[pred_col], pos_states)
        inferior_sens, _ = _positive_pred_rate_itt(
            df_inferior[pred_col],
            pos_states,
            abstention_as_positive=False,
        )
    else:
        inferior_sens = np.nan
        inferior_sens_conditional = np.nan
        inferior_pred_missing = np.nan
        
    location_gap = (anterior_sens - inferior_sens) if (not np.isnan(anterior_sens) and not np.isnan(inferior_sens)) else np.nan

    # Threshold-agnostic subgroup AUROC
    def subgroup_auroc(sub_df: pl.DataFrame) -> float:
        parsed = _extract_scoring_arrays(sub_df, target_col=target_col, prob_col=prob_col, pred_col=None)
        if parsed is None:
            return np.nan
        y_true_score, y_prob_score = _score_ready_arrays(parsed)
        return _compute_auroc(y_true_score, y_prob_score, parsed["n_classes"])

    auc_anterior = subgroup_auroc(df_anterior_all) if df_anterior_all.height >= MIN_SUBGROUP_SIZE else np.nan
    auc_inferior = subgroup_auroc(df_inferior_all) if df_inferior_all.height >= MIN_SUBGROUP_SIZE else np.nan
    location_gap_auroc = (auc_anterior - auc_inferior) if (not np.isnan(auc_anterior) and not np.isnan(auc_inferior)) else np.nan
    
    return {
        'anterior_n': int(n_anterior),
        'inferior_n': int(n_inferior),
        'anterior_total_n': int(df_anterior_all.height),
        'inferior_total_n': int(df_inferior_all.height),
        'anterior_sens': anterior_sens,
        'anterior_sens_conditional': anterior_sens_conditional,
        'inferior_sens': inferior_sens,
        'inferior_sens_conditional': inferior_sens_conditional,
        'location_gap': location_gap,
        'anterior_pred_missing_rate': anterior_pred_missing,
        'inferior_pred_missing_rate': inferior_pred_missing,
        'anterior_auroc': auc_anterior,
        'inferior_auroc': auc_inferior,
        'location_gap_auroc': location_gap_auroc,
        'location_gap_auroc_abs': abs(location_gap_auroc) if np.isfinite(location_gap_auroc) else np.nan
    }

def audit_confounders(
    test_df: pl.DataFrame,
    pred_col: str = 'pred_MI',
    target_col: str = 'target_MI',
    prob_col: str = 'prob_MI'
) -> dict:
    """
    False Positive Rate for LBBB and LVH (when target_col == 0).
    Primary threshold metrics are intention-to-treat: abstentions on negatives
    count as harmful positive calls, and abstentions on positives count as
    missed detections.
    """
    logger.info("Auditing confounders...")
    if not _supports_binary_threshold_audits(target_col):
        logger.info(
            f"Skipping threshold-based confounder audit for multiclass target {target_col}."
        )
        return {
            'n_lbbb_neg': np.nan,
            'n_lbbb_pos': np.nan,
            'n_lvh_neg': np.nan,
            'n_lvh_pos': np.nan,
            'fpr_lbbb': np.nan,
            'fpr_lbbb_conditional': np.nan,
            'fpr_lvh': np.nan,
            'fpr_lvh_conditional': np.nan,
            'fnr_lbbb': np.nan,
            'fnr_lbbb_conditional': np.nan,
            'fnr_lvh': np.nan,
            'fnr_lvh_conditional': np.nan,
            'auroc_lbbb': np.nan,
            'auroc_lvh': np.nan,
            'mean_pos_score_lbbb_neg': np.nan,
            'mean_pos_score_lvh_neg': np.nan,
            'pred_missing_lbbb_neg': np.nan,
            'pred_missing_lbbb_pos': np.nan,
            'pred_missing_lvh_neg': np.nan,
            'pred_missing_lvh_pos': np.nan
        }
    pos_states = _positive_states_for_target(target_col, test_df)
    
    def mean_positive_score(df_sub: pl.DataFrame) -> float:
        parsed = _extract_scoring_arrays(df_sub, target_col=target_col, prob_col=prob_col, pred_col=None)
        if parsed is None:
            return np.nan
        _, y_prob = _score_ready_arrays(parsed)
        if len(y_prob) == 0:
            return np.nan
        n_classes = parsed["n_classes"]
        if n_classes <= 2:
            return float(np.mean(y_prob))
        valid_pos = [c for c in pos_states if 0 <= c < n_classes]
        if not valid_pos:
            return np.nan
        return float(np.mean(np.sum(y_prob[:, valid_pos], axis=1)))

    def subgroup_auroc(df_sub: pl.DataFrame) -> float:
        parsed = _extract_scoring_arrays(df_sub, target_col=target_col, prob_col=prob_col, pred_col=None)
        if parsed is None:
            return np.nan
        y_true_score, y_prob_score = _score_ready_arrays(parsed)
        return _compute_auroc(y_true_score, y_prob_score, parsed["n_classes"])

    negative_mask = (~pl.col(target_col).is_in(pos_states)) & pl.col(target_col).is_not_null()

    # LBBB FPR/FNR + score diagnostics
    df_lbbb = test_df.filter((pl.col("is_LBBB") == 1) & negative_mask)
    if df_lbbb.height > 0:
        fpr_lbbb_conditional, miss_lbbb_neg = _positive_pred_rate(df_lbbb[pred_col], pos_states)
        fpr_lbbb, _ = _positive_pred_rate_itt(
            df_lbbb[pred_col],
            pos_states,
            abstention_as_positive=True,
        )
        mean_pos_lbbb = mean_positive_score(df_lbbb)
    else:
        fpr_lbbb = np.nan
        fpr_lbbb_conditional = np.nan
        miss_lbbb_neg = np.nan
        mean_pos_lbbb = np.nan

    df_lbbb_pos = test_df.filter((pl.col("is_LBBB") == 1) & (pl.col(target_col).is_in(pos_states)))
    if df_lbbb_pos.height > 0:
        tpr_lbbb_conditional, miss_lbbb_pos = _positive_pred_rate(df_lbbb_pos[pred_col], pos_states)
        tpr_lbbb, _ = _positive_pred_rate_itt(
            df_lbbb_pos[pred_col],
            pos_states,
            abstention_as_positive=False,
        )
        fnr_lbbb = (1.0 - tpr_lbbb) if np.isfinite(tpr_lbbb) else np.nan
        fnr_lbbb_conditional = (1.0 - tpr_lbbb_conditional) if np.isfinite(tpr_lbbb_conditional) else np.nan
    else:
        fnr_lbbb = np.nan
        fnr_lbbb_conditional = np.nan
        miss_lbbb_pos = np.nan
    auroc_lbbb = subgroup_auroc(test_df.filter(pl.col("is_LBBB") == 1))

    # LVH FPR/FNR + score diagnostics
    df_lvh = test_df.filter((pl.col("is_LVH") == 1) & negative_mask)
    if df_lvh.height > 0:
        fpr_lvh_conditional, miss_lvh_neg = _positive_pred_rate(df_lvh[pred_col], pos_states)
        fpr_lvh, _ = _positive_pred_rate_itt(
            df_lvh[pred_col],
            pos_states,
            abstention_as_positive=True,
        )
        mean_pos_lvh = mean_positive_score(df_lvh)
    else:
        fpr_lvh = np.nan
        fpr_lvh_conditional = np.nan
        miss_lvh_neg = np.nan
        mean_pos_lvh = np.nan

    df_lvh_pos = test_df.filter((pl.col("is_LVH") == 1) & (pl.col(target_col).is_in(pos_states)))
    if df_lvh_pos.height > 0:
        tpr_lvh_conditional, miss_lvh_pos = _positive_pred_rate(df_lvh_pos[pred_col], pos_states)
        tpr_lvh, _ = _positive_pred_rate_itt(
            df_lvh_pos[pred_col],
            pos_states,
            abstention_as_positive=False,
        )
        fnr_lvh = (1.0 - tpr_lvh) if np.isfinite(tpr_lvh) else np.nan
        fnr_lvh_conditional = (1.0 - tpr_lvh_conditional) if np.isfinite(tpr_lvh_conditional) else np.nan
    else:
        fnr_lvh = np.nan
        fnr_lvh_conditional = np.nan
        miss_lvh_pos = np.nan
    auroc_lvh = subgroup_auroc(test_df.filter(pl.col("is_LVH") == 1))
        
    return {
        'n_lbbb_neg': int(df_lbbb.height),
        'n_lbbb_pos': int(df_lbbb_pos.height),
        'n_lvh_neg': int(df_lvh.height),
        'n_lvh_pos': int(df_lvh_pos.height),
        'fpr_lbbb': fpr_lbbb,
        'fpr_lbbb_conditional': fpr_lbbb_conditional,
        'fpr_lvh': fpr_lvh,
        'fpr_lvh_conditional': fpr_lvh_conditional,
        'fnr_lbbb': fnr_lbbb,
        'fnr_lbbb_conditional': fnr_lbbb_conditional,
        'fnr_lvh': fnr_lvh,
        'fnr_lvh_conditional': fnr_lvh_conditional,
        'auroc_lbbb': auroc_lbbb,
        'auroc_lvh': auroc_lvh,
        'mean_pos_score_lbbb_neg': mean_pos_lbbb,
        'mean_pos_score_lvh_neg': mean_pos_lvh,
        'pred_missing_lbbb_neg': miss_lbbb_neg,
        'pred_missing_lbbb_pos': miss_lbbb_pos,
        'pred_missing_lvh_neg': miss_lvh_neg,
        'pred_missing_lvh_pos': miss_lvh_pos
    }

def audit_fairness(
    test_df: pl.DataFrame,
    target_col: str = 'target_MI',
    prob_col: str = 'prob_MI',
    pred_col: str | None = None,
) -> dict:
    """
    Demographic Fairness Audit (Sex, Age).
    Logs both signed and absolute AUROC gaps to preserve bias directionality,
    plus subgroup probability missingness, hard-prediction missingness, and
    combined abstention gaps.
    """
    logger.info("Auditing fairness...")
    
    metrics_fair = {}
    
    # Helper
    def get_auroc(df_sub):
        if df_sub.height == 0:
            return np.nan
        parsed = _extract_scoring_arrays(df_sub, target_col=target_col, prob_col=prob_col, pred_col=None)
        if parsed is None:
            return np.nan
        y_true_score, y_prob_score = _score_ready_arrays(parsed)
        return _compute_auroc(y_true_score, y_prob_score, parsed["n_classes"])

    def get_missingness_rates(df_sub):
        if df_sub.height == 0:
            return {
                "prob_missing_rate": np.nan,
                "pred_missing_rate": np.nan,
                "abstention_rate": np.nan,
            }
        return _extract_missingness_rates(
            df_sub,
            target_col=target_col,
            prob_col=prob_col,
            pred_col=pred_col,
        )

    def gap(a: float, b: float) -> tuple[float, float]:
        if not np.isfinite(a) or not np.isfinite(b):
            return np.nan, np.nan
        raw = float(a - b)
        return raw, abs(raw)
        
    sex_unknown_expr = pl.col("sex").is_null() | (~pl.col("sex").is_in([0, 1]))
    age_unknown_expr = pl.col("age").is_null()
    n_sex_unknown = int(test_df.filter(sex_unknown_expr).height)
    n_age_unknown = int(test_df.filter(age_unknown_expr).height)
    if n_sex_unknown > 0:
        logger.warning(
            f"Fairness audit omitted {n_sex_unknown} rows with unknown/non-binary sex from sex subgroup metrics."
        )
    if n_age_unknown > 0:
        logger.warning(
            f"Fairness audit omitted {n_age_unknown} rows with unknown age from age subgroup metrics."
        )

    # Sex
    df_m = test_df.filter(pl.col("sex") == 0)
    df_f = test_df.filter(pl.col("sex") == 1)
    
    auc_m = get_auroc(df_m)
    auc_f = get_auroc(df_f)
    miss_m = get_missingness_rates(df_m)
    miss_f = get_missingness_rates(df_f)
    metrics_fair['auroc_male'] = auc_m
    metrics_fair['auroc_female'] = auc_f
    metrics_fair['n_male'] = int(df_m.height)
    metrics_fair['n_female'] = int(df_f.height)
    metrics_fair['n_sex_unknown'] = int(n_sex_unknown)
    metrics_fair['prob_missing_male'] = miss_m["prob_missing_rate"]
    metrics_fair['prob_missing_female'] = miss_f["prob_missing_rate"]
    metrics_fair['pred_missing_male'] = miss_m["pred_missing_rate"]
    metrics_fair['pred_missing_female'] = miss_f["pred_missing_rate"]
    metrics_fair['abstention_male'] = miss_m["abstention_rate"]
    metrics_fair['abstention_female'] = miss_f["abstention_rate"]
    (
        metrics_fair['prob_missing_gap_sex_raw'],
        metrics_fair['prob_missing_gap_sex_abs'],
    ) = gap(miss_m["prob_missing_rate"], miss_f["prob_missing_rate"])
    (
        metrics_fair['pred_missing_gap_sex_raw'],
        metrics_fair['pred_missing_gap_sex_abs'],
    ) = gap(miss_m["pred_missing_rate"], miss_f["pred_missing_rate"])
    (
        metrics_fair['abstention_gap_sex_raw'],
        metrics_fair['abstention_gap_sex_abs'],
    ) = gap(miss_m["abstention_rate"], miss_f["abstention_rate"])
    if (not np.isnan(auc_m) and not np.isnan(auc_f)):
        metrics_fair['sex_gap_raw'] = auc_m - auc_f
        metrics_fair['sex_gap_abs'] = abs(metrics_fair['sex_gap_raw'])
    else:
        metrics_fair['sex_gap_raw'] = np.nan
        metrics_fair['sex_gap_abs'] = np.nan
    
    # Age
    # Young < 60, Old >= 60
    df_young = test_df.filter(pl.col("age") < 60)
    df_old = test_df.filter(pl.col("age") >= 60)
    
    auc_y = get_auroc(df_young)
    auc_o = get_auroc(df_old)
    miss_y = get_missingness_rates(df_young)
    miss_o = get_missingness_rates(df_old)
    metrics_fair['auroc_young'] = auc_y
    metrics_fair['auroc_old'] = auc_o
    metrics_fair['n_young'] = int(df_young.height)
    metrics_fair['n_old'] = int(df_old.height)
    metrics_fair['n_age_unknown'] = int(n_age_unknown)
    metrics_fair['prob_missing_young'] = miss_y["prob_missing_rate"]
    metrics_fair['prob_missing_old'] = miss_o["prob_missing_rate"]
    metrics_fair['pred_missing_young'] = miss_y["pred_missing_rate"]
    metrics_fair['pred_missing_old'] = miss_o["pred_missing_rate"]
    metrics_fair['abstention_young'] = miss_y["abstention_rate"]
    metrics_fair['abstention_old'] = miss_o["abstention_rate"]
    (
        metrics_fair['prob_missing_gap_age_raw'],
        metrics_fair['prob_missing_gap_age_abs'],
    ) = gap(miss_y["prob_missing_rate"], miss_o["prob_missing_rate"])
    (
        metrics_fair['pred_missing_gap_age_raw'],
        metrics_fair['pred_missing_gap_age_abs'],
    ) = gap(miss_y["pred_missing_rate"], miss_o["pred_missing_rate"])
    (
        metrics_fair['abstention_gap_age_raw'],
        metrics_fair['abstention_gap_age_abs'],
    ) = gap(miss_y["abstention_rate"], miss_o["abstention_rate"])
    if (not np.isnan(auc_y) and not np.isnan(auc_o)):
        metrics_fair['age_gap_raw'] = auc_y - auc_o
        metrics_fair['age_gap_abs'] = abs(metrics_fair['age_gap_raw'])
    else:
        metrics_fair['age_gap_raw'] = np.nan
        metrics_fair['age_gap_abs'] = np.nan
    
    # Intersectional Fairness Warnings
    n_young_m = df_young.filter(pl.col("sex") == 0).height
    n_young_f = df_young.filter(pl.col("sex") == 1).height
    n_old_m = df_old.filter(pl.col("sex") == 0).height
    n_old_f = df_old.filter(pl.col("sex") == 1).height
    metrics_fair['n_young_male'] = int(n_young_m)
    metrics_fair['n_young_female'] = int(n_young_f)
    metrics_fair['n_old_male'] = int(n_old_m)
    metrics_fair['n_old_female'] = int(n_old_f)
    
    if n_young_m < MIN_SUBGROUP_SIZE:
        logger.warning(f"Young Males size ({n_young_m}) < {MIN_SUBGROUP_SIZE}. AUROC may be unreliable.")
    if n_young_f < MIN_SUBGROUP_SIZE:
        logger.warning(f"Young Females size ({n_young_f}) < {MIN_SUBGROUP_SIZE}. AUROC may be unreliable.")
    if n_old_m < MIN_SUBGROUP_SIZE:
        logger.warning(f"Old Males size ({n_old_m}) < {MIN_SUBGROUP_SIZE}. AUROC may be unreliable.")
    if n_old_f < MIN_SUBGROUP_SIZE:
        logger.warning(f"Old Females size ({n_old_f}) < {MIN_SUBGROUP_SIZE}. AUROC may be unreliable.")
    return metrics_fair


def audit_sex_fpr_gap(
    test_df: pl.DataFrame,
    target_col: str = "target_MI",
    pred_col: str = "pred_MI"
) -> dict:
    """
    Threshold-level fairness audit for false-positive-rate gaps by sex.
    Returns both conditional FPR and intention-to-treat FPR where abstentions
    on negatives count as failures.
    """
    if not _supports_binary_threshold_audits(target_col):
        return {
            "sex_fpr_gap": np.nan,
            "sex_fpr_gap_conditional": np.nan,
            "fpr_male": np.nan,
            "fpr_female": np.nan,
            "fpr_male_conditional": np.nan,
            "fpr_female_conditional": np.nan,
            "fpr_pred_missing_male": np.nan,
            "fpr_pred_missing_female": np.nan,
            "fpr_n_sex_unknown": np.nan,
        }
    pos_states = _positive_states_for_target(target_col, test_df)

    # Restrict to condition negatives under the active target definition.
    df_neg = test_df.filter((~pl.col(target_col).is_in(pos_states)) & pl.col(target_col).is_not_null())
    if df_neg.height == 0:
        return {
            "sex_fpr_gap": np.nan,
            "sex_fpr_gap_conditional": np.nan,
            "fpr_male": np.nan,
            "fpr_female": np.nan,
            "fpr_male_conditional": np.nan,
            "fpr_female_conditional": np.nan,
            "fpr_pred_missing_male": np.nan,
            "fpr_pred_missing_female": np.nan,
            "fpr_n_sex_unknown": 0,
        }

    sex_unknown_expr = pl.col("sex").is_null() | (~pl.col("sex").is_in([0, 1]))
    fpr_n_sex_unknown = int(df_neg.filter(sex_unknown_expr).height)
    if fpr_n_sex_unknown > 0:
        logger.warning(
            f"Sex FPR audit omitted {fpr_n_sex_unknown} condition-negative rows with unknown/non-binary sex."
        )

    def get_fpr(sub: pl.DataFrame) -> tuple[float, float, float]:
        if sub.height == 0:
            return np.nan, np.nan, np.nan
        pred = _to_numeric_vector(sub[pred_col])
        valid = np.isfinite(pred)
        n = len(pred)
        miss_rate = 1.0 - (valid.mean() if n > 0 else 0.0)
        if valid.sum() == 0:
            return np.nan, np.nan, float(miss_rate)
        fp_valid = np.isin(pred[valid].astype(int), np.array(pos_states, dtype=int))
        fpr_cond = fp_valid.mean()
        fpr_itt = (fp_valid.sum() + (~valid).sum()) / n
        return float(fpr_cond), float(fpr_itt), float(miss_rate)

    fpr_m_cond, fpr_m_itt, miss_m = get_fpr(df_neg.filter(pl.col("sex") == 0))
    fpr_f_cond, fpr_f_itt, miss_f = get_fpr(df_neg.filter(pl.col("sex") == 1))

    gap_cond = (fpr_m_cond - fpr_f_cond) if (not np.isnan(fpr_m_cond) and not np.isnan(fpr_f_cond)) else np.nan
    gap_itt = (fpr_m_itt - fpr_f_itt) if (not np.isnan(fpr_m_itt) and not np.isnan(fpr_f_itt)) else np.nan

    return {
        "sex_fpr_gap": gap_itt,
        "sex_fpr_gap_conditional": gap_cond,
        "fpr_male": fpr_m_itt,
        "fpr_female": fpr_f_itt,
        "fpr_male_conditional": fpr_m_cond,
        "fpr_female_conditional": fpr_f_cond,
        "fpr_pred_missing_male": miss_m,
        "fpr_pred_missing_female": miss_f,
        "fpr_n_sex_unknown": int(fpr_n_sex_unknown),
    }


def audit_omi_false_positives_for_acute(test_df: pl.DataFrame, pred_col: str = 'pred_MI', target_col: str = 'acute_stage_MI') -> dict:
    """
    Legacy-named audit kept for artifact compatibility. It is applicable only
    to the optional stage-derived acute target, not to SCP anatomy targets.
    """
    not_applicable = {
        'omi_fpr_on_acute_target': np.nan,
        'omi_fpr_on_acute_target_conditional': np.nan,
        'omi_fpr_n': np.nan,
        'omi_pred_missing_rate': np.nan,
    }
    if target_col != "acute_stage_MI":
        return not_applicable
    if "old_stage_MI" not in test_df.columns or target_col not in test_df.columns:
        return not_applicable

    pos_states = [1]
    neg_filter = (pl.col("old_stage_MI") == 1) & (pl.col(target_col) == 0)
    df_old_only = test_df.filter(neg_filter)
    n = df_old_only.height
    if n == 0:
        return {**not_applicable, 'omi_fpr_n': 0}

    fpr_conditional, miss_rate = _positive_pred_rate(df_old_only[pred_col], pos_states)
    fpr_itt, _ = _positive_pred_rate_itt(
        df_old_only[pred_col],
        pos_states,
        abstention_as_positive=True,
    )
    return {
        'omi_fpr_on_acute_target': fpr_itt,
        'omi_fpr_on_acute_target_conditional': fpr_conditional,
        'omi_fpr_n': n,
        'omi_pred_missing_rate': miss_rate,
    }

def audit_device_bias(test_df: pl.DataFrame, target_col: str = 'target_MI', pred_col: str = 'pred_MI', prob_col: str = 'prob_MI') -> dict:
    """
    Device bias quantified via AUROC and sensitivity while preserving
    abstentions. Per-device discrimination is only scored when a device has
    enough evaluated samples to make spread estimates meaningful.
    """
    logger.info("Auditing device bias...")
    
    if "device" not in test_df.columns:
        return {}
        
    devices = test_df["device"].unique().to_list()
    results = {}
    pos_states = _positive_states_for_target(target_col, test_df)
    
    for dev in devices:
        if dev is None: 
            continue
        
        sub = test_df.filter(pl.col("device") == dev)
        n = sub.height
        if n == 0:
            continue

        parsed = _extract_scoring_arrays(sub, target_col=target_col, prob_col=prob_col, pred_col=pred_col)
        if parsed is None:
            continue
        y_true = parsed["y_true"]
        y_prob = parsed["y_prob"]
        y_pred = parsed["y_pred"]
        n_classes = parsed["n_classes"]
        prob_missing_rate = float(parsed["prob_missing"].mean()) if len(y_true) > 0 else np.nan
        pred_missing_rate = float(parsed["pred_missing"].mean()) if len(y_true) > 0 else np.nan
        coverage_rate = 1.0 - float((parsed["prob_missing"] | parsed["pred_missing"]).mean()) if len(y_true) > 0 else np.nan
        y_pred_eval = _apply_abstention_penalty(
            y_true,
            y_pred,
            parsed["pred_missing"],
            n_classes,
            y_prob=y_prob if n_classes > 2 else None,
            prob_missing=parsed["prob_missing"] if n_classes > 2 else None,
        )

        unique_classes = np.unique(y_true)
        if len(y_true) < MIN_DEVICE_AUDIT_SIZE:
            auroc = np.nan
            coverage_note = "insufficient_n"
        elif len(unique_classes) < 2:
            auroc = np.nan
            coverage_note = "insufficient_class_coverage"
        else:
            coverage_note = "ok"
            y_true_score, y_prob_score = _score_ready_arrays(parsed)
            auroc = _compute_auroc(y_true_score, y_prob_score, n_classes)

        if n_classes <= 2:
            sens = np.nan
            try:
                cm = metrics.confusion_matrix(y_true, y_pred_eval, labels=[0, 1])
                tp = cm[1, 1]
                fn = cm[1, 0]
                sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            except ValueError as exc:
                _log_metric_suppression(f"device sensitivity device={dev}", exc)
        else:
            cm = metrics.confusion_matrix(y_true, y_pred_eval, labels=np.arange(n_classes))
            row_sums = cm.sum(axis=1)
            diagonals = cm.diagonal()
            per_class_recall = np.divide(diagonals, row_sums, out=np.full_like(diagonals, np.nan, dtype=float), where=row_sums != 0)
            sens = float(np.nanmean(per_class_recall)) if np.any(np.isfinite(per_class_recall)) else np.nan

        valid_pos_states = np.array([state for state in pos_states if 0 <= state < n_classes], dtype=int)
        prevalence = (
            float(np.mean(np.isin(y_true, valid_pos_states)))
            if valid_pos_states.size > 0 else np.nan
        )

        results[str(dev)] = {
            'n': int(len(y_true)),
            'auroc': auroc,
            'sensitivity': sens,
            'prevalence': prevalence,
            'coverage': coverage_note,
            'coverage_rate': coverage_rate,
            'prob_missing_rate': prob_missing_rate,
            'pred_missing_rate': pred_missing_rate
        }
        
    return results

if __name__ == "__main__":
    # Mock Verification
    try:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        logger.info("--- Pipeline Auditor Verification ---")
        
        # Create a mock DataFrame
        N = 500
        rng = np.random.default_rng(42)
        
        data = {
            'target_MI': rng.integers(0, 2, N),
            'prob_MI': rng.random(N),
            'is_Anterior': rng.integers(0, 2, N),
            'is_Inferior': rng.integers(0, 2, N),
            'is_LBBB': rng.integers(0, 2, N),
            'is_LVH': rng.integers(0, 2, N),
            'is_NORM': rng.integers(0, 2, N),
            'age': rng.uniform(20, 90, N),
            'sex': rng.integers(0, 2, N),
            'device': rng.choice(['device_A', 'device_B', 'device_C'], N),
            'scp_codes': [""] * N # Dummy
        }
        
        df_mock = pl.DataFrame(data)
        # Add predictions based on thresholds
        df_mock = df_mock.with_columns(
            (pl.col("prob_MI") > 0.5).cast(pl.Int64).alias("pred_MI")
        )
        
        # 1. Global
        g_mets = calculate_global_metrics(df_mock)
        logger.info(f"Global AUROC: {g_mets['AUROC']:.4f} [{g_mets['AUROC_CI_Low']:.4f}, {g_mets['AUROC_CI_High']:.4f}]")
        logger.info(f"Global MCC: {g_mets['MCC']:.4f}")
        
        # 2. Clinical
        c_mets = audit_clinical_subgroups(df_mock)
        logger.info(f"Anterior Sens: {c_mets['anterior_sens']:.4f}, Inferior Sens: {c_mets['inferior_sens']:.4f}")
        
        # 3. Confounders
        cf_mets = audit_confounders(df_mock)
        logger.info(f"LBBB FPR: {cf_mets['fpr_lbbb']:.4f}, LVH FPR: {cf_mets['fpr_lvh']:.4f}")
        
        # 4. Fairness
        f_mets = audit_fairness(df_mock)
        logger.info(f"Sex Gap (Signed/Abs): {f_mets['sex_gap_raw']:.4f} / {f_mets['sex_gap_abs']:.4f}")
        logger.info(f"Age Gap (Signed/Abs): {f_mets['age_gap_raw']:.4f} / {f_mets['age_gap_abs']:.4f}")

        sex_fpr = audit_sex_fpr_gap(df_mock)
        logger.info(f"Sex FPR Gap (ITT): {sex_fpr['sex_fpr_gap']:.4f}")
        
        # 5. Device
        d_mets = audit_device_bias(df_mock)
        logger.info(f"Device metrics computed for: {list(d_mets.keys())}")
        
        logger.info("\nPipeline Auditor Verification Passed!")
        
    except Exception as e:
        logger.exception(f"Pipeline Auditor Verification FAILED: {e}")
        sys.exit(1)
