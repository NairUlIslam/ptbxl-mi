import logging
import warnings

import numpy as np
import polars as pl
from sklearn import metrics as sk_metrics
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

MIN_DEVICE_TRAIN_SAMPLES = 100
EPS_STD = 1e-8
MIN_CAL_SAMPLES = 40
MIN_ISOTONIC_SAMPLES = 300
TARGET_SENSITIVITY_FLOOR = {
    "target_MI": 0.90,
    "anatomic_MI": 0.90,
    "injury_pattern_MI": 0.85,
    "anterior_septal_MI": 0.85,
    "inferior_MI": 0.85,
    "lateral_MI": 0.85,
    "posterior_inferoposterior_MI": 0.85,
}


def _stratified_half_split(
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    cal_idx = []
    thr_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if idx.size < 4:
            return None, None
        idx = rng.permutation(idx)
        cut = idx.size // 2
        if cut == 0 or cut == idx.size:
            return None, None
        cal_idx.append(idx[:cut])
        thr_idx.append(idx[cut:])
    if not cal_idx or not thr_idx:
        return None, None
    return np.concatenate(cal_idx), np.concatenate(thr_idx)


def _fit_platt(prob: np.ndarray, y: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(random_state=42, solver="lbfgs")
    clf.fit(prob.reshape(-1, 1), y)
    return clf


def calibrate_binary_probabilities(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    prob_target: np.ndarray,
):
    """
    Leakage-safe binary calibration with OOF validation probabilities when possible.
    """
    y_val = np.asarray(y_val)
    prob_val = np.asarray(prob_val, dtype=float)
    prob_target = np.asarray(prob_target, dtype=float)

    valid_val = np.isfinite(y_val) & np.isfinite(prob_val)
    yv = y_val[valid_val].astype(int)
    pv = prob_val[valid_val]

    def identity_map(x):
        return np.asarray(x, dtype=float)

    out = {
        "prob_target_cal": prob_target.copy(),
        "y_val": yv,
        "val_raw": pv,
        "val_cal_oof": np.full_like(pv, np.nan, dtype=float),
        "method": "none",
        "can_tune_threshold": False,
        "map_fn": identity_map,
    }

    if len(yv) >= 20 and np.unique(yv).size >= 2:
        out["can_tune_threshold"] = True

    if valid_val.sum() < MIN_CAL_SAMPLES:
        out["method"] = "none_insufficient_validation_samples"
        return out

    if np.unique(yv).size < 2:
        out["method"] = "none_single_class_validation"
        out["can_tune_threshold"] = False
        return out

    rng = np.random.default_rng(42)
    idx_a, idx_b = _stratified_half_split(yv, rng)
    if idx_a is None or idx_b is None:
        out["method"] = "none_split_failed"
        return out

    cls_counts = np.bincount(yv, minlength=2)
    use_isotonic = (len(yv) >= MIN_ISOTONIC_SAMPLES) and (cls_counts.min() >= 25)
    if use_isotonic:
        cal_a = IsotonicRegression(out_of_bounds="clip")
        cal_b = IsotonicRegression(out_of_bounds="clip")
        cal_a.fit(pv[idx_a], yv[idx_a])
        cal_b.fit(pv[idx_b], yv[idx_b])
        oof_probs = np.empty_like(pv, dtype=float)
        oof_probs[idx_a] = cal_b.predict(pv[idx_a])
        oof_probs[idx_b] = cal_a.predict(pv[idx_b])
        cal_final = IsotonicRegression(out_of_bounds="clip")
        cal_final.fit(pv, yv)
        cal_target = np.full_like(prob_target, np.nan, dtype=float)
        tgt_mask = np.isfinite(prob_target)
        cal_target[tgt_mask] = cal_final.predict(prob_target[tgt_mask])
        out.update(
            {
                "prob_target_cal": cal_target,
                "val_cal_oof": oof_probs,
                "method": "isotonic_oof",
                "map_fn": lambda x: cal_final.predict(np.asarray(x)),
            }
        )
        return out

    cal_a = _fit_platt(pv[idx_a], yv[idx_a])
    cal_b = _fit_platt(pv[idx_b], yv[idx_b])
    oof_probs = np.empty_like(pv, dtype=float)
    oof_probs[idx_a] = cal_b.predict_proba(pv[idx_a].reshape(-1, 1))[:, 1]
    oof_probs[idx_b] = cal_a.predict_proba(pv[idx_b].reshape(-1, 1))[:, 1]
    cal_final = _fit_platt(pv, yv)
    cal_target = np.full_like(prob_target, np.nan, dtype=float)
    tgt_mask = np.isfinite(prob_target)
    cal_target[tgt_mask] = cal_final.predict_proba(prob_target[tgt_mask].reshape(-1, 1))[:, 1]
    out.update(
        {
            "prob_target_cal": cal_target,
            "val_cal_oof": oof_probs,
            "method": "platt_oof",
            "map_fn": lambda x: cal_final.predict_proba(np.asarray(x).reshape(-1, 1))[:, 1],
        }
    )
    return out


def select_binary_threshold(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    target_col: str = "target_MI",
) -> dict[str, float | str]:
    """
    Select the highest-specificity threshold that satisfies the target sensitivity floor.
    """
    y_val = np.asarray(y_val)
    prob_val = np.asarray(prob_val, dtype=float)
    valid = np.isfinite(y_val) & np.isfinite(prob_val)
    if valid.sum() < 20:
        return {"threshold": 0.5, "status": "insufficient_validation_samples"}
    yv = y_val[valid].astype(int)
    pv = prob_val[valid]
    if np.unique(yv).size < 2:
        return {"threshold": 0.5, "status": "single_class_validation"}

    sens_floor = TARGET_SENSITIVITY_FLOOR.get(target_col, 0.90)
    q_grid = np.linspace(0.01, 0.99, 199)
    thresholds = np.unique(np.clip(np.quantile(pv, q_grid), 0.0, 1.0))
    thresholds = np.unique(np.r_[thresholds, 0.5])
    best_threshold = 0.5
    best_spec = -np.inf
    best_mcc = -np.inf
    best_sens = -np.inf
    found_floor = False
    evaluated_any = False
    for t in thresholds:
        preds = (pv >= t).astype(int)
        if len(np.unique(preds)) < 2:
            continue
        evaluated_any = True
        tp = int(np.sum((preds == 1) & (yv == 1)))
        fn = int(np.sum((preds == 0) & (yv == 1)))
        tn = int(np.sum((preds == 0) & (yv == 0)))
        fp = int(np.sum((preds == 1) & (yv == 0)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        if not np.isfinite(sens) or not np.isfinite(spec):
            continue
        mcc = sk_metrics.matthews_corrcoef(yv, preds)
        if not np.isfinite(mcc):
            mcc = -1.0
        if sens >= sens_floor:
            found_floor = True
            if (spec > best_spec) or (np.isclose(spec, best_spec) and mcc > best_mcc):
                best_spec = spec
                best_mcc = mcc
                best_threshold = float(t)
        elif not found_floor:
            if (sens > best_sens) or (np.isclose(sens, best_sens) and spec > best_spec):
                best_sens = sens
                best_spec = spec
                best_mcc = mcc
                best_threshold = float(t)
    if found_floor:
        status = "sensitivity_floor_met"
    elif evaluated_any:
        status = "fallback_max_sensitivity"
    else:
        status = "no_candidate_thresholds"
    return {"threshold": float(best_threshold), "status": status}


def finalize_binary_decisions(
    y_val: np.ndarray,
    val_prob_matrix: np.ndarray,
    target_prob_matrix: np.ndarray,
    target_col: str = "target_MI",
) -> dict:
    """
    Shared binary post-processing for held-out evaluation.

    Uses the validation split for leakage-safe calibration and operating-point
    selection, then applies the resulting mapping to the target split.
    """
    val_prob_matrix = np.asarray(val_prob_matrix, dtype=float)
    target_prob_matrix = np.asarray(target_prob_matrix, dtype=float)
    if (
        val_prob_matrix.ndim != 2
        or target_prob_matrix.ndim != 2
        or val_prob_matrix.shape[1] != 2
        or target_prob_matrix.shape[1] != 2
    ):
        raise ValueError(
            "Binary post-processing expects predict_proba outputs with exactly two columns; "
            f"got val={getattr(val_prob_matrix, 'shape', None)}, "
            f"target={getattr(target_prob_matrix, 'shape', None)}."
        )

    raw_val_probs = val_prob_matrix[:, 1]
    raw_target_probs = target_prob_matrix[:, 1]
    cal_out = calibrate_binary_probabilities(
        y_val,
        raw_val_probs,
        raw_target_probs,
    )
    calibrated_target_probs = cal_out["prob_target_cal"]
    threshold_y = cal_out["y_val"]
    threshold_probs_raw = cal_out["val_raw"]
    threshold_probs_cal = cal_out["val_cal_oof"]
    calibration_method = cal_out["method"]
    tune_threshold = cal_out["can_tune_threshold"]
    map_fn = cal_out["map_fn"]

    threshold_out = (
        select_binary_threshold(threshold_y, threshold_probs_raw, target_col=target_col)
        if tune_threshold else {"threshold": 0.5, "status": "threshold_tuning_not_applicable"}
    )
    raw_threshold = float(threshold_out["threshold"])
    decision_threshold_status = str(threshold_out["status"])
    decision_threshold_raw = float(raw_threshold) if np.isfinite(raw_threshold) else np.nan
    if np.isfinite(raw_threshold):
        mapped = map_fn(np.asarray([raw_threshold], dtype=float))
        mapped_arr = np.asarray(mapped, dtype=float).reshape(-1)
        if mapped_arr.size > 0 and np.isfinite(mapped_arr[0]):
            decision_threshold = float(mapped_arr[0])
        else:
            decision_threshold = float(raw_threshold)
    else:
        decision_threshold = 0.5

    preds = np.where(
        np.isfinite(calibrated_target_probs),
        (calibrated_target_probs >= decision_threshold).astype(float),
        np.nan,
    )
    return {
        "prob_target_cal": calibrated_target_probs,
        "pred_target": preds,
        "threshold_y": threshold_y,
        "threshold_probs_raw": threshold_probs_raw,
        "threshold_probs_cal": threshold_probs_cal,
        "calibration_method": calibration_method,
        "decision_threshold": float(decision_threshold),
        "decision_threshold_raw": decision_threshold_raw,
        "decision_threshold_status": decision_threshold_status,
    }


def _nanmean_no_warn(arr: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        return np.nanmean(arr, axis=0)


def _nanstd_no_warn(arr: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice.", category=RuntimeWarning)
        return np.nanstd(arr, axis=0)


def fit_device_harmonizer(
    train_df: pl.DataFrame,
    features: list[str],
    min_device_n: int = MIN_DEVICE_TRAIN_SAMPLES,
):
    if "device" not in train_df.columns:
        return None

    feature_df = train_df.select(features)
    numeric_features = [
        feat
        for feat, dtype in zip(features, feature_df.dtypes)
        if dtype.is_numeric() or dtype == pl.Boolean
    ]
    passthrough_features = [feat for feat in features if feat not in numeric_features]
    numeric_index = {feat: i for i, feat in enumerate(numeric_features)}

    if not numeric_features:
        logger.warning("Device harmonization skipped: feature set has no numeric columns.")
        return None
    if passthrough_features:
        logger.info(
            f"Device harmonization: harmonizing {len(numeric_features)} numeric features "
            f"and passing through {len(passthrough_features)} non-numeric features unchanged."
        )

    X_train = feature_df.select(numeric_features).to_numpy().astype(float, copy=False)
    dev_train = (
        train_df["device"]
        .cast(pl.Utf8, strict=False)
        .fill_null("__UNK__")
        .to_numpy()
        .astype(str)
    )

    # Keep device harmonization label-blind so preprocessing stays independent
    # of the task definition used later for training and evaluation.
    healthy_basis = "all_train_unsupervised"
    ref_X = X_train
    ref_dev = dev_train

    mu_global = _nanmean_no_warn(ref_X)
    sd_global = _nanstd_no_warn(ref_X)
    mu_global = np.where(np.isfinite(mu_global), mu_global, 0.0)
    sd_global_safe = np.where(np.isfinite(sd_global) & (sd_global > EPS_STD), sd_global, 1.0)

    dev_counts: dict[str, int] = {}
    mu_by_dev: dict[str, np.ndarray] = {}
    sd_by_dev: dict[str, np.ndarray] = {}
    for d in np.unique(ref_dev):
        idx = ref_dev == d
        dev_counts[str(d)] = int(np.sum(idx))
        if dev_counts[str(d)] < min_device_n:
            continue
        dev_X = ref_X[idx]
        mu = _nanmean_no_warn(dev_X)
        sd = _nanstd_no_warn(dev_X)
        mu = np.where(np.isfinite(mu), mu, mu_global)
        sd = np.where(np.isfinite(sd) & (sd > EPS_STD), sd, sd_global_safe)
        mu_by_dev[str(d)] = mu
        sd_by_dev[str(d)] = sd

    low_volume_devices = [d for d, n in dev_counts.items() if n < min_device_n]
    if low_volume_devices:
        logger.info(
            f"Device harmonization fallback: {len(low_volume_devices)} low-volume devices "
            f"(<{min_device_n} healthy-reference records) use global stats."
        )

    metadata = {
        "basis": healthy_basis,
        "min_device_n": int(min_device_n),
        "features": list(numeric_features),
        "all_features": list(features),
        "passthrough_features": list(passthrough_features),
        "global_mu": {f: float(mu_global[i]) for i, f in enumerate(numeric_features)},
        "global_sd": {f: float(sd_global_safe[i]) for i, f in enumerate(numeric_features)},
        "device_counts": dev_counts,
        "device_mu": {
            d: {f: float(mu_by_dev[d][i]) for i, f in enumerate(numeric_features)}
            for d in mu_by_dev.keys()
        },
        "device_sd": {
            d: {f: float(sd_by_dev[d][i]) for i, f in enumerate(numeric_features)}
            for d in sd_by_dev.keys()
        },
    }

    def transform(split_df: pl.DataFrame):
        out_df = split_df.select(features).to_pandas()
        X = split_df.select(numeric_features).to_numpy().astype(float, copy=True)
        dev = (
            split_df["device"]
            .cast(pl.Utf8, strict=False)
            .fill_null("__UNK__")
            .to_numpy()
            .astype(str)
        )
        for d in np.unique(dev):
            idx = dev == d
            use_dev_stats = d in mu_by_dev
            mu = mu_by_dev[d] if use_dev_stats else mu_global
            sd = sd_by_dev[d] if use_dev_stats else sd_global_safe
            X[idx] = (X[idx] - mu) / sd
        X[~np.isfinite(X)] = np.nan
        out_df.loc[:, numeric_features] = X
        return out_df

    def threshold_map(raw_threshold: float, device: str | None = None, feature: str | None = None) -> float:
        if feature is None:
            return float(raw_threshold)
        if feature not in numeric_index:
            raise ValueError(f"Feature '{feature}' is not a numerically harmonized feature.")
        i = numeric_index[feature]
        d = "__UNK__" if device is None else str(device)
        use_dev_stats = d in mu_by_dev
        mu = mu_by_dev[d][i] if use_dev_stats else mu_global[i]
        sd = sd_by_dev[d][i] if use_dev_stats else sd_global_safe[i]
        if (not np.isfinite(mu)) or (not np.isfinite(sd)) or (sd <= EPS_STD):
            mu = mu_global[i]
            sd = sd_global_safe[i]
        return float(mu + raw_threshold * sd)

    return transform, metadata, threshold_map


def harmonize_feature_matrices(
    train_split: pl.DataFrame,
    other_split: pl.DataFrame,
    features: list[str],
    min_device_n: int = MIN_DEVICE_TRAIN_SAMPLES,
) -> tuple[object, object, dict | None]:
    harmonizer = fit_device_harmonizer(train_split, features, min_device_n=min_device_n)
    if harmonizer is None:
        return train_split.select(features).to_pandas(), other_split.select(features).to_pandas(), None
    transform, metadata, _ = harmonizer
    return transform(train_split), transform(other_split), metadata


def build_harmonized_selection_frame(
    train_df: pl.DataFrame,
    candidate_feature_cols: list[str],
    min_device_n: int = MIN_DEVICE_TRAIN_SAMPLES,
) -> tuple[pl.DataFrame, dict | None]:
    """
    Return a train-only dataframe whose candidate numeric features are device
    harmonized before feature selection. This keeps correlation pruning and
    target-ranking aligned with the representation used later for training.
    """
    if len(candidate_feature_cols) == 0:
        return train_df.clone(), None

    harmonizer = fit_device_harmonizer(
        train_df,
        candidate_feature_cols,
        min_device_n=min_device_n,
    )
    if harmonizer is None:
        return train_df.clone(), None

    transform, metadata, _ = harmonizer
    transformed = pl.from_pandas(transform(train_df))
    numeric_features = [
        col for col in metadata.get("features", [])
        if col in transformed.columns and col in train_df.columns
    ]
    if not numeric_features:
        return train_df.clone(), metadata
    return train_df.with_columns([transformed[col] for col in numeric_features]), metadata


def map_harmonized_value_to_raw(
    harmonization_metadata: dict,
    feature: str,
    z_value: float,
    device: str | None = None,
) -> float:
    if "features" not in harmonization_metadata:
        raise ValueError("Harmonization metadata missing 'features'.")
    feats = harmonization_metadata["features"]
    if feature not in feats:
        raise ValueError(f"Feature '{feature}' not present in harmonization metadata.")

    d = "__UNK__" if device is None else str(device)
    mu_global = harmonization_metadata.get("global_mu", {})
    sd_global = harmonization_metadata.get("global_sd", {})
    dev_mu = harmonization_metadata.get("device_mu", {}).get(d, {})
    dev_sd = harmonization_metadata.get("device_sd", {}).get(d, {})

    mu = dev_mu.get(feature, mu_global.get(feature, 0.0))
    sd = dev_sd.get(feature, sd_global.get(feature, 1.0))
    if (not np.isfinite(mu)) or (not np.isfinite(sd)) or (sd <= EPS_STD):
        mu = mu_global.get(feature, 0.0)
        sd = sd_global.get(feature, 1.0)
    return float(mu + z_value * sd)
