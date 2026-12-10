"""Automated per-category bias calibration and Softmax temperature scaling."""

from __future__ import annotations

import math
from typing import Sequence
import warnings

import numpy as np
from scipy import optimize
from sklearn.linear_model import LogisticRegression

from .config import CalibrationConfig, CategorySpec, LexicalConfigSpec
from .cpp_bridge import extract_features
from .dataset import CorpusSample
from .model_fitter import FittedModel


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _clamp_biases(biases: np.ndarray, clamp_range: tuple[float, float] | None) -> np.ndarray:
    if clamp_range is None:
        return biases
    lo, hi = clamp_range
    return np.clip(biases, lo, hi)


def _apply_platt_scaling(
    z_val: np.ndarray,
    y_val: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    notes: list[str] = []
    out_w = weights.copy()
    out_b = biases.copy()

    for c in range(y_val.shape[1]):
        y_c = y_val[:, c]
        if int(np.sum(y_c > 0)) < 5 or int(np.sum(y_c == 0)) < 5:
            notes.append(f"platt[{c}]: skipped (insufficient val positives/negatives)")
            continue
        z_c = z_val[:, c].reshape(-1, 1)
        if np.std(z_c) < 1e-8:
            continue
        lr = LogisticRegression(alpha=1e-4, l1_ratio=0.0, solver="lbfgs", max_iter=500)
        lr.fit(z_c, y_c)
        a_c = float(lr.coef_[0, 0])
        beta_c = float(lr.intercept_[0])
        if a_c > 0.05:
            out_w[:, c] *= a_c
            out_b[c] = a_c * out_b[c] + beta_c
            notes.append(f"platt[{c}]: a={a_c:.3f}, beta={beta_c:.3f}")
        else:
            notes.append(f"platt[{c}]: skipped non-positive slope a={a_c:.3f}")
    return out_w, out_b, notes


def _calibrate_softmax_temperature(z_val: np.ndarray, y_val_idx: np.ndarray) -> float:
    def nll(tau: float) -> float:
        scaled = z_val / tau
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y_val_idx)), y_val_idx]))

    res = optimize.minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    if res.success and np.isfinite(res.x):
        return float(res.x)
    return 1.0


def calibrate_model(
    fitted: FittedModel,
    val_samples: Sequence[CorpusSample],
    categories: list[CategorySpec],
    lexical_cfg: LexicalConfigSpec,
    cal_cfg: CalibrationConfig,
    extractor_bin: str | None = None,
    threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, LexicalConfigSpec, dict]:
    """Calibrate per-category biases (and softmax temperature if applicable)."""
    out_w = fitted.weights.copy()
    out_b = fitted.biases.copy()
    out_cfg = LexicalConfigSpec(
        tf_mode=lexical_cfg.tf_mode,
        bm25_k1=lexical_cfg.bm25_k1,
        overlap_mode=lexical_cfg.overlap_mode,
        boundary_mode=lexical_cfg.boundary_mode,
        scoring_mode=lexical_cfg.scoring_mode,
        softmax_temperature=lexical_cfg.softmax_temperature,
        default_bias=lexical_cfg.default_bias,
        automaton=lexical_cfg.automaton,
    )
    info: dict = {"strategy": cal_cfg.bias_strategy, "notes": []}

    n_cats = len(categories)
    cat_to_idx = {c.name: i for i, c in enumerate(categories)}

    has_val = len(val_samples) > 0 and len(fitted.keywords) > 0
    if has_val:
        x_val, _ = extract_features(
            list(zip(fitted.keywords, fitted.boundary_hints)),
            [s.text for s in val_samples],
            out_cfg,
            extractor_bin=extractor_bin,
            threads=threads,
        )
        z_val_raw = x_val @ out_w + out_b
        # Also note: a document with 0 hits has no touched categories in lexical_classifier::classify().
        has_hit = np.asarray(x_val.getnnz(axis=1) > 0, dtype=bool)
        y_val = np.zeros((len(val_samples), n_cats), dtype=np.int32)
        for i, s in enumerate(val_samples):
            for lbl in s.labels:
                y_val[i, cat_to_idx[lbl]] = 1
    else:
        z_val_raw = np.zeros((0, n_cats), dtype=np.float64)
        has_hit = np.zeros(0, dtype=bool)
        y_val = np.zeros((0, n_cats), dtype=np.int32)

    if out_cfg.scoring_mode == "softmax":
        if cal_cfg.bias_strategy == "fixed":
            out_b = np.full(n_cats, out_cfg.default_bias, dtype=np.float64)
        elif cal_cfg.bias_strategy == "prior_calibrated":
            for c_idx, cat in enumerate(categories):
                if cat.target_prior is not None:
                    out_b[c_idx] += math.log(cat.target_prior) - math.log(fitted.effective_train_priors[c_idx])
        # Anchor mean bias to default_bias (softmax is shift-invariant)
        if out_b.size > 0:
            out_b = out_b - float(np.mean(out_b)) + float(out_cfg.default_bias)

        if has_val and cal_cfg.calibrate_softmax_temperature:
            single_mask = [len(s.labels) == 1 for s in val_samples]
            if any(single_mask):
                idx_rows = np.flatnonzero(np.asarray(single_mask))
                z_sub = (x_val[idx_rows] @ out_w) + out_b
                y_sub = np.asarray([cat_to_idx[val_samples[i].labels[0]] for i in idx_rows], dtype=np.int32)
                out_cfg.softmax_temperature = _calibrate_softmax_temperature(z_sub, y_sub)
                info["softmax_temperature"] = out_cfg.softmax_temperature
        info["final_biases"] = out_b.tolist()
        return out_w, out_b, out_cfg, info

    # SIGMOID mode calibration
    if cal_cfg.bias_strategy == "fixed":
        out_b = np.full(n_cats, out_cfg.default_bias, dtype=np.float64)
        info["final_biases"] = out_b.tolist()
        return out_w, out_b, out_cfg, info

    if cal_cfg.platt_scaling and has_val:
        out_w, out_b, platt_notes = _apply_platt_scaling(z_val_raw, y_val, out_w, out_b)
        info["notes"].extend(platt_notes)
        z_val_raw = x_val @ out_w + out_b

    if cal_cfg.bias_strategy in ("prior_calibrated", "precision_targeted"):
        for c_idx, cat in enumerate(categories):
            if cat.target_prior is not None:
                shift = _logit(cat.target_prior) - _logit(float(fitted.effective_train_priors[c_idx]))
                out_b[c_idx] += shift
                info["notes"].append(f"prior[{cat.name}]: delta_b={shift:+.3f}")

    if cal_cfg.bias_strategy == "precision_targeted":
        if not has_val:
            warnings.warn("precision_targeted requested without validation split; falling back to auto_fit/prior_calibrated.")
            info["notes"].append("no validation data; skipped precision targeting")
        else:
            z_target = _logit(cal_cfg.target_accept_threshold)
            # Recompute after prior adjustments
            z_val_cur = x_val @ out_w + out_b
            for c_idx, cat in enumerate(categories):
                min_prec = cat.min_precision if cat.min_precision is not None else cal_cfg.default_min_precision
                y_c = y_val[:, c_idx]
                z_c = z_val_cur[:, c_idx]
                # Only documents with at least 1 hit can be predicted by lexical_classifier
                hit_pos_scores = z_c[has_hit & (y_c == 1)]
                if hit_pos_scores.size < cal_cfg.min_precision_support:
                    info["notes"].append(
                        f"precision[{cat.name}]: skipped (only {hit_pos_scores.size} hit positives in val)"
                    )
                    continue

                # Candidate thresholds t such that delta_b = z_target - t puts score >= z_target iff z_c >= t.
                cand_thresholds = np.unique(np.sort(hit_pos_scores))
                best_t: float | None = None
                best_tp = -1

                for t in cand_thresholds:
                    pred = has_hit & (z_c >= t)
                    n_pred = int(np.sum(pred))
                    if n_pred < cal_cfg.min_precision_support:
                        continue
                    tp = int(np.sum(pred & (y_c == 1)))
                    prec = tp / n_pred
                    if prec >= min_prec:
                        # Smallest threshold t maximizes coverage (TP) while meeting precision constraint
                        best_t = float(t)
                        best_tp = tp
                        break

                if best_t is not None:
                    delta_b = z_target - best_t
                    if cal_cfg.max_bias_shift is not None:
                        delta_b = max(-cal_cfg.max_bias_shift, min(cal_cfg.max_bias_shift, delta_b))
                    out_b[c_idx] += delta_b
                    info["notes"].append(
                        f"precision[{cat.name}]: target_p>={min_prec:.2f}, tp={best_tp}, delta_b={delta_b:+.3f}"
                    )
                else:
                    # Conservative shift so highest false positive doesn't clear z_target if possible
                    hit_neg_scores = z_c[has_hit & (y_c == 0)]
                    if hit_neg_scores.size > 0:
                        safe_t = float(np.max(hit_neg_scores)) + 0.05
                        delta_b = min(0.0, z_target - safe_t)
                        if cal_cfg.max_bias_shift is not None:
                            delta_b = max(-cal_cfg.max_bias_shift, min(cal_cfg.max_bias_shift, delta_b))
                        out_b[c_idx] += delta_b
                        info["notes"].append(
                            f"precision[{cat.name}]: unmet target_p>={min_prec:.2f}, applied conservative delta_b={delta_b:+.3f}"
                        )

    out_b = _clamp_biases(out_b, cal_cfg.clamp_bias)
    info["final_biases"] = out_b.tolist()
    return out_w, out_b, out_cfg, info
