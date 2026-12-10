"""Two-stage sparse Logistic Regression fitting (L1/ElasticNet selection + exact refit)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import warnings

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .config import CategorySpec, FittingConfig, LexicalConfigSpec
from .cpp_bridge import extract_features
from .dataset import CorpusSample

ZERO_WEIGHT_EPS = 1e-6


@dataclass
class FittedModel:
    keywords: list[str]
    boundary_hints: list[str]
    weights: np.ndarray  # shape [n_keywords, n_categories]
    biases: np.ndarray   # shape [n_categories]
    effective_train_priors: np.ndarray  # shape [n_categories]
    stats: dict


def _make_lr(
    regularization: str,
    inv_c: float,
    l1_ratio: float,
    class_weight: str | None,
    max_iter: int,
    multinomial: bool,
    seed: int,
) -> LogisticRegression:
    alpha = 1.0 / max(inv_c, 1e-12)
    if regularization == "l1":
        solver = "saga" if multinomial else "newton-cd"
        eff_l1_ratio = 1.0
    elif regularization == "elasticnet":
        solver = "saga"
        eff_l1_ratio = float(l1_ratio)
    else:
        solver = "lbfgs"
        eff_l1_ratio = 0.0

    return LogisticRegression(
        alpha=alpha,
        l1_ratio=eff_l1_ratio,
        fit_intercept=True,
        class_weight=class_weight,
        random_state=seed,
        solver=solver,
        max_iter=max_iter,
    )


def _prune_weights(
    weights: np.ndarray,
    fit_cfg: FittingConfig,
) -> np.ndarray:
    w = weights.copy()
    n_kw, n_cats = w.shape

    if not fit_cfg.allow_negative_weights:
        w[w < 0.0] = 0.0

    # Magnitude thresholds
    pos_mask = w > 0.0
    neg_mask = w < 0.0
    w[pos_mask & (w < fit_cfg.min_pos_weight)] = 0.0
    w[neg_mask & (np.abs(w) < fit_cfg.min_neg_weight)] = 0.0
    w[np.abs(w) < ZERO_WEIGHT_EPS] = 0.0

    # Per-category top-k cap
    if fit_cfg.max_keywords_per_category is not None and fit_cfg.max_keywords_per_category > 0:
        cap = int(fit_cfg.max_keywords_per_category)
        for c in range(n_cats):
            col = w[:, c]
            nz = np.flatnonzero(col != 0.0)
            if nz.size > cap:
                keep = nz[np.argpartition(-np.abs(col[nz]), cap - 1)[:cap]]
                new_col = np.zeros_like(col)
                new_col[keep] = col[keep]
                w[:, c] = new_col

    # Per-keyword posting cap (sparse postings per keyword)
    if fit_cfg.max_categories_per_keyword is not None and fit_cfg.max_categories_per_keyword > 0:
        cap = int(fit_cfg.max_categories_per_keyword)
        for k in range(n_kw):
            row = w[k, :]
            nz = np.flatnonzero(row != 0.0)
            if nz.size > cap:
                keep = nz[np.argpartition(-np.abs(row[nz]), cap - 1)[:cap]]
                new_row = np.zeros_like(row)
                new_row[keep] = row[keep]
                w[k, :] = new_row

    return w


def _fit_sigmoid_round1(
    x: sparse.csr_matrix,
    y_mat: np.ndarray,
    sample_weight: np.ndarray,
    fit_cfg: FittingConfig,
    default_bias: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_kw = x.shape[1]
    n_cats = y_mat.shape[1]
    w_mat = np.zeros((n_kw, n_cats), dtype=np.float64)
    biases = np.full(n_cats, default_bias, dtype=np.float64)

    for c in range(n_cats):
        y_c = y_mat[:, c]
        n_pos = int(np.sum(y_c > 0))
        n_neg = int(np.sum(y_c == 0))
        if n_pos == 0 or n_neg == 0:
            warnings.warn(f"Category index {c} has degenerate train targets (pos={n_pos}, neg={n_neg}); leaving zero weights.")
            continue
        clf = _make_lr(
            regularization=fit_cfg.regularization,
            inv_c=fit_cfg.C,
            l1_ratio=fit_cfg.l1_ratio,
            class_weight=fit_cfg.class_weight,
            max_iter=fit_cfg.max_iter,
            multinomial=False,
            seed=seed,
        )
        clf.fit(x, y_c, sample_weight=sample_weight)
        w_mat[:, c] = clf.coef_[0]
        biases[c] = float(clf.intercept_[0])

    return w_mat, biases


def _fit_softmax_round1(
    x: sparse.csr_matrix,
    y_idx: np.ndarray,
    sample_weight: np.ndarray,
    n_cats: int,
    fit_cfg: FittingConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_kw = x.shape[1]
    clf = _make_lr(
        regularization=fit_cfg.regularization,
        inv_c=fit_cfg.C,
        l1_ratio=fit_cfg.l1_ratio,
        class_weight=fit_cfg.class_weight,
        max_iter=fit_cfg.max_iter,
        multinomial=(n_cats >= 3),
        seed=seed,
    )
    clf.fit(x, y_idx, sample_weight=sample_weight)

    w_mat = np.zeros((n_kw, n_cats), dtype=np.float64)
    biases = np.zeros(n_cats, dtype=np.float64)
    if len(clf.classes_) == 2 and clf.coef_.shape[0] == 1:
        c0 = int(clf.classes_[0])
        c1 = int(clf.classes_[1])
        w_mat[:, c1] = 0.5 * clf.coef_[0]
        w_mat[:, c0] = -0.5 * clf.coef_[0]
        biases[c1] = 0.5 * float(clf.intercept_[0])
        biases[c0] = -0.5 * float(clf.intercept_[0])
    else:
        for row_i, cls_id in enumerate(clf.classes_):
            w_mat[:, int(cls_id)] = clf.coef_[row_i]
            biases[int(cls_id)] = float(clf.intercept_[row_i])
    return w_mat, biases


def fit_lexical_model(
    candidates: list[tuple[str, str]],
    train_samples: Sequence[CorpusSample],
    categories: list[CategorySpec],
    lexical_cfg: LexicalConfigSpec,
    fit_cfg: FittingConfig,
    extractor_bin: str | None = None,
    threads: int = 1,
    seed: int = 42,
) -> FittedModel:
    """Fit sparse log-odds weights via Round 1 selection + pruning + Round 2 exact refit."""
    if not candidates:
        raise ValueError("Candidate keyword list is empty; cannot fit lexical model")

    train_texts = [s.text for s in train_samples]
    sample_weight = np.asarray([s.weight for s in train_samples], dtype=np.float64)
    cat_to_idx = {c.name: i for i, c in enumerate(categories)}
    n_docs = len(train_samples)
    n_cats = len(categories)

    y_mat = np.zeros((n_docs, n_cats), dtype=np.int32)
    for i, s in enumerate(train_samples):
        for lbl in s.labels:
            y_mat[i, cat_to_idx[lbl]] = 1

    # Compute effective train priors (weighted)
    total_sw = float(np.sum(sample_weight))
    eff_priors = np.zeros(n_cats, dtype=np.float64)
    for c in range(n_cats):
        p = float(np.sum(sample_weight * y_mat[:, c])) / max(total_sw, 1e-12)
        eff_priors[c] = np.clip(p, 1e-6, 1.0 - 1e-6)

    if lexical_cfg.scoring_mode == "softmax":
        multi_labels = [s for s in train_samples if len(s.labels) != 1]
        if multi_labels:
            raise ValueError(
                f"scoring_mode='softmax' requires every training sample to have exactly 1 label, "
                f"found {len(multi_labels)} samples with 0 (noise) or >1 labels. "
                "Either use scoring_mode='sigmoid' (recommended for OOD noise/multi-label) or add an explicit background category."
            )
        y_idx = np.asarray([cat_to_idx[s.labels[0]] for s in train_samples], dtype=np.int32)
        if np.unique(y_idx).size < 2:
            raise ValueError("scoring_mode='softmax' requires at least 2 distinct categories in training data")

    # Round 1: C++ extraction on candidates
    x1, vocab_norm1 = extract_features(
        candidates,
        train_texts,
        lexical_cfg,
        extractor_bin=extractor_bin,
        threads=threads,
    )

    if lexical_cfg.scoring_mode == "softmax":
        w1, b1 = _fit_softmax_round1(x1, y_idx, sample_weight, n_cats, fit_cfg, seed)
    else:
        w1, b1 = _fit_sigmoid_round1(x1, y_mat, sample_weight, fit_cfg, lexical_cfg.default_bias, seed)

    w1_pruned = _prune_weights(w1, fit_cfg)
    surviving_mask = np.any(w1_pruned != 0.0, axis=1)
    surviving_indices = np.flatnonzero(surviving_mask)

    if surviving_indices.size == 0:
        warnings.warn("All weights were pruned to zero in Round 1; falling back to unpruned top weights.")
        surviving_mask = np.any(np.abs(w1) >= ZERO_WEIGHT_EPS, axis=1)
        surviving_indices = np.flatnonzero(surviving_mask)
        w1_pruned = np.where(np.abs(w1) >= ZERO_WEIGHT_EPS, w1, 0.0)

    final_kws = [vocab_norm1[int(i)].keyword for i in surviving_indices]
    final_hints = [vocab_norm1[int(i)].boundary_hint for i in surviving_indices]
    w_final = w1_pruned[surviving_indices, :]
    b_final = b1.copy()

    round2_ran = False
    if fit_cfg.do_refit and final_kws:
        round2_ran = True
        # Round 2: re-extract exact features on V_final to correct SUPPRESS_CONTAINED & L1 shrinkage
        x2, vocab_norm2 = extract_features(
            list(zip(final_kws, final_hints)),
            train_texts,
            lexical_cfg,
            extractor_bin=extractor_bin,
            threads=threads,
        )
        # Re-map support mask safely by normalized keyword string
        old_idx_by_kw = {kw: idx for idx, kw in enumerate(final_kws)}
        support_mask = np.zeros((len(vocab_norm2), n_cats), dtype=bool)
        for new_i, entry in enumerate(vocab_norm2):
            old_i = old_idx_by_kw[entry.keyword]
            support_mask[new_i, :] = w_final[old_i, :] != 0.0

        w2 = np.zeros((len(vocab_norm2), n_cats), dtype=np.float64)
        b2 = b_final.copy()

        if lexical_cfg.scoring_mode == "softmax":
            clf2 = _make_lr(
                regularization="l2",
                inv_c=fit_cfg.refit_C,
                l1_ratio=0.0,
                class_weight=fit_cfg.class_weight,
                max_iter=fit_cfg.max_iter,
                multinomial=(n_cats >= 3),
                seed=seed,
            )
            clf2.fit(x2, y_idx, sample_weight=sample_weight)
            if len(clf2.classes_) == 2 and clf2.coef_.shape[0] == 1:
                c0, c1 = int(clf2.classes_[0]), int(clf2.classes_[1])
                w2[:, c1] = 0.5 * clf2.coef_[0]
                w2[:, c0] = -0.5 * clf2.coef_[0]
                b2[c1] = 0.5 * float(clf2.intercept_[0])
                b2[c0] = -0.5 * float(clf2.intercept_[0])
            else:
                for row_i, cls_id in enumerate(clf2.classes_):
                    w2[:, int(cls_id)] = clf2.coef_[row_i]
                    b2[int(cls_id)] = float(clf2.intercept_[row_i])
            w2 = np.where(support_mask, w2, 0.0)
        else:
            for c in range(n_cats):
                sup_cols = np.flatnonzero(support_mask[:, c])
                y_c = y_mat[:, c]
                if sup_cols.size == 0 or int(np.sum(y_c > 0)) == 0 or int(np.sum(y_c == 0)) == 0:
                    continue
                x2_sub = x2[:, sup_cols]
                clf2 = _make_lr(
                    regularization="l2",
                    inv_c=fit_cfg.refit_C,
                    l1_ratio=0.0,
                    class_weight=fit_cfg.class_weight,
                    max_iter=fit_cfg.max_iter,
                    multinomial=False,
                    seed=seed,
                )
                clf2.fit(x2_sub, y_c, sample_weight=sample_weight)
                w2[sup_cols, c] = clf2.coef_[0]
                b2[c] = float(clf2.intercept_[0])

        w2[np.abs(w2) < ZERO_WEIGHT_EPS] = 0.0
        if not fit_cfg.allow_negative_weights:
            w2[w2 < 0.0] = 0.0
        keep2 = np.flatnonzero(np.any(w2 != 0.0, axis=1))
        final_kws = [vocab_norm2[int(i)].keyword for i in keep2]
        final_hints = [vocab_norm2[int(i)].boundary_hint for i in keep2]
        w_final = w2[keep2, :]
        b_final = b2

    stats = {
        "n_candidates": len(vocab_norm1),
        "n_keywords_round1": int(surviving_indices.size),
        "n_keywords_final": len(final_kws),
        "n_weights_final": int(np.count_nonzero(w_final)),
        "round2_refit": round2_ran,
    }

    return FittedModel(
        keywords=final_kws,
        boundary_hints=final_hints,
        weights=w_final,
        biases=b_final,
        effective_train_priors=eff_priors,
        stats=stats,
    )
