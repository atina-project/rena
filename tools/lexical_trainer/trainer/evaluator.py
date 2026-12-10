"""Offline evaluation mirroring lexical_classifier::classify() and Precision-Coverage sweep."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .config import CategorySpec, LexicalConfigSpec
from .cpp_bridge import extract_features
from .dataset import CorpusSample
from .exporter import WeightTableArtifact


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _build_vocab_and_weights(
    artifact: WeightTableArtifact,
) -> tuple[list[tuple[str, str]], np.ndarray]:
    n_cats = len(artifact.categories)
    n_kws = len(artifact.keywords)
    w_mat = np.zeros((n_kws, n_cats), dtype=np.float64)
    vocab_items: list[tuple[str, str]] = []
    for k_idx, kw in enumerate(artifact.keywords):
        vocab_items.append((kw.keyword, kw.boundary_hint))
        for pw in kw.weights:
            w_mat[k_idx, pw.category_id] = pw.weight
    return vocab_items, w_mat


def _score_csr(
    artifact: WeightTableArtifact,
    x_csr,
    w_mat: np.ndarray,
    num_samples: int,
) -> list[list[tuple[int, float, float]]]:
    biases = np.asarray([c.bias for c in artifact.categories], dtype=np.float64)
    cfg = artifact.lexical_config
    tau = cfg.softmax_temperature if cfg.softmax_temperature > 0.0 else 1.0
    results: list[list[tuple[int, float, float]]] = []

    indptr = x_csr.indptr
    indices = x_csr.indices
    data = x_csr.data

    for row_idx in range(num_samples):
        start, end = indptr[row_idx], indptr[row_idx + 1]
        if start == end:
            results.append([])
            continue

        row_cols = indices[start:end]
        row_vals = data[start:end]
        sub_w = w_mat[row_cols, :]
        touched = np.flatnonzero(np.any(sub_w != 0.0, axis=0))
        if touched.size == 0:
            results.append([])
            continue

        z_all = biases + (row_vals @ sub_w)

        if cfg.scoring_mode == "softmax":
            # Match lexical_classifier.cpp: denominator includes untouched categories at b_c
            z_full = biases.copy()
            z_full[touched] = z_all[touched]
            max_z = float(np.max(z_full))
            exps = np.exp((z_full - max_z) / tau)
            denom = float(np.sum(exps))
            row_res = [
                (int(cid), float(exps[cid] / denom) if denom > 0.0 else 0.0, float(z_all[cid]))
                for cid in touched
            ]
        else:
            row_res = [
                (int(cid), _sigmoid(float(z_all[cid])), float(z_all[cid]))
                for cid in touched
            ]

        row_res.sort(key=lambda item: (-item[2], item[0]))
        results.append(row_res)

    return results


def score_samples(
    artifact: WeightTableArtifact,
    samples: Sequence[CorpusSample],
    extractor_bin: str | None = None,
    threads: int = 1,
) -> list[list[tuple[int, float, float]]]:
    """Exact Python mirror of lexical_classifier::classify() over C++-extracted features.

    Returns per-sample sorted list of (category_id, score, raw_score).
    """
    if not samples or not artifact.keywords or not artifact.categories:
        return [[] for _ in samples]

    vocab_items, w_mat = _build_vocab_and_weights(artifact)
    x_csr, _ = extract_features(
        vocab_items,
        [s.text for s in samples],
        artifact.lexical_config,
        extractor_bin=extractor_bin,
        threads=threads,
    )
    return _score_csr(artifact, x_csr, w_mat, len(samples))


def _eval_cascade_at_threshold(
    preds: list[list[tuple[int, float, float]]],
    samples: Sequence[CorpusSample],
    cat_to_idx: dict[str, int],
    tau_accept: float,
    delta_margin: float,
) -> dict:
    labeled_total = 0
    labeled_accepted = 0
    labeled_correct = 0
    noise_total = 0
    noise_abstained = 0
    noise_false_accept = 0

    for row_res, sample in zip(preds, samples):
        accepted = False
        pred_cid = -1
        if row_res:
            top1_cid, top1_p, top1_z = row_res[0]
            top2_z = row_res[1][2] if len(row_res) > 1 else -1e9
            if top1_p >= tau_accept and (top1_z - top2_z) >= delta_margin:
                accepted = True
                pred_cid = top1_cid

        if not sample.labels:
            noise_total += 1
            if not row_res:
                noise_abstained += 1
            if accepted:
                noise_false_accept += 1
        else:
            labeled_total += 1
            if accepted:
                labeled_accepted += 1
                true_cids = {cat_to_idx[lbl] for lbl in sample.labels}
                if pred_cid in true_cids:
                    labeled_correct += 1

    coverage = (labeled_accepted / labeled_total) if labeled_total > 0 else 0.0
    cascade_precision = (labeled_correct / labeled_accepted) if labeled_accepted > 0 else 0.0
    total_accepted = labeled_accepted + noise_false_accept
    all_precision = (labeled_correct / total_accepted) if total_accepted > 0 else 0.0

    return {
        "tau_accept": float(tau_accept),
        "delta_margin": float(delta_margin),
        "labeled_total": labeled_total,
        "labeled_accepted": labeled_accepted,
        "labeled_correct": labeled_correct,
        "cascade_coverage": coverage,
        "labeled_cascade_precision": cascade_precision,
        "overall_cascade_precision": all_precision,
        "noise_total": noise_total,
        "noise_zero_hit_abstain_rate": (noise_abstained / noise_total) if noise_total > 0 else 0.0,
        "noise_false_accept": noise_false_accept,
        "noise_false_accept_rate": (noise_false_accept / noise_total) if noise_total > 0 else 0.0,
    }


def evaluate_artifact(
    artifact: WeightTableArtifact,
    samples: Sequence[CorpusSample],
    extractor_bin: str | None = None,
    threads: int = 1,
    tau_accept: float | None = None,
    delta_margin: float | None = None,
    target_precision: float = 0.95,
    min_tau_accept: float = 0.0,
    max_noise_false_accept_rate: float | None = None,
) -> dict:
    """Evaluate classification accuracy, OOD noise behavior, and cascade Precision-Coverage."""
    categories = artifact.to_category_specs()
    cat_to_idx = {c.name: i for i, c in enumerate(categories)}
    preds = score_samples(artifact, samples, extractor_bin=extractor_bin, threads=threads)

    n_cats = len(categories)
    tp = np.zeros(n_cats, dtype=np.int64)
    fp = np.zeros(n_cats, dtype=np.int64)
    fn = np.zeros(n_cats, dtype=np.int64)
    support = np.zeros(n_cats, dtype=np.int64)

    labeled_total = 0
    top1_correct = 0
    labeled_abstained = 0
    noise_total = 0
    noise_zero_hit = 0

    for row_res, sample in zip(preds, samples):
        if not sample.labels:
            noise_total += 1
            if not row_res:
                noise_zero_hit += 1
            continue

        labeled_total += 1
        true_cids = {cat_to_idx[lbl] for lbl in sample.labels}
        for cid in true_cids:
            support[cid] += 1

        if not row_res:
            labeled_abstained += 1
            for cid in true_cids:
                fn[cid] += 1
            continue

        pred_cid = row_res[0][0]
        if pred_cid in true_cids:
            top1_correct += 1
            tp[pred_cid] += 1
            for cid in true_cids:
                if cid != pred_cid:
                    fn[cid] += 1
        else:
            fp[pred_cid] += 1
            for cid in true_cids:
                fn[cid] += 1

    per_category: dict[str, dict] = {}
    f1s: list[float] = []
    for cid, cat in enumerate(categories):
        p = float(tp[cid]) / float(tp[cid] + fp[cid]) if (tp[cid] + fp[cid]) > 0 else 0.0
        r = float(tp[cid]) / float(tp[cid] + fn[cid]) if (tp[cid] + fn[cid]) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        if support[cid] > 0:
            f1s.append(f1)
        per_category[cat.name] = {
            "support": int(support[cid]),
            "tp": int(tp[cid]),
            "fp": int(fp[cid]),
            "fn": int(fn[cid]),
            "precision": p,
            "recall": r,
            "f1": f1,
        }

    total_tp = int(np.sum(tp))
    total_fp = int(np.sum(fp))
    total_fn = int(np.sum(fn))
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    # Precision-coverage sweep
    sweep: list[dict] = []
    tau_grid = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    delta_grid = [0.0, 0.5, 1.0, 1.5, 2.0]
    for t in tau_grid:
        for d in delta_grid:
            sweep.append(_eval_cascade_at_threshold(preds, samples, cat_to_idx, t, d))

    if tau_accept is not None and delta_margin is not None:
        recommended = _eval_cascade_at_threshold(preds, samples, cat_to_idx, tau_accept, delta_margin)
    else:
        eligible = [
            pt
            for pt in sweep
            if pt["labeled_accepted"] > 0
            and pt["tau_accept"] >= min_tau_accept
            and pt["overall_cascade_precision"] >= target_precision
            and (
                max_noise_false_accept_rate is None
                or pt["noise_total"] == 0
                or pt["noise_false_accept_rate"] <= max_noise_false_accept_rate
            )
        ]
        if eligible:
            recommended = max(eligible, key=lambda pt: (pt["cascade_coverage"], pt["overall_cascade_precision"], -pt["tau_accept"]))
        else:
            non_empty = [
                pt for pt in sweep if pt["labeled_accepted"] > 0 and pt["tau_accept"] >= min_tau_accept
            ] or [pt for pt in sweep if pt["labeled_accepted"] > 0]
            recommended = (
                max(non_empty, key=lambda pt: (pt["overall_cascade_precision"], -pt["noise_false_accept_rate"], pt["cascade_coverage"]))
                if non_empty
                else _eval_cascade_at_threshold(preds, samples, cat_to_idx, max(0.85, min_tau_accept), 1.0)
            )

    # Per-category AUPRC (over z_c across all labeled + noise rows) and cascade precision/recall
    from sklearn.metrics import average_precision_score

    n_rows = len(samples)
    biases = np.asarray([c.bias for c in artifact.categories], dtype=np.float64)
    z_mat = np.tile(biases, (n_rows, 1)) if n_rows > 0 else np.zeros((0, n_cats), dtype=np.float64)
    y_mat = np.zeros((n_rows, n_cats), dtype=np.int32)
    casc_acc = np.zeros(n_cats, dtype=np.int64)
    casc_tp = np.zeros(n_cats, dtype=np.int64)
    rec_tau = float(recommended["tau_accept"])
    rec_delta = float(recommended["delta_margin"])

    for row_idx, (row_res, sample) in enumerate(zip(preds, samples)):
        true_cids = {cat_to_idx[lbl] for lbl in sample.labels} if sample.labels else set()
        for cid in true_cids:
            y_mat[row_idx, cid] = 1
        for cid, _sc, z_val in row_res:
            z_mat[row_idx, cid] = z_val
        if row_res:
            top1_cid, top1_p, top1_z = row_res[0]
            top2_z = row_res[1][2] if len(row_res) > 1 else -1e9
            if top1_p >= rec_tau and (top1_z - top2_z) >= rec_delta:
                casc_acc[top1_cid] += 1
                if top1_cid in true_cids:
                    casc_tp[top1_cid] += 1

    for cid, cat in enumerate(categories):
        sup_c = int(support[cid])
        auprc = (
            float(average_precision_score(y_mat[:, cid], z_mat[:, cid]))
            if sup_c > 0 and sup_c < n_rows
            else 0.0
        )
        c_acc = int(casc_acc[cid])
        c_tp = int(casc_tp[cid])
        per_category[cat.name]["auprc"] = auprc
        per_category[cat.name]["cascade_accepted"] = c_acc
        per_category[cat.name]["cascade_precision"] = float(c_tp / c_acc) if c_acc > 0 else 0.0
        per_category[cat.name]["cascade_recall"] = float(c_tp / sup_c) if sup_c > 0 else 0.0

    n_weights = sum(len(kw.weights) for kw in artifact.keywords)
    return {
        "model_stats": {
            "n_categories": len(artifact.categories),
            "n_keywords": len(artifact.keywords),
            "n_weights": n_weights,
            "avg_categories_per_keyword": (n_weights / len(artifact.keywords)) if artifact.keywords else 0.0,
            "scoring_mode": artifact.lexical_config.scoring_mode,
        },
        "overall": {
            "labeled_total": labeled_total,
            "top1_accuracy": (top1_correct / labeled_total) if labeled_total > 0 else 0.0,
            "labeled_abstain_rate": (labeled_abstained / labeled_total) if labeled_total > 0 else 0.0,
            "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
            "micro_f1": micro_f1,
            "noise_total": noise_total,
            "noise_zero_hit_abstain_rate": (noise_zero_hit / noise_total) if noise_total > 0 else 0.0,
        },
        "per_category": per_category,
        "recommended_cascade": recommended,
        "precision_coverage_sweep": sweep,
    }
