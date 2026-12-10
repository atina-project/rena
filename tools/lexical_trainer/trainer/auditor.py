"""False-positive blame attribution auditor for lexical weight tables."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

from .cpp_bridge import extract_features
from .dataset import CorpusSample
from .evaluator import _build_vocab_and_weights, _score_csr
from .exporter import WeightTableArtifact


def audit_weight_table(
    artifact: WeightTableArtifact,
    samples: Sequence[CorpusSample],
    extractor_bin: str | None = None,
    threads: int = 1,
    min_score: float = 0.0,
    top_n: int = 100,
    min_bad_hits: int = 3,
    min_bad_rate: float = 0.6,
    example_limit: int = 5,
) -> dict[str, Any]:
    """Attribute false positives and noise false alarms back to hit keywords.

    For every sample whose top-1 prediction has ``top1_score >= min_score`` and is
    either a labeled misclassification (``fp``) or an OOD/noise false alarm
    (``noise_fa``), every matched keyword ``k`` with positive contribution
    ``x_k * w_{k, top1_cat} > 0`` receives blame.
    """
    if not samples or not artifact.keywords or not artifact.categories:
        return {
            "summary": {
                "total_samples": len(samples),
                "labeled_total": 0,
                "noise_total": 0,
                "audited_fp": 0,
                "audited_noise_fa": 0,
                "audited_total_errors": 0,
                "min_score": float(min_score),
                "min_bad_hits": int(min_bad_hits),
                "min_bad_rate": float(min_bad_rate),
                "flagged_keywords": 0,
                "suggested_ban_count": 0,
            },
            "top_bad_keywords": [],
            "top_bad_pairs": [],
            "suggested_ban_keywords": [],
        }

    cat_id_to_name = {c.id: c.name for c in artifact.categories}
    cat_name_to_id = {c.name: c.id for c in artifact.categories}

    vocab_items, w_mat = _build_vocab_and_weights(artifact)
    x_csr, _ = extract_features(
        vocab_items,
        [s.text for s in samples],
        artifact.lexical_config,
        extractor_bin=extractor_bin,
        threads=threads,
    )
    preds = _score_csr(artifact, x_csr, w_mat, len(samples))

    kw_total_hits: Counter[int] = Counter()
    kw_tp_hits: Counter[int] = Counter()
    kw_bad_hits: Counter[int] = Counter()
    kw_fp_hits: Counter[int] = Counter()
    kw_noise_fa_hits: Counter[int] = Counter()
    kw_total_bad_contrib: defaultdict[int, float] = defaultdict(float)
    kw_cat_counts: defaultdict[int, Counter[int]] = defaultdict(Counter)
    kw_examples: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)

    pair_bad_hits: Counter[tuple[int, int]] = Counter()
    pair_fp_hits: Counter[tuple[int, int]] = Counter()
    pair_noise_fa_hits: Counter[tuple[int, int]] = Counter()
    pair_total_contrib: defaultdict[tuple[int, int], float] = defaultdict(float)
    pair_examples: defaultdict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    labeled_total = 0
    noise_total = 0
    audited_fp = 0
    audited_noise_fa = 0

    indptr = x_csr.indptr
    indices = x_csr.indices
    data = x_csr.data

    for row_idx, sample in enumerate(samples):
        start, end = indptr[row_idx], indptr[row_idx + 1]
        row_cols = indices[start:end]
        row_vals = data[start:end]

        for col in row_cols:
            kw_total_hits[int(col)] += 1

        is_noise = bool(sample.is_noise_file or not sample.labels)
        if is_noise:
            noise_total += 1
        else:
            labeled_total += 1

        row_preds = preds[row_idx]
        if not row_preds:
            continue

        top1_cat_id, top1_score, _top1_raw = row_preds[0]

        if not is_noise:
            true_cat_ids = {cat_name_to_id[lbl] for lbl in sample.labels if lbl in cat_name_to_id}
            if top1_cat_id in true_cat_ids:
                for col in row_cols:
                    k_idx = int(col)
                    if w_mat[k_idx, top1_cat_id] > 0.0:
                        kw_tp_hits[k_idx] += 1
                continue
            if top1_score < min_score:
                continue
            error_type = "fp"
            audited_fp += 1
        else:
            if top1_score < min_score:
                continue
            error_type = "noise_fa"
            audited_noise_fa += 1

        pred_cat_name = cat_id_to_name.get(top1_cat_id, str(top1_cat_id))

        for col, val in zip(row_cols, row_vals):
            k_idx = int(col)
            w_val = float(w_mat[k_idx, top1_cat_id])
            if w_val <= 0.0:
                continue
            contrib = float(val) * w_val
            if contrib <= 0.0:
                continue

            kw_bad_hits[k_idx] += 1
            if error_type == "fp":
                kw_fp_hits[k_idx] += 1
            else:
                kw_noise_fa_hits[k_idx] += 1
            kw_total_bad_contrib[k_idx] += contrib
            kw_cat_counts[k_idx][top1_cat_id] += 1

            if len(kw_examples[k_idx]) < example_limit:
                kw_examples[k_idx].append(
                    {
                        "text": sample.text,
                        "true_labels": list(sample.labels),
                        "pred_category": pred_cat_name,
                        "score": round(float(top1_score), 4),
                        "error_type": error_type,
                        "contrib": round(contrib, 4),
                    }
                )

            pair = (k_idx, top1_cat_id)
            pair_bad_hits[pair] += 1
            if error_type == "fp":
                pair_fp_hits[pair] += 1
            else:
                pair_noise_fa_hits[pair] += 1
            pair_total_contrib[pair] += contrib
            if len(pair_examples[pair]) < example_limit:
                pair_examples[pair].append(
                    {
                        "text": sample.text,
                        "true_labels": list(sample.labels),
                        "pred_category": pred_cat_name,
                        "score": round(float(top1_score), 4),
                        "error_type": error_type,
                        "contrib": round(contrib, 4),
                    }
                )

    bad_keyword_rows: list[dict[str, Any]] = []
    suggested_entries: list[tuple[int, float, str]] = []

    for k_idx, bad_hits in kw_bad_hits.items():
        kw_str = artifact.keywords[k_idx].keyword
        total_hits = int(kw_total_hits[k_idx])
        tp_hits = int(kw_tp_hits[k_idx])
        fp_hits = int(kw_fp_hits[k_idx])
        noise_fa_hits = int(kw_noise_fa_hits[k_idx])
        bad_rate = float(bad_hits / total_hits) if total_hits > 0 else 0.0
        total_contrib = float(kw_total_bad_contrib[k_idx])

        top_pred_cats = [
            {
                "category": cat_id_to_name.get(cid, str(cid)),
                "count": int(cnt),
                "weight": round(float(w_mat[k_idx, cid]), 4),
            }
            for cid, cnt in kw_cat_counts[k_idx].most_common(5)
        ]

        bad_keyword_rows.append(
            {
                "keyword": kw_str,
                "total_hits": total_hits,
                "tp_hits": tp_hits,
                "bad_hits": int(bad_hits),
                "fp_hits": fp_hits,
                "noise_fa_hits": noise_fa_hits,
                "bad_rate": round(bad_rate, 4),
                "total_bad_contrib": round(total_contrib, 4),
                "avg_bad_contrib": round(total_contrib / bad_hits, 4) if bad_hits > 0 else 0.0,
                "top_pred_categories": top_pred_cats,
                "examples": kw_examples[k_idx],
            }
        )

        if bad_hits >= min_bad_hits and bad_rate >= min_bad_rate:
            suggested_entries.append((int(bad_hits), bad_rate, kw_str))

    bad_keyword_rows.sort(
        key=lambda r: (-r["bad_hits"], -r["total_bad_contrib"], -r["bad_rate"], r["keyword"])
    )
    suggested_entries.sort(key=lambda item: (-item[0], -item[1], item[2]))
    suggested_ban_keywords = [kw for _bh, _br, kw in suggested_entries]

    bad_pair_rows: list[dict[str, Any]] = []
    for (k_idx, cid), bad_hits in pair_bad_hits.items():
        kw_str = artifact.keywords[k_idx].keyword
        total_hits = int(kw_total_hits[k_idx])
        total_contrib = float(pair_total_contrib[(k_idx, cid)])
        bad_pair_rows.append(
            {
                "keyword": kw_str,
                "pred_category": cat_id_to_name.get(cid, str(cid)),
                "weight": round(float(w_mat[k_idx, cid]), 4),
                "bad_hits": int(bad_hits),
                "fp_hits": int(pair_fp_hits[(k_idx, cid)]),
                "noise_fa_hits": int(pair_noise_fa_hits[(k_idx, cid)]),
                "kw_total_hits": total_hits,
                "pair_share_of_hits": round(float(bad_hits / total_hits), 4) if total_hits > 0 else 0.0,
                "total_contrib": round(total_contrib, 4),
                "examples": pair_examples[(k_idx, cid)],
            }
        )

    bad_pair_rows.sort(
        key=lambda r: (-r["bad_hits"], -r["total_contrib"], r["keyword"], r["pred_category"])
    )

    return {
        "summary": {
            "total_samples": len(samples),
            "labeled_total": labeled_total,
            "noise_total": noise_total,
            "audited_fp": audited_fp,
            "audited_noise_fa": audited_noise_fa,
            "audited_total_errors": audited_fp + audited_noise_fa,
            "min_score": float(min_score),
            "min_bad_hits": int(min_bad_hits),
            "min_bad_rate": float(min_bad_rate),
            "flagged_keywords": len(bad_keyword_rows),
            "suggested_ban_count": len(suggested_ban_keywords),
        },
        "top_bad_keywords": bad_keyword_rows[: max(0, int(top_n))],
        "top_bad_pairs": bad_pair_rows[: max(0, int(top_n))],
        "suggested_ban_keywords": suggested_ban_keywords,
    }
