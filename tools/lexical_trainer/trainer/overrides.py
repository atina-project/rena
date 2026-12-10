"""Declarative human override patch layer for trained lexical weight tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import VALID_BOUNDARY_HINTS, CategorySpec
from .cpp_bridge import normalize_texts

ZERO_WEIGHT_EPS = 1e-6


@dataclass
class OverridesSpec:
    ban_keywords: list[str]
    keyword_overrides: list[dict[str, Any]]
    bias_overrides: dict[str, dict[str, float]]


def load_overrides(path: str | Path) -> OverridesSpec:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Overrides file {p} must be a mapping")
    ban_keywords = [str(k) for k in (raw.get("ban_keywords") or [])]
    keyword_overrides = list(raw.get("keyword_overrides") or [])
    bias_overrides = dict(raw.get("bias_overrides") or {})
    return OverridesSpec(
        ban_keywords=ban_keywords,
        keyword_overrides=keyword_overrides,
        bias_overrides=bias_overrides,
    )


def apply_overrides(
    vocab_keywords: list[str],
    vocab_hints: list[str],
    weights_matrix,
    biases,
    categories: list[CategorySpec],
    overrides: OverridesSpec,
    extractor_bin: str | Path | None = None,
    threads: int = 1,
) -> tuple[list[str], list[str], Any, Any]:
    """Apply ban_keywords, keyword_overrides, and bias_overrides onto fitted weights."""
    import numpy as np

    cat_to_idx = {c.name: i for i, c in enumerate(categories)}
    n_cats = len(categories)

    kw_map: dict[str, tuple[str, np.ndarray]] = {}
    for idx, (kw, hint) in enumerate(zip(vocab_keywords, vocab_hints)):
        kw_map[kw] = (hint, weights_matrix[idx].astype(np.float64, copy=True))

    # 1. Ban keywords
    if overrides.ban_keywords:
        norm_banned = normalize_texts(overrides.ban_keywords, extractor_bin=extractor_bin, threads=threads)
        for bkw in norm_banned:
            if bkw:
                kw_map.pop(bkw, None)

    # 2. Keyword overrides (set / add / boundary_hint)
    if overrides.keyword_overrides:
        raw_kws = [str(entry["keyword"]) for entry in overrides.keyword_overrides]
        norm_kws = normalize_texts(raw_kws, extractor_bin=extractor_bin, threads=threads)
        for entry, norm_kw in zip(overrides.keyword_overrides, norm_kws):
            if not norm_kw:
                continue
            hint = entry.get("boundary_hint")
            if hint is not None and str(hint) not in VALID_BOUNDARY_HINTS:
                raise ValueError(f"Invalid boundary_hint {hint!r} in overrides for {norm_kw!r}")

            if norm_kw in kw_map:
                cur_hint, cur_vec = kw_map[norm_kw]
            else:
                cur_hint, cur_vec = ("AUTO", np.zeros(n_cats, dtype=np.float64))

            if hint is not None:
                cur_hint = str(hint)

            if "weights" in entry and entry["weights"] is not None:
                for cname, val in entry["weights"].items():
                    if cname not in cat_to_idx:
                        raise ValueError(f"Unknown category {cname!r} in keyword_overrides for {norm_kw!r}")
                    cur_vec[cat_to_idx[cname]] = float(val)

            if "add_weights" in entry and entry["add_weights"] is not None:
                for cname, val in entry["add_weights"].items():
                    if cname not in cat_to_idx:
                        raise ValueError(f"Unknown category {cname!r} in keyword_overrides for {norm_kw!r}")
                    cur_vec[cat_to_idx[cname]] += float(val)

            cur_vec[np.abs(cur_vec) < ZERO_WEIGHT_EPS] = 0.0
            if np.any(cur_vec != 0.0):
                kw_map[norm_kw] = (cur_hint, cur_vec)
            else:
                kw_map.pop(norm_kw, None)

    # 3. Bias overrides
    out_biases = np.array(biases, dtype=np.float64, copy=True)
    for cname, spec in overrides.bias_overrides.items():
        if cname not in cat_to_idx:
            raise ValueError(f"Unknown category {cname!r} in bias_overrides")
        cidx = cat_to_idx[cname]
        if not isinstance(spec, dict):
            out_biases[cidx] = float(spec)
        else:
            if "set" in spec and spec["set"] is not None:
                out_biases[cidx] = float(spec["set"])
            if "delta" in spec and spec["delta"] is not None:
                out_biases[cidx] += float(spec["delta"])

    sorted_kws = sorted(kw_map.keys())
    out_hints = [kw_map[k][0] for k in sorted_kws]
    if sorted_kws:
        out_weights = np.vstack([kw_map[k][1] for k in sorted_kws])
    else:
        out_weights = np.zeros((0, n_cats), dtype=np.float64)

    return sorted_kws, out_hints, out_weights, out_biases
