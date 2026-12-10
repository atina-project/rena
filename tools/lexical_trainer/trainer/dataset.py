"""Corpus loading, validation, deduplication, and group-aware stratified splitting."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import glob
import json
from pathlib import Path
import random
import warnings

from .config import CategorySpec, CorpusConfig
from .cpp_bridge import normalize_texts

VALID_SPLITS = ("train", "val", "test")


@dataclass
class CorpusSample:
    text: str
    labels: list[str] = field(default_factory=list)
    split: str | None = None
    lang: str | None = None
    group: str | None = None
    weight: float = 1.0
    source_file: str = ""
    is_noise_file: bool = False


@dataclass
class SplitDatasets:
    train: list[CorpusSample]
    val: list[CorpusSample]
    test: list[CorpusSample]
    stats: dict


def _parse_labels_field(raw_labels: object) -> list[str]:
    if raw_labels is None:
        return []
    if isinstance(raw_labels, list):
        out = [str(x).strip() for x in raw_labels if str(x).strip()]
    elif isinstance(raw_labels, str):
        text = raw_labels.strip()
        if not text:
            return []
        out = [part.strip() for part in text.split("|") if part.strip()]
    else:
        raise ValueError(f"Unsupported labels value: {raw_labels!r}")

    deduped: list[str] = []
    seen: set[str] = set()
    for lbl in out:
        if lbl not in seen:
            seen.add(lbl)
            deduped.append(lbl)
    return deduped


def load_corpus_file(
    path: str | Path,
    valid_categories: set[str],
    forced_split: str | None = None,
    is_noise: bool = False,
) -> list[CorpusSample]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Corpus file not found: {p}")

    samples: list[CorpusSample] = []
    suffix = p.suffix.lower()

    if suffix in (".jsonl", ".ndjson"):
        with p.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict) or "text" not in obj:
                    raise ValueError(f"Invalid JSONL record at {p}:{line_no} (missing `text`)")
                text = str(obj["text"])
                labels = [] if is_noise else _parse_labels_field(obj.get("labels"))
                for lbl in labels:
                    if lbl not in valid_categories:
                        raise ValueError(f"Unknown label {lbl!r} at {p}:{line_no}")
                split = forced_split if forced_split is not None else obj.get("split")
                if split is not None:
                    split = str(split).strip().lower()
                    if split not in VALID_SPLITS:
                        raise ValueError(f"Invalid split {split!r} at {p}:{line_no}")
                weight = float(obj.get("weight", 1.0) if obj.get("weight") is not None else 1.0)
                if weight <= 0.0:
                    raise ValueError(f"Sample weight must be > 0 at {p}:{line_no}")
                group = obj.get("group")
                samples.append(
                    CorpusSample(
                        text=text,
                        labels=labels,
                        split=split,
                        lang=str(obj["lang"]).strip() if obj.get("lang") else None,
                        group=str(group).strip() if group is not None and str(group).strip() else None,
                        weight=weight,
                        source_file=str(p),
                        is_noise_file=is_noise,
                    )
                )
    elif suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "text" not in reader.fieldnames:
                raise ValueError(f"CSV file {p} must have a `text` header column")
            for row_no, row in enumerate(reader, start=2):
                text = str(row.get("text", ""))
                labels = [] if is_noise else _parse_labels_field(row.get("labels"))
                for lbl in labels:
                    if lbl not in valid_categories:
                        raise ValueError(f"Unknown label {lbl!r} at {p}:{row_no}")
                raw_split = row.get("split")
                split = forced_split if forced_split is not None else (raw_split.strip().lower() if raw_split and raw_split.strip() else None)
                if split is not None and split not in VALID_SPLITS:
                    raise ValueError(f"Invalid split {split!r} at {p}:{row_no}")
                raw_weight = row.get("weight")
                weight = float(raw_weight) if raw_weight and raw_weight.strip() else 1.0
                if weight <= 0.0:
                    raise ValueError(f"Sample weight must be > 0 at {p}:{row_no}")
                raw_group = row.get("group")
                samples.append(
                    CorpusSample(
                        text=text,
                        labels=labels,
                        split=split,
                        lang=row.get("lang").strip() if row.get("lang") and row.get("lang").strip() else None,
                        group=raw_group.strip() if raw_group and raw_group.strip() else None,
                        weight=weight,
                        source_file=str(p),
                        is_noise_file=is_noise,
                    )
                )
    else:
        raise ValueError(f"Unsupported corpus extension {p.suffix!r} for {p} (expected .jsonl or .csv)")

    return samples


def _deduplicate_samples(
    samples: list[CorpusSample],
    extractor_bin: str | Path | None,
    threads: int,
) -> tuple[list[CorpusSample], int]:
    if not samples:
        return [], 0
    norm_texts = normalize_texts([s.text for s in samples], extractor_bin=extractor_bin, threads=threads)

    by_norm: dict[str, CorpusSample] = {}
    dropped = 0
    conflict_count = 0
    for sample, norm_t in zip(samples, norm_texts):
        if not norm_t:
            dropped += 1
            continue
        existing = by_norm.get(norm_t)
        if existing is None:
            by_norm[norm_t] = sample
        else:
            dropped += 1
            # Prefer explicitly labeled sample over unlabeled duplicate, and explicit split over auto.
            if not existing.labels and sample.labels:
                by_norm[norm_t] = sample
            elif existing.labels and sample.labels and set(existing.labels) != set(sample.labels):
                conflict_count += 1
    if conflict_count > 0:
        warnings.warn(f"Found {conflict_count} duplicate normalized texts with conflicting labels; kept first occurrence.")
    return list(by_norm.values()), dropped


def _assign_group_splits(
    unassigned: list[CorpusSample],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    norm_texts: list[str],
) -> tuple[list[CorpusSample], list[CorpusSample], list[CorpusSample]]:
    if not unassigned:
        return [], [], []

    rng = random.Random(seed)
    groups: dict[str, list[CorpusSample]] = defaultdict(list)
    for sample, norm_t in zip(unassigned, norm_texts):
        gkey = sample.group if sample.group else f"__text__:{norm_t}"
        groups[gkey].append(sample)

    # Bucket groups by stratum: primary label (first label) or "__noise__"
    strata: dict[str, list[str]] = defaultdict(list)
    for gkey, g_samples in groups.items():
        lbl_counts: Counter[str] = Counter()
        for s in g_samples:
            for lbl in s.labels:
                lbl_counts[lbl] += 1
        if lbl_counts:
            primary = sorted(lbl_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            strata[primary].append(gkey)
        else:
            strata["__noise__"].append(gkey)

    train_out: list[CorpusSample] = []
    val_out: list[CorpusSample] = []
    test_out: list[CorpusSample] = []

    for stratum in sorted(strata.keys()):
        gkeys = list(strata[stratum])
        rng.shuffle(gkeys)
        n_g = len(gkeys)
        if n_g == 1:
            n_val = 0
            n_test = 0
        elif n_g == 2:
            n_val = 1 if val_ratio > 0 else 0
            n_test = 0
        else:
            n_test = int(round(n_g * test_ratio)) if test_ratio > 0 else 0
            n_val = int(round(n_g * val_ratio)) if val_ratio > 0 else 0
            if test_ratio > 0 and n_test == 0:
                n_test = 1
            if val_ratio > 0 and n_val == 0 and (n_g - n_test) >= 2:
                n_val = 1
            while n_val + n_test >= n_g:
                if n_test >= n_val and n_test > 0:
                    n_test -= 1
                elif n_val > 0:
                    n_val -= 1
                else:
                    break

        test_keys = gkeys[:n_test]
        val_keys = gkeys[n_test : n_test + n_val]
        train_keys = gkeys[n_test + n_val :]

        for k in train_keys:
            train_out.extend(groups[k])
        for k in val_keys:
            val_out.extend(groups[k])
        for k in test_keys:
            test_out.extend(groups[k])

    return train_out, val_out, test_out


def _summarize_split(samples: list[CorpusSample], categories: list[CategorySpec]) -> dict:
    cat_counts = {c.name: 0 for c in categories}
    noise_count = 0
    multi_label_count = 0
    for s in samples:
        if not s.labels:
            noise_count += 1
        else:
            if len(s.labels) > 1:
                multi_label_count += 1
            for lbl in s.labels:
                cat_counts[lbl] += 1
    return {
        "total": len(samples),
        "labeled": len(samples) - noise_count,
        "noise": noise_count,
        "multi_label": multi_label_count,
        "per_category": cat_counts,
    }


def _expand_corpus_paths(patterns: list[str], resolve_path_fn) -> list[Path]:
    expanded: list[Path] = []
    for raw_pat in patterns:
        has_glob = any(ch in raw_pat for ch in ("*", "?", "["))
        resolved = resolve_path_fn(raw_pat)
        if has_glob:
            for m in sorted(glob.glob(str(resolved))):
                mp = Path(m)
                if mp.is_file():
                    expanded.append(mp)
        else:
            expanded.append(Path(resolved))
    return expanded


def load_and_split_corpus(
    corpus_cfg: CorpusConfig,
    categories: list[CategorySpec],
    resolve_path_fn,
    extractor_bin: str | Path | None = None,
    threads: int = 1,
) -> SplitDatasets:
    valid_names = {c.name for c in categories}
    all_samples: list[CorpusSample] = []

    for fpath in _expand_corpus_paths(corpus_cfg.files, resolve_path_fn):
        all_samples.extend(load_corpus_file(fpath, valid_names, forced_split=None, is_noise=False))
    for fpath in _expand_corpus_paths(corpus_cfg.train_files, resolve_path_fn):
        all_samples.extend(load_corpus_file(fpath, valid_names, forced_split="train", is_noise=False))
    for fpath in _expand_corpus_paths(corpus_cfg.val_files, resolve_path_fn):
        all_samples.extend(load_corpus_file(fpath, valid_names, forced_split="val", is_noise=False))
    for fpath in _expand_corpus_paths(corpus_cfg.test_files, resolve_path_fn):
        all_samples.extend(load_corpus_file(fpath, valid_names, forced_split="test", is_noise=False))
    for fpath in _expand_corpus_paths(corpus_cfg.noise_files, resolve_path_fn):
        all_samples.extend(load_corpus_file(fpath, valid_names, forced_split=None, is_noise=True))

    if not all_samples:
        raise ValueError("Loaded 0 samples from corpus configuration")

    dropped_dups = 0
    if corpus_cfg.dedup:
        all_samples, dropped_dups = _deduplicate_samples(all_samples, extractor_bin=extractor_bin, threads=threads)

    train_samples: list[CorpusSample] = []
    val_samples: list[CorpusSample] = []
    test_samples: list[CorpusSample] = []
    unassigned: list[CorpusSample] = []

    for s in all_samples:
        if s.split == "train":
            train_samples.append(s)
        elif s.split == "val":
            val_samples.append(s)
        elif s.split == "test":
            test_samples.append(s)
        else:
            unassigned.append(s)

    if unassigned:
        norm_unassigned = normalize_texts([s.text for s in unassigned], extractor_bin=extractor_bin, threads=threads)
        u_train, u_val, u_test = _assign_group_splits(
            unassigned,
            val_ratio=corpus_cfg.val_ratio,
            test_ratio=corpus_cfg.test_ratio,
            seed=corpus_cfg.seed,
            norm_texts=norm_unassigned,
        )
        train_samples.extend(u_train)
        val_samples.extend(u_val)
        test_samples.extend(u_test)

    if not train_samples:
        raise ValueError("Train split ended up empty after splitting")

    stats = {
        "dedup_dropped": dropped_dups,
        "train": _summarize_split(train_samples, categories),
        "val": _summarize_split(val_samples, categories),
        "test": _summarize_split(test_samples, categories),
    }
    return SplitDatasets(train=train_samples, val=val_samples, test=test_samples, stats=stats)
