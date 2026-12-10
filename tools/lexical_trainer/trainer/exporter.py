"""Export and round-trip loader for jsonl, csv, and compact binary (RLWT) weight tables."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any
import zlib

from .config import CategorySpec, LexicalConfigSpec

RLWT_MAGIC = b"RLWT"
FORMAT_VERSION = 1
NORMALIZER_NAME = "basic_text_normalizer"
NORMALIZER_ID = 1

TF_STR_TO_CODE = {"binary": 0, "log": 1, "bm25": 2, "raw": 3}
TF_CODE_TO_STR = {v: k for k, v in TF_STR_TO_CODE.items()}

OVERLAP_STR_TO_CODE = {"all": 0, "suppress_contained": 1, "leftmost_longest": 2}
OVERLAP_CODE_TO_STR = {v: k for k, v in OVERLAP_STR_TO_CODE.items()}

BOUNDARY_STR_TO_CODE = {"none": 0, "ascii_only": 1, "auto_multilingual": 2}
BOUNDARY_CODE_TO_STR = {v: k for k, v in BOUNDARY_STR_TO_CODE.items()}

SCORING_STR_TO_CODE = {"sigmoid": 0, "softmax": 1}
SCORING_CODE_TO_STR = {v: k for k, v in SCORING_STR_TO_CODE.items()}

AUTOMATON_STR_TO_CODE = {"double_array": 0, "dense_dfa": 1}
AUTOMATON_CODE_TO_STR = {v: k for k, v in AUTOMATON_STR_TO_CODE.items()}

HINT_STR_TO_CODE = {"AUTO": 0, "NONE": 1, "LEFT_ONLY": 2, "RIGHT_ONLY": 3, "BOTH": 4}
HINT_CODE_TO_STR = {v: k for k, v in HINT_STR_TO_CODE.items()}


@dataclass
class CategoryRecord:
    id: int
    name: str
    description: str
    prompt: str
    bias: float


@dataclass
class KeywordPosting:
    category_id: int
    category: str
    weight: float


@dataclass
class KeywordRecord:
    keyword: str
    boundary_hint: str
    weights: list[KeywordPosting]


@dataclass
class WeightTableArtifact:
    lexical_config: LexicalConfigSpec
    categories: list[CategoryRecord]
    keywords: list[KeywordRecord]
    format_version: int = FORMAT_VERSION
    normalizer: str = NORMALIZER_NAME
    normalizer_version: int = 1
    training_meta: dict[str, Any] = field(default_factory=dict)

    def to_category_specs(self) -> list[CategorySpec]:
        return [
            CategorySpec(name=c.name, description=c.description, prompt=c.prompt)
            for c in self.categories
        ]


def build_artifact(
    lexical_cfg: LexicalConfigSpec,
    categories: list[CategorySpec],
    biases,
    keywords: list[str],
    boundary_hints: list[str],
    weights_matrix,
    training_meta: dict[str, Any] | None = None,
) -> WeightTableArtifact:
    cat_records = [
        CategoryRecord(
            id=idx,
            name=c.name,
            description=c.description,
            prompt=c.prompt,
            bias=float(biases[idx]),
        )
        for idx, c in enumerate(categories)
    ]

    kw_records: list[KeywordRecord] = []
    for k_idx, (kw, hint) in enumerate(zip(keywords, boundary_hints)):
        postings: list[KeywordPosting] = []
        row = weights_matrix[k_idx]
        for c_idx, c in enumerate(categories):
            w = float(row[c_idx])
            if abs(w) >= 1e-6:
                postings.append(KeywordPosting(category_id=c_idx, category=c.name, weight=w))
        if postings:
            kw_records.append(KeywordRecord(keyword=kw, boundary_hint=hint, weights=postings))

    return WeightTableArtifact(
        lexical_config=lexical_cfg,
        categories=cat_records,
        keywords=kw_records,
        training_meta=dict(training_meta or {}),
    )


def _header_dict(artifact: WeightTableArtifact) -> dict[str, Any]:
    cfg = artifact.lexical_config
    return {
        "type": "header",
        "format_version": artifact.format_version,
        "normalizer": artifact.normalizer,
        "normalizer_version": artifact.normalizer_version,
        "lexical_config": {
            "tf_mode": cfg.tf_mode,
            "bm25_k1": float(cfg.bm25_k1),
            "overlap_mode": cfg.overlap_mode,
            "boundary_mode": cfg.boundary_mode,
            "scoring_mode": cfg.scoring_mode,
            "softmax_temperature": float(cfg.softmax_temperature),
            "default_bias": float(cfg.default_bias),
            "automaton": cfg.automaton,
        },
        "training_meta": artifact.training_meta,
    }


def _cfg_from_dict(d: dict[str, Any]) -> LexicalConfigSpec:
    cfg = LexicalConfigSpec(
        tf_mode=str(d["tf_mode"]),
        bm25_k1=float(d["bm25_k1"]),
        overlap_mode=str(d["overlap_mode"]),
        boundary_mode=str(d["boundary_mode"]),
        scoring_mode=str(d["scoring_mode"]),
        softmax_temperature=float(d["softmax_temperature"]),
        default_bias=float(d["default_bias"]),
        automaton=str(d["automaton"]),
    )
    cfg.validate()
    return cfg


def write_jsonl(artifact: WeightTableArtifact, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        f.write(json.dumps(_header_dict(artifact), ensure_ascii=False) + "\n")
        for c in artifact.categories:
            f.write(
                json.dumps(
                    {
                        "type": "category",
                        "id": c.id,
                        "name": c.name,
                        "description": c.description,
                        "prompt": c.prompt,
                        "bias": float(c.bias),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        for kw in artifact.keywords:
            f.write(
                json.dumps(
                    {
                        "type": "keyword",
                        "keyword": kw.keyword,
                        "boundary_hint": kw.boundary_hint,
                        "weights": [
                            {"category": pw.category, "weight": float(pw.weight)}
                            for pw in kw.weights
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return p


def read_jsonl(path: str | Path) -> WeightTableArtifact:
    p = Path(path)
    header: dict[str, Any] | None = None
    categories: list[CategoryRecord] = []
    raw_keywords: list[dict[str, Any]] = []

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rtype = obj.get("type")
            if rtype == "header":
                header = obj
            elif rtype == "category":
                categories.append(
                    CategoryRecord(
                        id=int(obj["id"]),
                        name=str(obj["name"]),
                        description=str(obj.get("description", "")),
                        prompt=str(obj.get("prompt", "")),
                        bias=float(obj["bias"]),
                    )
                )
            elif rtype == "keyword":
                raw_keywords.append(obj)
            else:
                raise ValueError(f"Unknown JSONL record type {rtype!r} in {p}")

    if header is None:
        raise ValueError(f"Missing header record in {p}")

    categories.sort(key=lambda c: c.id)
    name_to_id = {c.name: c.id for c in categories}
    keywords: list[KeywordRecord] = []
    for obj in raw_keywords:
        postings = [
            KeywordPosting(
                category_id=name_to_id[str(pw["category"])],
                category=str(pw["category"]),
                weight=float(pw["weight"]),
            )
            for pw in obj["weights"]
        ]
        keywords.append(
            KeywordRecord(
                keyword=str(obj["keyword"]),
                boundary_hint=str(obj["boundary_hint"]),
                weights=postings,
            )
        )

    return WeightTableArtifact(
        format_version=int(header["format_version"]),
        normalizer=str(header["normalizer"]),
        normalizer_version=int(header["normalizer_version"]),
        lexical_config=_cfg_from_dict(header["lexical_config"]),
        training_meta=dict(header.get("training_meta", {})),
        categories=categories,
        keywords=keywords,
    )


def write_csv(artifact: WeightTableArtifact, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(["record_type", "col1", "col2", "col3", "col4", "col5"])
        writer.writerow(["meta", "header", json.dumps(_header_dict(artifact), ensure_ascii=False), "", "", ""])
        for c in artifact.categories:
            writer.writerow(["category", str(c.id), c.name, f"{c.bias:.8g}", c.description, c.prompt])
        for kw in artifact.keywords:
            for pw in kw.weights:
                writer.writerow(["weight", kw.keyword, kw.boundary_hint, pw.category, f"{pw.weight:.8g}", ""])
    return p


def read_csv(path: str | Path) -> WeightTableArtifact:
    p = Path(path)
    header: dict[str, Any] | None = None
    categories: list[CategoryRecord] = []
    kw_order: list[str] = []
    kw_hints: dict[str, str] = {}
    kw_postings: dict[str, list[tuple[str, float]]] = {}

    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader, None)
        if columns is None or columns[0] != "record_type":
            raise ValueError(f"Invalid CSV header in {p}")
        for row in reader:
            if not row:
                continue
            rtype = row[0]
            if rtype == "meta" and row[1] == "header":
                header = json.loads(row[2])
            elif rtype == "category":
                categories.append(
                    CategoryRecord(
                        id=int(row[1]),
                        name=row[2],
                        bias=float(row[3]),
                        description=row[4],
                        prompt=row[5],
                    )
                )
            elif rtype == "weight":
                kw = row[1]
                hint = row[2]
                cname = row[3]
                weight = float(row[4])
                if kw not in kw_postings:
                    kw_order.append(kw)
                    kw_hints[kw] = hint
                    kw_postings[kw] = []
                kw_postings[kw].append((cname, weight))
            else:
                raise ValueError(f"Unknown CSV record_type {rtype!r} in {p}")

    if header is None:
        raise ValueError(f"Missing meta header row in {p}")

    categories.sort(key=lambda c: c.id)
    name_to_id = {c.name: c.id for c in categories}
    keywords = [
        KeywordRecord(
            keyword=kw,
            boundary_hint=kw_hints[kw],
            weights=[
                KeywordPosting(category_id=name_to_id[cname], category=cname, weight=w)
                for cname, w in kw_postings[kw]
            ],
        )
        for kw in kw_order
    ]

    return WeightTableArtifact(
        format_version=int(header["format_version"]),
        normalizer=str(header["normalizer"]),
        normalizer_version=int(header["normalizer_version"]),
        lexical_config=_cfg_from_dict(header["lexical_config"]),
        training_meta=dict(header.get("training_meta", {})),
        categories=categories,
        keywords=keywords,
    )


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _unpack_str(buf: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    s = buf[offset : offset + length].decode("utf-8")
    return s, offset + length


def write_bin(artifact: WeightTableArtifact, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = artifact.lexical_config

    meta_payload = json.dumps(
        {
            "normalizer": artifact.normalizer,
            "normalizer_version": artifact.normalizer_version,
            "training_meta": artifact.training_meta,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    n_weights = sum(len(kw.weights) for kw in artifact.keywords)
    header = struct.pack(
        "<4sHBBBBBBfffIIIIII",
        RLWT_MAGIC,
        artifact.format_version,
        TF_STR_TO_CODE[cfg.tf_mode],
        OVERLAP_STR_TO_CODE[cfg.overlap_mode],
        BOUNDARY_STR_TO_CODE[cfg.boundary_mode],
        SCORING_STR_TO_CODE[cfg.scoring_mode],
        AUTOMATON_STR_TO_CODE[cfg.automaton],
        NORMALIZER_ID,
        float(cfg.default_bias),
        float(cfg.bm25_k1),
        float(cfg.softmax_temperature),
        len(artifact.categories),
        len(artifact.keywords),
        n_weights,
        len(meta_payload),
        0,
        0,
    )
    assert len(header) == 48

    chunks = [header, meta_payload]
    for c in artifact.categories:
        chunks.append(struct.pack("<f", float(c.bias)))
        chunks.append(_pack_str(c.name))
        chunks.append(_pack_str(c.description))
        chunks.append(_pack_str(c.prompt))

    for kw in artifact.keywords:
        kw_bytes = kw.keyword.encode("utf-8")
        chunks.append(
            struct.pack(
                "<IBH",
                len(kw_bytes),
                HINT_STR_TO_CODE[kw.boundary_hint],
                len(kw.weights),
            )
        )
        chunks.append(kw_bytes)
        for pw in kw.weights:
            chunks.append(struct.pack("<If", pw.category_id, float(pw.weight)))

    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    with p.open("wb") as f:
        f.write(body)
        f.write(struct.pack("<I", crc))
    return p


def read_bin(path: str | Path) -> WeightTableArtifact:
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 52:
        raise ValueError(f"Truncated RLWT binary file: {p}")

    body = raw[:-4]
    (expected_crc,) = struct.unpack_from("<I", raw, len(raw) - 4)
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"CRC32 mismatch in {p}: expected {expected_crc:#x}, got {actual_crc:#x}")

    (
        magic,
        format_version,
        tf_code,
        overlap_code,
        boundary_code,
        scoring_code,
        automaton_code,
        normalizer_id,
        default_bias,
        bm25_k1,
        softmax_temp,
        n_categories,
        n_keywords,
        n_weights,
        meta_len,
        _flags,
        _reserved,
    ) = struct.unpack_from("<4sHBBBBBBfffIIIIII", body, 0)

    if magic != RLWT_MAGIC or format_version != FORMAT_VERSION:
        raise ValueError(f"Invalid RLWT header in {p}: magic={magic!r}, version={format_version}")
    if normalizer_id != NORMALIZER_ID:
        raise ValueError(f"Unsupported normalizer_id={normalizer_id} in {p}")

    offset = 48
    meta_obj = json.loads(body[offset : offset + meta_len].decode("utf-8"))
    offset += meta_len

    categories: list[CategoryRecord] = []
    for cid in range(n_categories):
        (bias,) = struct.unpack_from("<f", body, offset)
        offset += 4
        name, offset = _unpack_str(body, offset)
        description, offset = _unpack_str(body, offset)
        prompt, offset = _unpack_str(body, offset)
        categories.append(CategoryRecord(id=cid, name=name, description=description, prompt=prompt, bias=float(bias)))

    keywords: list[KeywordRecord] = []
    parsed_weights = 0
    for _ in range(n_keywords):
        kw_len, hint_code, w_count = struct.unpack_from("<IBH", body, offset)
        offset += 7
        kw_str = body[offset : offset + kw_len].decode("utf-8")
        offset += kw_len
        postings: list[KeywordPosting] = []
        for _ in range(w_count):
            cid, w = struct.unpack_from("<If", body, offset)
            offset += 8
            postings.append(KeywordPosting(category_id=cid, category=categories[cid].name, weight=float(w)))
            parsed_weights += 1
        keywords.append(KeywordRecord(keyword=kw_str, boundary_hint=HINT_CODE_TO_STR[hint_code], weights=postings))

    if parsed_weights != n_weights or offset != len(body):
        raise ValueError(f"Corrupted RLWT section lengths in {p}")

    cfg = LexicalConfigSpec(
        tf_mode=TF_CODE_TO_STR[tf_code],
        bm25_k1=float(bm25_k1),
        overlap_mode=OVERLAP_CODE_TO_STR[overlap_code],
        boundary_mode=BOUNDARY_CODE_TO_STR[boundary_code],
        scoring_mode=SCORING_CODE_TO_STR[scoring_code],
        softmax_temperature=float(softmax_temp),
        default_bias=float(default_bias),
        automaton=AUTOMATON_CODE_TO_STR[automaton_code],
    )
    return WeightTableArtifact(
        format_version=format_version,
        normalizer=str(meta_obj.get("normalizer", NORMALIZER_NAME)),
        normalizer_version=int(meta_obj.get("normalizer_version", 1)),
        lexical_config=cfg,
        training_meta=dict(meta_obj.get("training_meta", {})),
        categories=categories,
        keywords=keywords,
    )


def save_weight_table(artifact: WeightTableArtifact, out_dir: str | Path, prefix: str, fmt: str) -> Path:
    out_base = Path(out_dir)
    if fmt == "jsonl":
        return write_jsonl(artifact, out_base / f"{prefix}.jsonl")
    if fmt == "csv":
        return write_csv(artifact, out_base / f"{prefix}.csv")
    if fmt == "bin":
        return write_bin(artifact, out_base / f"{prefix}.rlwt")
    raise ValueError(f"Unsupported export format: {fmt!r}")


def load_weight_table(path: str | Path) -> WeightTableArtifact:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return read_jsonl(p)
    if suffix == ".csv":
        return read_csv(p)
    if suffix in (".rlwt", ".bin"):
        return read_bin(p)
    raise ValueError(f"Cannot infer weight table format from extension: {p.suffix!r}")
