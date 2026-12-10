"""Bridge to the C++ `rena-lexical-extractor` binary and binary RLCP/RLFX formats."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

from .config import LexicalConfigSpec

RLCP_MAGIC = b"RLCP"
RLFX_MAGIC = b"RLFX"

TF_CODE_TO_STR = {0: "binary", 1: "log", 2: "bm25", 3: "raw"}
OVERLAP_CODE_TO_STR = {0: "all", 1: "suppress_contained", 2: "leftmost_longest"}
BOUNDARY_CODE_TO_STR = {0: "none", 1: "ascii_only", 2: "auto_multilingual"}


@dataclass
class NormalizedVocabEntry:
    keyword_id: int
    keyword: str
    boundary_hint: str
    boundary_flags: int
    doc_freq: int


def find_extractor_binary(explicit_path: str | Path | None = None) -> Path:
    """Locate `rena-lexical-extractor` without relying on a single hardcoded path."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_bin = os.environ.get("RENA_LEXICAL_EXTRACTOR")
    if env_bin:
        candidates.append(Path(env_bin))

    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_root / "build" / "Release" / "rena-lexical-extractor",
            repo_root / "build" / "Debug" / "rena-lexical-extractor",
            repo_root / "build" / "rena-lexical-extractor",
        ]
    )

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    import shutil

    on_path = shutil.which("rena-lexical-extractor")
    if on_path:
        return Path(on_path)

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find executable `rena-lexical-extractor`. Checked: {searched}, and PATH. "
        "Build it with `cmake --build build --target rena-lexical-extractor` or set RENA_LEXICAL_EXTRACTOR."
    )


def write_rlcp(path: str | Path, texts: Sequence[str]) -> None:
    p = Path(path)
    with p.open("wb") as f:
        f.write(struct.pack("<4sIQ", RLCP_MAGIC, 1, len(texts)))
        for text in texts:
            raw = text.encode("utf-8")
            f.write(struct.pack("<I", len(raw)))
            if raw:
                f.write(raw)


def read_rlcp(path: str | Path) -> list[str]:
    p = Path(path)
    with p.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Truncated RLCP header in {p}")
        magic, version, n_docs = struct.unpack("<4sIQ", header)
        if magic != RLCP_MAGIC or version != 1:
            raise ValueError(f"Invalid RLCP header in {p}: magic={magic!r}, version={version}")
        docs: list[str] = []
        for _ in range(n_docs):
            len_bytes = f.read(4)
            if len(len_bytes) != 4:
                raise ValueError(f"Truncated RLCP record length in {p}")
            (byte_len,) = struct.unpack("<I", len_bytes)
            raw = f.read(byte_len) if byte_len > 0 else b""
            if len(raw) != byte_len:
                raise ValueError(f"Truncated RLCP record payload in {p}")
            docs.append(raw.decode("utf-8"))
    return docs


def read_rlfx(path: str | Path) -> tuple[sparse.csr_matrix, dict]:
    p = Path(path)
    with p.open("rb") as f:
        header = f.read(48)
        if len(header) != 48:
            raise ValueError(f"Truncated RLFX header in {p}")
        (
            magic,
            version,
            n_docs,
            n_vocab,
            nnz,
            tf_code,
            overlap_code,
            boundary_code,
            value_dtype,
            bm25_k1,
            flags,
            reserved,
        ) = struct.unpack("<4sIQQQBBBBfII", header)
        if magic != RLFX_MAGIC or version != 1 or value_dtype != 2:
            raise ValueError(f"Unsupported RLFX header in {p}: magic={magic!r}, version={version}, dtype={value_dtype}")

        indptr = np.fromfile(f, dtype="<u8", count=n_docs + 1)
        if indptr.size != n_docs + 1:
            raise ValueError(f"Truncated RLFX indptr in {p}")
        if nnz > 0:
            indices = np.fromfile(f, dtype="<u4", count=nnz)
            data = np.fromfile(f, dtype="<f8", count=nnz)
            if indices.size != nnz or data.size != nnz:
                raise ValueError(f"Truncated RLFX payload in {p}")
        else:
            indices = np.zeros(0, dtype=np.uint32)
            data = np.zeros(0, dtype=np.float64)

    mat = sparse.csr_matrix((data.astype(np.float64, copy=False), indices.astype(np.int32, copy=False), indptr.astype(np.int64, copy=False)), shape=(n_docs, n_vocab))
    meta = {
        "tf_mode": TF_CODE_TO_STR.get(tf_code, str(tf_code)),
        "overlap_mode": OVERLAP_CODE_TO_STR.get(overlap_code, str(overlap_code)),
        "boundary_mode": BOUNDARY_CODE_TO_STR.get(boundary_code, str(boundary_code)),
        "bm25_k1": float(bm25_k1),
        "flags": int(flags),
        "reserved": int(reserved),
    }
    return mat, meta


def read_vocab_norm(path: str | Path) -> list[NormalizedVocabEntry]:
    entries: list[NormalizedVocabEntry] = []
    with Path(path).open("r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return entries
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 5:
                raise ValueError(f"Invalid vocab_norm line: {line!r}")
            entries.append(
                NormalizedVocabEntry(
                    keyword_id=int(parts[0]),
                    keyword=parts[1],
                    boundary_hint=parts[2],
                    boundary_flags=int(parts[3]),
                    doc_freq=int(parts[4]),
                )
            )
    return entries


def _run_extractor(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Extractor command failed ({proc.returncode}): {' '.join(cmd)}\nstderr: {proc.stderr}")


def normalize_texts(
    texts: Sequence[str],
    extractor_bin: str | Path | None = None,
    threads: int = 1,
) -> list[str]:
    if not texts:
        return []
    bin_path = find_extractor_binary(extractor_bin)
    with tempfile.TemporaryDirectory(prefix="rena_lex_norm_") as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "input.rlcp"
        out_path = tmp / "output.rlcp"
        write_rlcp(in_path, texts)
        cmd = [
            str(bin_path),
            "normalize",
            "--input",
            str(in_path),
            "--input-format",
            "bin",
            "--output",
            str(out_path),
            "--output-format",
            "bin",
            "--threads",
            str(max(1, threads)),
        ]
        _run_extractor(cmd)
        return read_rlcp(out_path)


def extract_features(
    vocab_items: Iterable[tuple[str, str]] | Iterable[str],
    texts: Sequence[str],
    lexical_cfg: LexicalConfigSpec,
    extractor_bin: str | Path | None = None,
    threads: int = 1,
    already_normalized: bool = False,
) -> tuple[sparse.csr_matrix, list[NormalizedVocabEntry]]:
    """Invoke C++ `rena-lexical-extractor` for zero-drift CSR feature extraction."""
    bin_path = find_extractor_binary(extractor_bin)
    norm_items: list[tuple[str, str]] = []
    for item in vocab_items:
        if isinstance(item, str):
            norm_items.append((item, "AUTO"))
        else:
            norm_items.append((item[0], item[1]))

    with tempfile.TemporaryDirectory(prefix="rena_lex_ext_") as tmpdir:
        tmp = Path(tmpdir)
        vocab_path = tmp / "vocab.tsv"
        corpus_path = tmp / "corpus.rlcp"
        out_matrix_path = tmp / "features.rlfx"
        out_vocab_path = tmp / "vocab_norm.tsv"

        with vocab_path.open("w", encoding="utf-8") as vf:
            for kw, hint in norm_items:
                clean_kw = kw.replace("\t", " ").replace("\r", " ").replace("\n", " ")
                if clean_kw:
                    vf.write(f"{clean_kw}\t{hint}\n")

        write_rlcp(corpus_path, texts)
        cmd = [
            str(bin_path),
            "extract",
            "--vocab",
            str(vocab_path),
            "--corpus",
            str(corpus_path),
            "--corpus-format",
            "bin",
            "--out-matrix",
            str(out_matrix_path),
            "--out-vocab",
            str(out_vocab_path),
            "--out-format",
            "csr_bin",
            "--tf",
            lexical_cfg.tf_mode,
            "--bm25-k1",
            str(lexical_cfg.bm25_k1),
            "--overlap",
            lexical_cfg.overlap_mode,
            "--boundary",
            lexical_cfg.boundary_mode,
            "--automaton",
            lexical_cfg.automaton,
            "--threads",
            str(max(1, threads)),
        ]
        if already_normalized:
            cmd.append("--already-normalized")

        _run_extractor(cmd)
        mat, _ = read_rlfx(out_matrix_path)
        vocab_norm = read_vocab_norm(out_vocab_path)
        return mat, vocab_norm
