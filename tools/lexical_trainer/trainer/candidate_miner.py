"""Multilingual short-text candidate keyword mining using C++-normalized text."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Sequence

import jieba
import numpy as np
from scipy import sparse

from .config import CategorySpec, MiningConfig
from .cpp_bridge import normalize_texts
from .dataset import CorpusSample

# Silence jieba startup logs on import/use where possible.
jieba.setLogLevel(20)

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
KATAKANA_RUN_RE = re.compile(r"[\u30a1-\u30fa\u30fc]+")
JP_MIXED_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3041-\u30ff]+")
HANGUL_RUN_RE = re.compile(r"[\uac00-\ud7af]+")
# Space-delimited Unicode word scripts aligned with word_boundary.cpp (excludes U+00D7, U+00F7).
WORD_RUN_RE = re.compile(
    r"[0-9A-Za-z_\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02AF"
    r"\u0370-\u03FF\u0400-\u052F\u0591-\u05F4\u0620-\u06FF\u0900-\u0DFF\u1E00-\u1EFF]+"
)

MINIMAL_STOPWORDS = {
    # Chinese function words
    "的", "了", "和", "与", "及", "在", "是", "有", "为", "于", "对", "把", "被",
    "给", "向", "从", "到", "这", "那", "个", "一", "啊", "呢", "吧", "吗", "哦",
    "哈哈", "好的",
    # Japanese particles/auxiliaries
    "の", "に", "は", "を", "が", "と", "で", "も", "へ", "から", "まで", "より",
    "です", "ます", "する", "した",
    # English function words
    "the", "and", "for", "with", "from", "this", "that", "are", "was", "were",
    "you", "your", "our", "to", "of", "in", "on", "at", "by", "as", "is",
    "it", "be", "or", "an",
    # German function words (never include brands like dm, db, bp)
    "der", "die", "das", "und", "für", "mit", "von", "auf", "aus", "bei",
    "zum", "zur", "ein", "eine", "einer", "eines", "den", "dem", "des",
    "im", "am", "um", "zu", "in",
    # French function words
    "les", "des", "pour", "avec", "dans", "sur", "par", "une", "est", "aux",
    # Spanish / Portuguese / Italian function words
    "los", "las", "del", "por", "para", "con", "una", "dos", "das", "per",
    "con", "della", "delle",
}


def _extract_doc_candidates(norm_text: str, cfg: MiningConfig) -> set[str]:
    terms: set[str] = set()
    if not norm_text:
        return terms

    # 1. Hanzi / Chinese runs: jieba search-mode tokens + contiguous character n-grams
    for match in CJK_RUN_RE.finditer(norm_text):
        run = match.group(0)
        run_len = len(run)
        if cfg.use_jieba and run_len >= 2:
            for tok in jieba.cut_for_search(run):
                tok = tok.strip()
                if len(tok) >= cfg.min_keyword_chars and tok not in MINIMAL_STOPWORDS:
                    terms.add(tok)
        max_n = min(cfg.cjk_ngram_max, run_len)
        for n in range(cfg.cjk_ngram_min, max_n + 1):
            if n < cfg.min_keyword_chars:
                continue
            for i in range(0, run_len - n + 1):
                gram = run[i : i + n]
                if gram not in MINIMAL_STOPWORDS:
                    terms.add(gram)

    # 2. Japanese Katakana words (e.g. スターバックス, タクシー, ホテル) + n-grams
    for match in KATAKANA_RUN_RE.finditer(norm_text):
        run = match.group(0)
        run_len = len(run)
        if run_len >= cfg.min_keyword_chars and run not in MINIMAL_STOPWORDS:
            terms.add(run)
        max_n = min(cfg.cjk_ngram_max, run_len)
        for n in range(cfg.cjk_ngram_min, max_n + 1):
            if n < cfg.min_keyword_chars:
                continue
            for i in range(0, run_len - n + 1):
                gram = run[i : i + n]
                if gram not in MINIMAL_STOPWORDS:
                    terms.add(gram)

    # 3. Japanese mixed Kanji + Kana runs (e.g. くら寿司, すき家, みずほ銀行)
    for match in JP_MIXED_RUN_RE.finditer(norm_text):
        run = match.group(0)
        run_len = len(run)
        max_n = min(cfg.cjk_ngram_max, run_len)
        for n in range(cfg.cjk_ngram_min, max_n + 1):
            if n < cfg.min_keyword_chars:
                continue
            for i in range(0, run_len - n + 1):
                gram = run[i : i + n]
                if gram not in MINIMAL_STOPWORDS:
                    terms.add(gram)

    # 4. Korean Hangul words (e.g. 스타벅스, 약국, 병원) + n-grams
    for match in HANGUL_RUN_RE.finditer(norm_text):
        run = match.group(0)
        run_len = len(run)
        if run_len >= cfg.min_keyword_chars and run not in MINIMAL_STOPWORDS:
            terms.add(run)
        max_n = min(cfg.cjk_ngram_max, run_len)
        for n in range(cfg.cjk_ngram_min, max_n + 1):
            if n < cfg.min_keyword_chars:
                continue
            for i in range(0, run_len - n + 1):
                gram = run[i : i + n]
                if gram not in MINIMAL_STOPWORDS:
                    terms.add(gram)

    # 5. Space-delimited Unicode word scripts (Latin/DE/FR/ES/PT/IT/PL/TR, Cyrillic, Arabic, Greek, Indic)
    word_tokens = [m.group(0) for m in WORD_RUN_RE.finditer(norm_text)]
    for tok in word_tokens:
        if len(tok) < cfg.min_keyword_chars:
            continue
        if tok.isdigit():
            continue
        if tok.lower() in MINIMAL_STOPWORDS:
            continue
        terms.add(tok)

    if cfg.latin_ngram_max >= 2 and len(word_tokens) >= 2:
        for i in range(len(word_tokens) - 1):
            t1, t2 = word_tokens[i], word_tokens[i + 1]
            if t1.isdigit() or t2.isdigit():
                continue
            if t1.lower() in MINIMAL_STOPWORDS and t2.lower() in MINIMAL_STOPWORDS:
                continue
            phrase = f"{t1} {t2}"
            if len(phrase) >= cfg.min_keyword_chars:
                terms.add(phrase)

    return terms


def _signed_llr(n11: np.ndarray, n10: np.ndarray, n01: np.ndarray, n00: np.ndarray) -> np.ndarray:
    """Vectorized 2x2 log-likelihood ratio (G-test) signed by positive/negative correlation."""
    n = n11 + n10 + n01 + n00
    eps = 1e-12
    row1 = n11 + n10
    row0 = n01 + n00
    col1 = n11 + n01
    col0 = n10 + n00

    e11 = (row1 * col1) / np.maximum(n, eps)
    e10 = (row1 * col0) / np.maximum(n, eps)
    e01 = (row0 * col1) / np.maximum(n, eps)
    e00 = (row0 * col0) / np.maximum(n, eps)

    def term(obs: np.ndarray, exp: np.ndarray) -> np.ndarray:
        out = np.zeros_like(obs, dtype=np.float64)
        mask = (obs > 0) & (exp > 0)
        out[mask] = obs[mask] * np.log(obs[mask] / exp[mask])
        return out

    g2 = 2.0 * (term(n11, e11) + term(n10, e10) + term(n01, e01) + term(n00, e00))
    sign = np.where(n11 * n00 >= n10 * n01, 1.0, -1.0)
    return g2 * sign


def _signed_chi2(n11: np.ndarray, n10: np.ndarray, n01: np.ndarray, n00: np.ndarray) -> np.ndarray:
    n = n11 + n10 + n01 + n00
    denom = (n11 + n01) * (n10 + n00) * (n11 + n10) * (n01 + n00)
    diff = n11 * n00 - n10 * n01
    chi2 = np.zeros_like(n, dtype=np.float64)
    mask = denom > 0
    chi2[mask] = (n[mask] * (diff[mask] ** 2)) / denom[mask]
    sign = np.where(diff >= 0, 1.0, -1.0)
    return chi2 * sign


def mine_candidates(
    train_samples: Sequence[CorpusSample],
    categories: list[CategorySpec],
    cfg: MiningConfig,
    extractor_bin: str | None = None,
    threads: int = 1,
    ban_keywords: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Mine candidate keywords and boundary hints from training samples (including noise)."""
    n_docs = len(train_samples)
    if n_docs == 0:
        return []

    norm_banned: set[str] = set()
    if ban_keywords:
        raw_bans = [str(k).strip() for k in ban_keywords if str(k).strip()]
        if raw_bans:
            norm_banned = {
                nk for nk in normalize_texts(raw_bans, extractor_bin=extractor_bin, threads=threads) if nk
            }

    norm_texts = normalize_texts([s.text for s in train_samples], extractor_bin=extractor_bin, threads=threads)

    term_to_id: dict[str, int] = {}
    id_to_term: list[str] = []
    indptr = [0]
    indices: list[int] = []

    for norm_text in norm_texts:
        doc_terms = _extract_doc_candidates(norm_text, cfg)
        for t in doc_terms:
            if t in norm_banned:
                continue
            tid = term_to_id.get(t)
            if tid is None:
                tid = len(id_to_term)
                term_to_id[t] = tid
                id_to_term.append(t)
            indices.append(tid)
        indptr.append(len(indices))

    selected_terms: dict[str, str] = {}

    if id_to_term:
        data = np.ones(len(indices), dtype=np.float64)
        x_bin = sparse.csr_matrix(
            (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
            shape=(n_docs, len(id_to_term)),
        )
        df = np.asarray(x_bin.sum(axis=0)).ravel()
        max_df = max(cfg.min_df, int(np.floor(n_docs * cfg.max_df_ratio)))
        keep_mask = (df >= cfg.min_df) & (df <= max_df)
        keep_ids = np.flatnonzero(keep_mask)

        if keep_ids.size > 0:
            x_kept = x_bin[:, keep_ids]
            df_kept = df[keep_ids]
            kept_terms = [id_to_term[int(i)] for i in keep_ids]

            cat_names = [c.name for c in categories]
            cat_idx = {name: idx for idx, name in enumerate(cat_names)}
            y_mat = np.zeros((n_docs, len(categories)), dtype=np.float64)
            for row_idx, sample in enumerate(train_samples):
                for lbl in sample.labels:
                    y_mat[row_idx, cat_idx[lbl]] = 1.0

            term_best_score: dict[str, float] = defaultdict(float)

            for c_idx in range(len(categories)):
                y_c = y_mat[:, c_idx]
                n_pos = float(y_c.sum())
                n_neg = float(n_docs) - n_pos
                if n_pos <= 0.0 or n_neg <= 0.0:
                    continue

                n11 = np.asarray(x_kept.T @ y_c).ravel()
                n10 = df_kept - n11
                n01 = n_pos - n11
                n00 = n_neg - n10

                if cfg.metric == "chi2":
                    scores = _signed_chi2(n11, n10, n01, n00)
                else:
                    scores = _signed_llr(n11, n10, n01, n00)

                abs_scores = np.abs(scores)
                # Rank by positive evidence first plus strong negative discriminators
                k_take = min(cfg.top_k_per_category, abs_scores.size)
                top_local = np.argpartition(-abs_scores, k_take - 1)[:k_take]
                for local_idx in top_local:
                    sc = float(abs_scores[local_idx])
                    if sc <= 0.0:
                        continue
                    term = kept_terms[int(local_idx)]
                    if sc > term_best_score[term]:
                        term_best_score[term] = sc

            ranked_terms = sorted(term_best_score.items(), key=lambda kv: (-kv[1], kv[0]))
            for term, _ in ranked_terms[: cfg.max_total_candidates]:
                selected_terms[term] = "AUTO"

    # Merge explicit seed keywords (preserving optional explicit boundary hints)
    seed_items: list[tuple[str, str]] = []
    for _, entries in cfg.seed_keywords.items():
        for entry in entries:
            if isinstance(entry, str):
                seed_items.append((entry, "AUTO"))
            elif isinstance(entry, dict) and entry.get("keyword"):
                seed_items.append((str(entry["keyword"]), str(entry.get("boundary_hint", "AUTO"))))

    if seed_items:
        norm_seeds = normalize_texts([kw for kw, _ in seed_items], extractor_bin=extractor_bin, threads=threads)
        for norm_kw, (_, hint) in zip(norm_seeds, seed_items):
            if norm_kw and norm_kw not in norm_banned:
                if norm_kw not in selected_terms or selected_terms[norm_kw] == "AUTO":
                    selected_terms[norm_kw] = hint

    return sorted(selected_terms.items(), key=lambda kv: kv[0])
