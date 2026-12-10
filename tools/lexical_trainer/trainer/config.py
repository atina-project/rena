"""Configuration schemas and YAML/JSON loaders for lexical_trainer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import yaml

VALID_TF_MODES = ("binary", "log", "bm25", "raw")
VALID_OVERLAP_MODES = ("all", "suppress_contained", "leftmost_longest")
VALID_BOUNDARY_MODES = ("none", "ascii_only", "auto_multilingual")
VALID_BOUNDARY_HINTS = ("AUTO", "NONE", "LEFT_ONLY", "RIGHT_ONLY", "BOTH")
VALID_SCORING_MODES = ("sigmoid", "softmax")
VALID_AUTOMATA = ("double_array", "dense_dfa")
VALID_REGULARIZATIONS = ("l1", "elasticnet", "l2")
VALID_BIAS_STRATEGIES = ("auto_fit", "prior_calibrated", "precision_targeted", "fixed")
VALID_MINING_METRICS = ("llr", "chi2")
VALID_EXPORT_FORMATS = ("jsonl", "csv", "bin")


@dataclass
class CategorySpec:
    name: str
    description: str = ""
    prompt: str = ""
    target_prior: float | None = None
    min_precision: float | None = None


@dataclass
class LexicalConfigSpec:
    tf_mode: str = "log"
    bm25_k1: float = 1.2
    overlap_mode: str = "suppress_contained"
    boundary_mode: str = "auto_multilingual"
    scoring_mode: str = "sigmoid"
    softmax_temperature: float = 1.0
    default_bias: float = -2.0
    automaton: str = "double_array"

    def validate(self) -> None:
        if self.tf_mode not in VALID_TF_MODES:
            raise ValueError(f"Invalid tf_mode={self.tf_mode!r}, expected one of {VALID_TF_MODES}")
        if self.bm25_k1 <= 0.0:
            raise ValueError(f"bm25_k1 must be > 0, got {self.bm25_k1}")
        if self.overlap_mode not in VALID_OVERLAP_MODES:
            raise ValueError(f"Invalid overlap_mode={self.overlap_mode!r}, expected one of {VALID_OVERLAP_MODES}")
        if self.boundary_mode not in VALID_BOUNDARY_MODES:
            raise ValueError(f"Invalid boundary_mode={self.boundary_mode!r}, expected one of {VALID_BOUNDARY_MODES}")
        if self.scoring_mode not in VALID_SCORING_MODES:
            raise ValueError(f"Invalid scoring_mode={self.scoring_mode!r}, expected one of {VALID_SCORING_MODES}")
        if self.softmax_temperature <= 0.0:
            raise ValueError(f"softmax_temperature must be > 0, got {self.softmax_temperature}")
        if self.automaton not in VALID_AUTOMATA:
            raise ValueError(f"Invalid automaton={self.automaton!r}, expected one of {VALID_AUTOMATA}")


@dataclass
class CorpusConfig:
    files: list[str] = field(default_factory=list)
    train_files: list[str] = field(default_factory=list)
    val_files: list[str] = field(default_factory=list)
    test_files: list[str] = field(default_factory=list)
    noise_files: list[str] = field(default_factory=list)
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    dedup: bool = True
    seed: int = 42

    def validate(self) -> None:
        if not (self.files or self.train_files):
            raise ValueError("corpus must define at least one file in `files` or `train_files`")
        if self.val_ratio < 0.0 or self.test_ratio < 0.0 or (self.val_ratio + self.test_ratio) >= 0.95:
            raise ValueError(f"Invalid split ratios: val_ratio={self.val_ratio}, test_ratio={self.test_ratio}")


@dataclass
class MiningConfig:
    min_df: int = 2
    max_df_ratio: float = 0.5
    cjk_ngram_min: int = 2
    cjk_ngram_max: int = 4
    latin_ngram_max: int = 2
    use_jieba: bool = True
    metric: str = "llr"
    top_k_per_category: int = 3000
    max_total_candidates: int = 50000
    min_keyword_chars: int = 2
    seed_keywords: dict[str, list[str] | list[dict[str, str]]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.min_df < 1:
            raise ValueError(f"min_df must be >= 1, got {self.min_df}")
        if not (0.0 < self.max_df_ratio <= 1.0):
            raise ValueError(f"max_df_ratio must be in (0, 1], got {self.max_df_ratio}")
        if self.cjk_ngram_min < 1 or self.cjk_ngram_max < self.cjk_ngram_min:
            raise ValueError("Invalid cjk_ngram_min/max")
        if self.latin_ngram_max < 1:
            raise ValueError("latin_ngram_max must be >= 1")
        if self.metric not in VALID_MINING_METRICS:
            raise ValueError(f"Invalid mining metric={self.metric!r}, expected {VALID_MINING_METRICS}")


@dataclass
class FittingConfig:
    regularization: str = "l1"
    C: float = 1.0
    l1_ratio: float = 0.85
    refit_C: float = 2.0
    class_weight: str | None = None
    max_iter: int = 1000
    min_pos_weight: float = 0.05
    min_neg_weight: float = 0.25
    allow_negative_weights: bool = True
    max_keywords_per_category: int | None = None
    max_categories_per_keyword: int | None = 5
    do_refit: bool = True

    def validate(self) -> None:
        if self.regularization not in VALID_REGULARIZATIONS:
            raise ValueError(f"Invalid regularization={self.regularization!r}, expected {VALID_REGULARIZATIONS}")
        if self.C <= 0.0 or self.refit_C <= 0.0:
            raise ValueError("C and refit_C must be > 0")
        if not (0.0 <= self.l1_ratio <= 1.0):
            raise ValueError("l1_ratio must be in [0, 1]")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")


@dataclass
class CalibrationConfig:
    bias_strategy: str = "auto_fit"
    platt_scaling: bool = False
    target_accept_threshold: float = 0.85
    default_min_precision: float = 0.95
    min_precision_support: int = 5
    clamp_bias: tuple[float, float] | None = (-6.0, -0.5)
    calibrate_softmax_temperature: bool = True
    max_bias_shift: float | None = None
    min_tau_accept: float = 0.0
    max_noise_false_accept_rate: float | None = None

    def validate(self) -> None:
        if self.bias_strategy not in VALID_BIAS_STRATEGIES:
            raise ValueError(f"Invalid bias_strategy={self.bias_strategy!r}, expected {VALID_BIAS_STRATEGIES}")
        if not (0.0 < self.target_accept_threshold < 1.0):
            raise ValueError("target_accept_threshold must be in (0, 1)")
        if not (0.0 < self.default_min_precision <= 1.0):
            raise ValueError("default_min_precision must be in (0, 1]")
        if self.clamp_bias is not None and self.clamp_bias[0] > self.clamp_bias[1]:
            raise ValueError("clamp_bias lower bound must be <= upper bound")
        if self.max_bias_shift is not None and self.max_bias_shift < 0.0:
            raise ValueError("max_bias_shift must be >= 0.0")
        if not (0.0 <= self.min_tau_accept < 1.0):
            raise ValueError("min_tau_accept must be in [0.0, 1.0)")
        if self.max_noise_false_accept_rate is not None and not (0.0 <= self.max_noise_false_accept_rate <= 1.0):
            raise ValueError("max_noise_false_accept_rate must be in [0.0, 1.0]")


@dataclass
class ExportConfig:
    formats: list[str] = field(default_factory=lambda: ["jsonl", "csv", "bin"])
    filename_prefix: str = "weights"

    def validate(self) -> None:
        if not self.formats:
            raise ValueError("export.formats cannot be empty")
        for fmt in self.formats:
            if fmt not in VALID_EXPORT_FORMATS:
                raise ValueError(f"Invalid export format={fmt!r}, expected {VALID_EXPORT_FORMATS}")


@dataclass
class RecipeConfig:
    categories_path: str
    corpus: CorpusConfig
    lexical: LexicalConfigSpec = field(default_factory=LexicalConfigSpec)
    mining: MiningConfig = field(default_factory=MiningConfig)
    fitting: FittingConfig = field(default_factory=FittingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    overrides_path: str | None = None
    export: ExportConfig = field(default_factory=ExportConfig)
    extractor_bin: str | None = None
    threads: int = 1
    base_dir: Path = field(default_factory=lambda: Path("."))

    def resolve_path(self, p: str | Path) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path
        return (self.base_dir / path).resolve()


def _load_structured(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def load_categories(path: str | Path) -> list[CategorySpec]:
    p = Path(path)
    raw = _load_structured(p)
    if isinstance(raw, dict):
        raw = raw.get("categories")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"categories file {p} must contain a non-empty list under `categories`")

    seen: set[str] = set()
    specs: list[CategorySpec] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError(f"Invalid category entry at index {idx} in {p}")
        name = str(item["name"]).strip()
        if not name or name in seen:
            raise ValueError(f"Empty or duplicate category name {name!r} in {p}")
        seen.add(name)
        target_prior = item.get("target_prior")
        if target_prior is not None:
            target_prior = float(target_prior)
            if not (0.0 < target_prior < 1.0):
                raise ValueError(f"Category {name!r} target_prior must be in (0, 1)")
        min_precision = item.get("min_precision")
        if min_precision is not None:
            min_precision = float(min_precision)
            if not (0.0 < min_precision <= 1.0):
                raise ValueError(f"Category {name!r} min_precision must be in (0, 1]")
        specs.append(
            CategorySpec(
                name=name,
                description=str(item.get("description", "") or ""),
                prompt=str(item.get("prompt", "") or ""),
                target_prior=target_prior,
                min_precision=min_precision,
            )
        )
    return specs


def _coerce_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        return [str(x) for x in val]
    raise ValueError(f"Expected string or list of strings, got {type(val).__name__}")


def load_recipe(path: str | Path) -> RecipeConfig:
    p = Path(path).resolve()
    raw = _load_structured(p)
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe file {p} must be a mapping")

    if "categories_path" not in raw:
        raise ValueError(f"Recipe {p} missing required `categories_path`")
    if "corpus" not in raw or not isinstance(raw["corpus"], dict):
        raise ValueError(f"Recipe {p} missing required `corpus` mapping")

    corpus_raw = raw["corpus"]
    corpus = CorpusConfig(
        files=_coerce_str_list(corpus_raw.get("files")),
        train_files=_coerce_str_list(corpus_raw.get("train_files")),
        val_files=_coerce_str_list(corpus_raw.get("val_files")),
        test_files=_coerce_str_list(corpus_raw.get("test_files")),
        noise_files=_coerce_str_list(corpus_raw.get("noise_files")),
        val_ratio=float(corpus_raw.get("val_ratio", 0.15)),
        test_ratio=float(corpus_raw.get("test_ratio", 0.15)),
        dedup=bool(corpus_raw.get("dedup", True)),
        seed=int(corpus_raw.get("seed", 42)),
    )
    corpus.validate()

    lex_raw = raw.get("lexical", {}) or {}
    lexical = LexicalConfigSpec(
        tf_mode=str(lex_raw.get("tf_mode", "log")),
        bm25_k1=float(lex_raw.get("bm25_k1", 1.2)),
        overlap_mode=str(lex_raw.get("overlap_mode", "suppress_contained")),
        boundary_mode=str(lex_raw.get("boundary_mode", "auto_multilingual")),
        scoring_mode=str(lex_raw.get("scoring_mode", "sigmoid")),
        softmax_temperature=float(lex_raw.get("softmax_temperature", 1.0)),
        default_bias=float(lex_raw.get("default_bias", -2.0)),
        automaton=str(lex_raw.get("automaton", "double_array")),
    )
    lexical.validate()

    mine_raw = raw.get("mining", {}) or {}
    mining = MiningConfig(
        min_df=int(mine_raw.get("min_df", 2)),
        max_df_ratio=float(mine_raw.get("max_df_ratio", 0.5)),
        cjk_ngram_min=int(mine_raw.get("cjk_ngram_min", 2)),
        cjk_ngram_max=int(mine_raw.get("cjk_ngram_max", 4)),
        latin_ngram_max=int(mine_raw.get("latin_ngram_max", 2)),
        use_jieba=bool(mine_raw.get("use_jieba", True)),
        metric=str(mine_raw.get("metric", "llr")),
        top_k_per_category=int(mine_raw.get("top_k_per_category", 3000)),
        max_total_candidates=int(mine_raw.get("max_total_candidates", 50000)),
        min_keyword_chars=int(mine_raw.get("min_keyword_chars", 2)),
        seed_keywords=dict(mine_raw.get("seed_keywords", {}) or {}),
    )
    mining.validate()

    fit_raw = raw.get("fitting", {}) or {}
    fitting = FittingConfig(
        regularization=str(fit_raw.get("regularization", "l1")),
        C=float(fit_raw.get("C", 1.0)),
        l1_ratio=float(fit_raw.get("l1_ratio", 0.85)),
        refit_C=float(fit_raw.get("refit_C", 2.0)),
        class_weight=fit_raw.get("class_weight"),
        max_iter=int(fit_raw.get("max_iter", 1000)),
        min_pos_weight=float(fit_raw.get("min_pos_weight", 0.05)),
        min_neg_weight=float(fit_raw.get("min_neg_weight", 0.25)),
        allow_negative_weights=bool(fit_raw.get("allow_negative_weights", True)),
        max_keywords_per_category=fit_raw.get("max_keywords_per_category"),
        max_categories_per_keyword=fit_raw.get("max_categories_per_keyword", 5),
        do_refit=bool(fit_raw.get("do_refit", True)),
    )
    fitting.validate()

    cal_raw = raw.get("calibration", {}) or {}
    clamp_raw = cal_raw.get("clamp_bias", [-6.0, -0.5])
    clamp_bias = (float(clamp_raw[0]), float(clamp_raw[1])) if clamp_raw is not None else None
    max_bias_shift_raw = cal_raw.get("max_bias_shift")
    max_nfa_raw = cal_raw.get("max_noise_false_accept_rate")
    calibration = CalibrationConfig(
        bias_strategy=str(cal_raw.get("bias_strategy", "auto_fit")),
        platt_scaling=bool(cal_raw.get("platt_scaling", False)),
        target_accept_threshold=float(cal_raw.get("target_accept_threshold", 0.85)),
        default_min_precision=float(cal_raw.get("default_min_precision", 0.95)),
        min_precision_support=int(cal_raw.get("min_precision_support", 5)),
        clamp_bias=clamp_bias,
        calibrate_softmax_temperature=bool(cal_raw.get("calibrate_softmax_temperature", True)),
        max_bias_shift=float(max_bias_shift_raw) if max_bias_shift_raw is not None else None,
        min_tau_accept=float(cal_raw.get("min_tau_accept", 0.0)),
        max_noise_false_accept_rate=float(max_nfa_raw) if max_nfa_raw is not None else None,
    )
    calibration.validate()

    exp_raw = raw.get("export", {}) or {}
    export = ExportConfig(
        formats=[str(f) for f in exp_raw.get("formats", ["jsonl", "csv", "bin"])],
        filename_prefix=str(exp_raw.get("filename_prefix", "weights")),
    )
    export.validate()

    return RecipeConfig(
        categories_path=str(raw["categories_path"]),
        corpus=corpus,
        lexical=lexical,
        mining=mining,
        fitting=fitting,
        calibration=calibration,
        overrides_path=raw.get("overrides_path"),
        export=export,
        extractor_bin=raw.get("extractor_bin"),
        threads=int(raw.get("threads", 1)),
        base_dir=p.parent,
    )
