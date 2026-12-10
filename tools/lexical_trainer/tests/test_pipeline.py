"""End-to-end tests for rena lexical_trainer."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest

from trainer.calibrator import calibrate_model
from trainer.candidate_miner import mine_candidates
from trainer.cli import main as cli_main
from trainer.config import (
    CalibrationConfig,
    CategorySpec,
    CorpusConfig,
    FittingConfig,
    LexicalConfigSpec,
    MiningConfig,
    load_categories,
    load_recipe,
)
from trainer.cpp_bridge import extract_features, find_extractor_binary, normalize_texts
from trainer.dataset import CorpusSample, load_and_split_corpus, load_corpus_file
from trainer.evaluator import evaluate_artifact, score_samples
from trainer.exporter import (
    WeightTableArtifact,
    build_artifact,
    load_weight_table,
    save_weight_table,
)
from trainer.model_fitter import fit_lexical_model
from trainer.overrides import OverridesSpec, apply_overrides

TRAINER_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = TRAINER_ROOT / "examples" / "expense_zh_en"


def test_cpp_extractor_binary_found_and_normalizes():
    bin_path = find_extractor_binary()
    assert bin_path.is_file()
    normed = normalize_texts(["ＳＴＡＲＢＵＣＫＳ　咖啡\u200b", "  Uber   Eats  "], threads=2)
    assert normed == ["starbucks 咖啡", "uber eats"]


def test_jsonl_csv_loading_noise_and_group_split(tmp_path: Path):
    cats = [
        CategorySpec(name="dining", description="餐饮", prompt="Food"),
        CategorySpec(name="transport", description="交通", prompt="Transit"),
    ]
    valid = {c.name for c in cats}

    csv_path = tmp_path / "train_extra.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "labels", "split", "lang", "group", "weight"])
        w.writerow(["星巴克拿铁", "dining", "", "zh", "grp_starbucks", "1.0"])
        w.writerow(["STARBUCKS COFFEE", "dining", "", "en", "grp_starbucks", "1.5"])
        w.writerow(["滴滴出行快车", "transport", "", "zh", "grp_didi", "1.0"])
        w.writerow(["高德打车", "transport", "", "zh", "grp_amap", "1.0"])
        w.writerow(["瑞幸咖啡", "dining", "", "zh", "grp_luckin", "1.0"])
        w.writerow(["喜茶果茶", "dining", "", "zh", "grp_heytea", "1.0"])
        w.writerow(["T3出行", "transport", "", "zh", "grp_t3", "1.0"])

    noise_path = tmp_path / "noise.jsonl"
    noise_records = [
        {"text": "微信转账", "labels": ["dining"], "group": "noise_1"},  # label ignored because noise_files
        {"text": "扫二维码付款", "labels": [], "group": "noise_2"},
        {"text": "信用卡还款", "labels": [], "group": "noise_3"},
        {"text": "余额宝转入", "labels": [], "group": "noise_4"},
    ]
    noise_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in noise_records) + "\n", encoding="utf-8")

    loaded_noise = load_corpus_file(noise_path, valid, is_noise=True)
    assert all(s.labels == [] for s in loaded_noise)

    cfg = CorpusConfig(
        files=[str(csv_path)],
        noise_files=[str(noise_path)],
        val_ratio=0.25,
        test_ratio=0.25,
        dedup=True,
        seed=7,
    )
    splits = load_and_split_corpus(cfg, cats, resolve_path_fn=lambda p: Path(p), threads=1)

    train_groups = {s.group for s in splits.train}
    val_groups = {s.group for s in splits.val}
    test_groups = {s.group for s in splits.test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_lossless_export_roundtrip_all_formats_and_special_chars(tmp_path: Path):
    cats = [
        CategorySpec(
            name="dining",
            description='餐饮, "咖啡"\n包含换行与引号',
            prompt='Line1: "restaurants, coffee"\nLine2: takeout & meals',
        ),
        CategorySpec(
            name="transport",
            description="交通, 地铁/打车",
            prompt="Taxi, metro, flight\nand tolls",
        ),
    ]
    lex_cfg = LexicalConfigSpec(
        tf_mode="bm25",
        bm25_k1=1.45,
        overlap_mode="leftmost_longest",
        boundary_mode="ascii_only",
        scoring_mode="sigmoid",
        softmax_temperature=1.25,
        default_bias=-2.1,
        automaton="dense_dfa",
    )
    biases = np.array([-1.85, -2.35], dtype=np.float64)
    kws = ["starbucks", "滴滴打车"]
    hints = ["BOTH", "AUTO"]
    weights = np.array([[2.75, -0.4], [0.0, 2.4]], dtype=np.float64)

    artifact = build_artifact(
        lexical_cfg=lex_cfg,
        categories=cats,
        biases=biases,
        keywords=kws,
        boundary_hints=hints,
        weights_matrix=weights,
        training_meta={"experiment": "unit_test", "note": "zh/en"},
    )

    p_jsonl = save_weight_table(artifact, tmp_path, "tbl", "jsonl")
    p_csv = save_weight_table(artifact, tmp_path, "tbl", "csv")
    p_bin = save_weight_table(artifact, tmp_path, "tbl", "bin")

    for loaded in (load_weight_table(p_jsonl), load_weight_table(p_csv), load_weight_table(p_bin)):
        assert loaded.format_version == 1
        assert loaded.normalizer == "basic_text_normalizer"
        assert loaded.lexical_config.tf_mode == "bm25"
        assert math.isclose(loaded.lexical_config.bm25_k1, 1.45, rel_tol=1e-6)
        assert loaded.lexical_config.overlap_mode == "leftmost_longest"
        assert loaded.lexical_config.boundary_mode == "ascii_only"
        assert loaded.lexical_config.scoring_mode == "sigmoid"
        assert math.isclose(loaded.lexical_config.softmax_temperature, 1.25, rel_tol=1e-6)
        assert math.isclose(loaded.lexical_config.default_bias, -2.1, rel_tol=1e-6)
        assert loaded.lexical_config.automaton == "dense_dfa"
        assert loaded.training_meta["experiment"] == "unit_test"

        assert len(loaded.categories) == 2
        assert loaded.categories[0].name == "dining"
        assert loaded.categories[0].description == cats[0].description
        assert loaded.categories[0].prompt == cats[0].prompt
        assert math.isclose(loaded.categories[0].bias, -1.85, rel_tol=1e-5)
        assert loaded.categories[1].description == cats[1].description
        assert loaded.categories[1].prompt == cats[1].prompt
        assert math.isclose(loaded.categories[1].bias, -2.35, rel_tol=1e-5)

        assert len(loaded.keywords) == 2
        assert loaded.keywords[0].keyword == "starbucks"
        assert loaded.keywords[0].boundary_hint == "BOTH"
        assert len(loaded.keywords[0].weights) == 2
        assert math.isclose(loaded.keywords[0].weights[0].weight, 2.75, rel_tol=1e-5)
        assert math.isclose(loaded.keywords[0].weights[1].weight, -0.4, rel_tol=1e-5)
        assert loaded.keywords[1].keyword == "滴滴打车"
        assert loaded.keywords[1].boundary_hint == "AUTO"
        assert len(loaded.keywords[1].weights) == 1
        assert math.isclose(loaded.keywords[1].weights[0].weight, 2.4, rel_tol=1e-5)

    # Verify CRC32 tampering detection on RLWT binary
    corrupted = bytearray(p_bin.read_bytes())
    corrupted[16] ^= 0xFF
    bad_bin = tmp_path / "corrupted.rlwt"
    bad_bin.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="CRC32"):
        load_weight_table(bad_bin)


def test_sigmoid_all_bias_strategies_and_overrides():
    cats = load_categories(EXAMPLE_DIR / "categories.yaml")
    for c in cats:
        c.target_prior = 1.0 / len(cats)

    corpus_cfg = CorpusConfig(files=[str(EXAMPLE_DIR / "sample_corpus.jsonl")], val_ratio=0.2, test_ratio=0.2, seed=42)
    splits = load_and_split_corpus(corpus_cfg, cats, resolve_path_fn=lambda p: Path(p), threads=2)
    lex_cfg = LexicalConfigSpec(scoring_mode="sigmoid")
    mining_cfg = MiningConfig(min_df=2, max_df_ratio=0.5, top_k_per_category=300)
    candidates = mine_candidates(splits.train, cats, mining_cfg, threads=2)
    assert len(candidates) > 10

    fit_cfg = FittingConfig(regularization="l1", C=1.5, do_refit=True, max_categories_per_keyword=4)
    fitted = fit_lexical_model(candidates, splits.train, cats, lex_cfg, fit_cfg, threads=2, seed=42)
    assert len(fitted.keywords) > 5
    assert fitted.stats["round2_refit"] is True

    for strategy in ("auto_fit", "prior_calibrated", "precision_targeted", "fixed"):
        cal_cfg = CalibrationConfig(
            bias_strategy=strategy,
            platt_scaling=(strategy == "prior_calibrated"),
            target_accept_threshold=0.80,
            default_min_precision=0.85,
            min_precision_support=2,
            clamp_bias=(-6.0, -0.5),
        )
        cal_w, cal_b, _, _ = calibrate_model(fitted, splits.val, cats, lex_cfg, cal_cfg, threads=2)
        assert cal_w.shape == fitted.weights.shape
        assert cal_b.shape == (len(cats),)
        if strategy == "fixed":
            assert np.allclose(cal_b, lex_cfg.default_bias)
        else:
            assert np.all((cal_b >= -6.0) & (cal_b <= -0.5))

    # Overrides application
    ov = OverridesSpec(
        ban_keywords=[fitted.keywords[0]],
        keyword_overrides=[{"keyword": "ＳＴＡＲＢＵＣＫＳ", "boundary_hint": "BOTH", "weights": {"dining": 3.5}}],
        bias_overrides={"dining": {"delta": 0.25}},
    )
    ov_kws, ov_hints, ov_w, ov_b = apply_overrides(
        fitted.keywords, fitted.boundary_hints, cal_w, cal_b, cats, ov, threads=2
    )
    if fitted.keywords[0] != "starbucks":
        assert fitted.keywords[0] not in ov_kws
    sb_idx = ov_kws.index("starbucks")
    assert ov_hints[sb_idx] == "BOTH"
    assert math.isclose(ov_w[sb_idx, 0], 3.5)
    assert math.isclose(ov_b[0], cal_b[0] + 0.25)


def test_softmax_training_and_temperature_calibration():
    cats = [
        CategorySpec(name="dining", description="餐饮", prompt="Dining"),
        CategorySpec(name="transport", description="交通", prompt="Transport"),
        CategorySpec(name="medical", description="医疗", prompt="Medical"),
    ]
    all_samples = load_corpus_file(EXAMPLE_DIR / "sample_corpus.jsonl", {"dining", "transport", "medical", "shopping", "housing_utilities", "entertainment"})
    filtered = [s for s in all_samples if len(s.labels) == 1 and s.labels[0] in {"dining", "transport", "medical"}]
    for s in filtered:
        s.split = None

    train = [s for i, s in enumerate(filtered) if i % 5 != 0]
    val = [s for i, s in enumerate(filtered) if i % 5 == 0]

    lex_cfg = LexicalConfigSpec(scoring_mode="softmax", default_bias=-2.0)
    candidates = mine_candidates(
        train,
        cats,
        MiningConfig(
            min_df=2,
            top_k_per_category=200,
            seed_keywords={"dining": ["咖啡"], "transport": ["滴滴"], "medical": ["医院"]},
        ),
        threads=2,
    )
    fitted = fit_lexical_model(
        candidates,
        train,
        cats,
        lex_cfg,
        FittingConfig(regularization="elasticnet", C=2.0, l1_ratio=0.5, do_refit=True),
        threads=2,
    )
    cal_w, cal_b, cal_cfg, info = calibrate_model(
        fitted,
        val,
        cats,
        lex_cfg,
        CalibrationConfig(bias_strategy="auto_fit", calibrate_softmax_temperature=True),
        threads=2,
    )
    assert "softmax_temperature" in info
    assert 0.05 <= cal_cfg.softmax_temperature <= 10.0
    assert math.isclose(float(np.mean(cal_b)), lex_cfg.default_bias, abs_tol=1e-6)

    artifact = build_artifact(cal_cfg, cats, cal_b, fitted.keywords, fitted.boundary_hints, cal_w)
    ev = evaluate_artifact(artifact, val, threads=2)
    assert ev["overall"]["top1_accuracy"] > 0.5
    preds = score_samples(
        artifact,
        [
            CorpusSample(text="星巴克咖啡", labels=["dining"]),
            CorpusSample(text="滴滴打车", labels=["transport"]),
            CorpusSample(text="人民医院门诊", labels=["medical"]),
        ],
        threads=2,
    )
    assert preds[0] and preds[0][0][0] == 0
    assert preds[1] and preds[1][0][0] == 1
    assert preds[2] and preds[2][0][0] == 2
    assert math.isclose(sum(p for _, p, _ in preds[0]), 1.0, abs_tol=0.3)


def test_cli_end_to_end_expense_example(tmp_path: Path):
    out_dir = tmp_path / "out_expense"
    rc = cli_main(["train", "--recipe", str(EXAMPLE_DIR / "recipe.yaml"), "--out-dir", str(out_dir)])
    assert rc == 0

    p_jsonl = out_dir / "expense_weights.jsonl"
    p_csv = out_dir / "expense_weights.csv"
    p_bin = out_dir / "expense_weights.rlwt"
    p_rep = out_dir / "eval_report.json"
    assert p_jsonl.is_file()
    assert p_csv.is_file()
    assert p_bin.is_file()
    assert p_rep.is_file()

    report = json.loads(p_rep.read_text(encoding="utf-8"))
    assert report["val_eval"]["overall"]["top1_accuracy"] >= 0.55
    assert report["val_eval"]["overall"]["macro_f1"] >= 0.65
    assert report["val_eval"]["recommended_cascade"]["overall_cascade_precision"] >= 0.85
    assert report["test_eval"]["overall"]["top1_accuracy"] >= 0.55
    assert report["test_eval"]["overall"]["noise_zero_hit_abstain_rate"] >= 0.70

    # Verify exported table predicts clear expense descriptions & abstains on OOD noise
    loaded_tbl = load_weight_table(p_bin)
    smoke_preds = score_samples(
        loaded_tbl,
        [
            CorpusSample(text="星巴克咖啡 拿铁", labels=["dining"]),
            CorpusSample(text="滴滴打车 快车", labels=["transport"]),
            CorpusSample(text="医院门诊挂号 药房", labels=["medical"]),
            CorpusSample(text="普通交易流水", labels=[]),
        ],
        threads=2,
    )
    assert smoke_preds[0] and smoke_preds[0][0][0] == 0
    assert smoke_preds[1] and smoke_preds[1][0][0] == 1
    assert smoke_preds[2] and smoke_preds[2][0][0] == 5

    # Test mine, inspect, evaluate, convert subcommands
    mine_out = tmp_path / "mined_vocab.tsv"
    assert cli_main(["mine", "--recipe", str(EXAMPLE_DIR / "recipe.yaml"), "--out", str(mine_out)]) == 0
    assert mine_out.is_file() and len(mine_out.read_text(encoding="utf-8").splitlines()) > 10

    assert cli_main(["inspect", "--table", str(p_bin), "--top", "5"]) == 0
    assert cli_main(["evaluate", "--table", str(p_bin), "--corpus", str(EXAMPLE_DIR / "sample_corpus.jsonl")]) == 0

    converted_jsonl = tmp_path / "converted.jsonl"
    assert cli_main(["convert", "--input", str(p_bin), "--output", str(converted_jsonl), "--format", "jsonl"]) == 0
    reloaded = load_weight_table(converted_jsonl)
    assert len(reloaded.categories) == 6
    assert reloaded.categories[0].description != ""
    assert reloaded.categories[0].prompt != ""


def test_multilingual_candidate_mining_and_glob_loading(tmp_path: Path):
    cats = [
        CategorySpec(name="dining", description="餐饮", prompt="Dining"),
        CategorySpec(name="medical", description="医疗", prompt="Medical"),
        CategorySpec(name="shopping", description="购物", prompt="Shopping"),
    ]
    rows = [
        {"text": "Bäckerei Müller Berlin", "labels": ["dining"], "group": "de_b1"},
        {"text": "Bäckerei Schmidt Café", "labels": ["dining"], "group": "de_b2"},
        {"text": "スターバックス コーヒー", "labels": ["dining"], "group": "ja_sb1"},
        {"text": "スターバックス 渋谷", "labels": ["dining"], "group": "ja_sb2"},
        {"text": "Boulangerie Café Paris", "labels": ["dining"], "group": "fr_b1"},
        {"text": "Apotheke am Markt", "labels": ["medical"], "group": "de_med1"},
        {"text": "Stadt Apotheke Berlin", "labels": ["medical"], "group": "de_med2"},
        {"text": "스타벅스 강남점", "labels": ["dining"], "group": "ko_sb1"},
        {"text": "스타벅스 홍대점", "labels": ["dining"], "group": "ko_sb2"},
        {"text": "Аптека Столички", "labels": ["medical"], "group": "ru_med1"},
        {"text": "Аптека Ригла", "labels": ["medical"], "group": "ru_med2"},
        {"text": "Möbel Kraft Berlin", "labels": ["shopping"], "group": "de_shop1"},
        {"text": "Möbel Höffner", "labels": ["shopping"], "group": "de_shop2"},
    ]
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    (src_dir / "part1.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()

    cfg = CorpusConfig(
        files=[str(src_dir / "*.jsonl"), str(custom_dir / "*.csv")],
        noise_files=[str(custom_dir / "noise_*.jsonl")],
        val_ratio=0.0,
        test_ratio=0.0,
        seed=42,
    )
    splits = load_and_split_corpus(cfg, cats, resolve_path_fn=lambda p: Path(p), threads=1)
    assert len(splits.train) == len(rows)

    cands = dict(mine_candidates(splits.train, cats, MiningConfig(min_df=2, top_k_per_category=100), threads=1))
    assert "bäckerei" in cands
    assert "café" in cands
    assert "スターバックス" in cands
    assert "apotheke" in cands
    assert "스타벅스" in cands
    assert "Аптека" in cands
    assert "möbel" in cands


def test_auditor_identifies_bad_keyword():
    from trainer.auditor import audit_weight_table
    from trainer.config import CategorySpec, LexicalConfigSpec
    from trainer.dataset import CorpusSample
    from trainer.exporter import build_artifact
    import numpy as np

    cats = [
        CategorySpec(name="dining", description="Restaurants"),
        CategorySpec(name="travel", description="Hotels and trips"),
    ]
    cfg = LexicalConfigSpec(scoring_mode="softmax", tf_mode="binary", boundary_mode="auto_multilingual")
    # Keyword 0 ("berlin") wrongly boosts travel strongly; keywords 1 & 2 are clean signal words.
    keywords = ["berlin", "hotel", "coffee"]
    hints = ["AUTO", "AUTO", "AUTO"]
    weights = np.array(
        [
            [-0.2, 3.0],   # berlin -> travel (toxic!)
            [-0.5, 2.5],   # hotel -> travel
            [2.5, -0.5],   # coffee -> dining
        ],
        dtype=np.float64,
    )
    biases = np.array([0.0, 0.0], dtype=np.float64)
    artifact = build_artifact(cfg, cats, biases, keywords, hints, weights)

    samples = [
        CorpusSample(text="coffee shop berlin", labels=["dining"]),   # berlin (+3.0) overwhelms coffee (+2.5) -> FP travel
        CorpusSample(text="coffee house berlin", labels=["dining"]),  # FP travel
        CorpusSample(text="park bench berlin", labels=[], is_noise_file=True),  # noise_fa travel
        CorpusSample(text="city hall berlin", labels=[], is_noise_file=True),   # noise_fa travel
        CorpusSample(text="grand hotel berlin", labels=["travel"]),   # TP travel
        CorpusSample(text="espresso coffee", labels=["dining"]),      # TP dining
    ]

    report = audit_weight_table(
        artifact,
        samples,
        threads=1,
        min_score=0.5,
        min_bad_hits=3,
        min_bad_rate=0.6,
    )
    assert report["summary"]["audited_fp"] == 2
    assert report["summary"]["audited_noise_fa"] == 2
    assert report["summary"]["audited_total_errors"] == 4
    assert "berlin" in report["suggested_ban_keywords"]
    top_kw = report["top_bad_keywords"][0]
    assert top_kw["keyword"] == "berlin"
    assert top_kw["bad_hits"] == 4
    assert top_kw["fp_hits"] == 2
    assert top_kw["noise_fa_hits"] == 2
    assert top_kw["total_hits"] == 5
    assert top_kw["bad_rate"] == pytest.approx(0.8)
    assert report["top_bad_pairs"][0]["keyword"] == "berlin"
    assert report["top_bad_pairs"][0]["pred_category"] == "travel"


def test_ban_keywords_excluded_before_fitting_and_calibration(tmp_path):
    from trainer.candidate_miner import mine_candidates
    from trainer.cli import main as cli_main
    from trainer.config import CategorySpec, MiningConfig
    from trainer.dataset import CorpusSample
    from trainer.evaluator import score_samples
    from trainer.exporter import load_weight_table
    import yaml

    cats = [
        CategorySpec(name="software_subscriptions", description="Cloud & software subscriptions"),
        CategorySpec(name="dining", description="Restaurants"),
    ]
    samples = [
        CorpusSample(text="ach transfer web id 1001", labels=[]),
        CorpusSample(text="ach transfer web id 1002", labels=[]),
        CorpusSample(text="ach transfer web id 1003", labels=[]),
        CorpusSample(text="web hosting pro", labels=["software_subscriptions"]),
        CorpusSample(text="web hosting plus", labels=["software_subscriptions"]),
        CorpusSample(text="coffee house", labels=["dining"]),
    ]
    cands_unbanned = dict(mine_candidates(samples, cats, MiningConfig(min_df=2, top_k_per_category=50), threads=1))
    assert "web id" in cands_unbanned

    cands_banned = dict(
        mine_candidates(
            samples,
            cats,
            MiningConfig(min_df=2, top_k_per_category=50),
            threads=1,
            ban_keywords=["web id"],
        )
    )
    assert "web id" not in cands_banned

    # End-to-end training with suppress_contained + ban_keywords: ["web id"] must expose
    # "web" to all noise rows during fitting/calibration rather than masking them under "web id".
    train_rows = (
        [{"text": f"ach transfer web id {100 + i}", "labels": [], "group": f"n{i}"} for i in range(18)]
        + [{"text": f"cloud hosting software {i}", "labels": ["software_subscriptions"], "group": f"s{i}"} for i in range(8)]
        + [{"text": f"web hosting software {i}", "labels": ["software_subscriptions"], "group": f"w{i}"} for i in range(4)]
        + [{"text": f"coffee house {i}", "labels": ["dining"], "group": f"d{i}"} for i in range(10)]
    )
    val_rows = (
        [{"text": f"wire transfer web id {200 + i}", "labels": [], "group": f"vn{i}"} for i in range(8)]
        + [{"text": f"cloud workspace {i}", "labels": ["software_subscriptions"], "group": f"vs{i}"} for i in range(4)]
        + [{"text": f"bistro dining {i}", "labels": ["dining"], "group": f"vd{i}"} for i in range(4)]
    )
    cats_path = tmp_path / "categories.yaml"
    cats_path.write_text(
        yaml.safe_dump(
            [
                {"name": "software_subscriptions", "description": "Software", "prompt": ""},
                {"name": "dining", "description": "Dining", "prompt": ""},
            ]
        ),
        encoding="utf-8",
    )
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    ov_path = tmp_path / "overrides.yaml"
    ov_path.write_text(yaml.safe_dump({"ban_keywords": ["web id"], "keyword_overrides": [], "bias_overrides": {}}), encoding="utf-8")

    recipe = {
        "categories_path": str(cats_path),
        "overrides_path": str(ov_path),
        "threads": 1,
        "corpus": {
            "train_files": [str(train_path)],
            "val_files": [str(val_path)],
            "dedup": False,
            "seed": 42,
        },
        "lexical": {
            "tf_mode": "log",
            "overlap_mode": "suppress_contained",
            "boundary_mode": "auto_multilingual",
            "scoring_mode": "sigmoid",
        },
        "mining": {"min_df": 2, "top_k_per_category": 100},
        "fitting": {"C": 1.5, "do_refit": True, "min_pos_weight": 0.05},
        "calibration": {"bias_strategy": "precision_targeted", "default_min_precision": 0.9},
        "export": {"formats": ["jsonl"], "filename_prefix": "prefit_test"},
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    out_dir = tmp_path / "out"
    assert cli_main(["train", "--recipe", str(recipe_path), "--out-dir", str(out_dir)]) == 0
    art = load_weight_table(out_dir / "prefit_test.jsonl")
    kw_names = {k.keyword for k in art.keywords}
    assert "web id" not in kw_names

    noise_probe = [CorpusSample(text="ach transfer web id 9999")]
    preds = score_samples(art, noise_probe, threads=1)[0]
    top_score = preds[0][1] if preds else 0.0
    assert top_score < 0.5


def test_calibration_bias_shift_cap_and_sweep_noise_guard():
    import numpy as np
    from trainer.calibrator import calibrate_model
    from trainer.config import CalibrationConfig, CategorySpec, LexicalConfigSpec
    from trainer.dataset import CorpusSample
    from trainer.evaluator import evaluate_artifact
    from trainer.exporter import build_artifact
    from trainer.model_fitter import FittedModel

    cats = [
        CategorySpec(name="dining", description="Restaurants", min_precision=0.95),
        CategorySpec(name="shopping", description="Retail", min_precision=0.95),
    ]
    lex_cfg = LexicalConfigSpec(scoring_mode="sigmoid", tf_mode="log", boundary_mode="auto_multilingual")

    keywords = ["coffee", "supermarket"]
    hints = ["AUTO", "AUTO"]
    weights = np.array([[2.5, -1.0], [-1.0, 2.5]], dtype=np.float64)
    init_biases = np.array([-2.0, -2.0], dtype=np.float64)

    fitted = FittedModel(
        keywords=keywords,
        boundary_hints=hints,
        weights=weights,
        biases=init_biases,
        effective_train_priors=np.array([0.5, 0.5]),
        stats={},
    )
    val_samples = (
        [CorpusSample(text="coffee shop", labels=["dining"]) for _ in range(20)]
        + [CorpusSample(text="supermarket store", labels=["shopping"]) for _ in range(20)]
        + [CorpusSample(text="supermarket coffee mug", labels=[]) for _ in range(6)]
    )

    # Without cap vs with max_bias_shift=0.35
    _, b_uncapped, _, _ = calibrate_model(
        fitted,
        val_samples,
        cats,
        lex_cfg,
        CalibrationConfig(
            bias_strategy="precision_targeted",
            platt_scaling=False,
            target_accept_threshold=0.80,
            min_precision_support=5,
            clamp_bias=(-6.0, -0.5),
            max_bias_shift=None,
        ),
        threads=1,
    )
    _, b_capped, _, _ = calibrate_model(
        fitted,
        val_samples,
        cats,
        lex_cfg,
        CalibrationConfig(
            bias_strategy="precision_targeted",
            platt_scaling=False,
            target_accept_threshold=0.80,
            min_precision_support=5,
            clamp_bias=(-6.0, -0.5),
            max_bias_shift=0.35,
        ),
        threads=1,
    )
    assert np.all(np.abs(b_capped - init_biases) <= 0.35 + 1e-9)
    assert np.max(np.abs(b_uncapped - init_biases)) > 0.35

    # Sweep with noise & min_tau guards
    art = build_artifact(lex_cfg, cats, np.array([-2.0, -2.0]), keywords, hints, np.array([[2.5, -1.0], [-1.0, 3.2]]))
    # "coffee" gives z = -2.0 + 2.5 = 0.5 -> p = 0.622; "supermarket" gives z = 1.2 -> p = 0.769
    eval_samples = (
        [CorpusSample(text="coffee", labels=["dining"]) for _ in range(10)]
        + [CorpusSample(text="supermarket", labels=["shopping"]) for _ in range(10)]
        + [CorpusSample(text="coffee", labels=[]) for _ in range(2)]  # noise hits coffee at p=0.622
    )
    rep_guarded = evaluate_artifact(
        art,
        eval_samples,
        threads=1,
        target_precision=0.90,
        min_tau_accept=0.75,
        max_noise_false_accept_rate=0.10,
    )
    rec = rep_guarded["recommended_cascade"]
    assert rec["tau_accept"] >= 0.75
    assert rec["noise_false_accept_rate"] <= 0.10
    assert "auprc" in rep_guarded["per_category"]["dining"]
    assert "cascade_precision" in rep_guarded["per_category"]["shopping"]
    assert rep_guarded["per_category"]["shopping"]["auprc"] > 0.9
