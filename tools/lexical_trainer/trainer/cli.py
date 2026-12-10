"""Command-line entrypoint for rena lexical_trainer."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .auditor import audit_weight_table
from .calibrator import calibrate_model
from .candidate_miner import mine_candidates
from .config import load_categories, load_recipe
from .dataset import load_and_split_corpus, load_corpus_file
from .evaluator import evaluate_artifact
from .exporter import build_artifact, load_weight_table, save_weight_table
from .model_fitter import fit_lexical_model
from .overrides import apply_overrides, load_overrides


def cmd_train(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.recipe)
    categories = load_categories(recipe.resolve_path(recipe.categories_path))
    threads = args.threads if args.threads is not None else recipe.threads
    extractor_bin = args.extractor_bin or recipe.extractor_bin
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_and_split_corpus(
        recipe.corpus,
        categories,
        resolve_path_fn=recipe.resolve_path,
        extractor_bin=extractor_bin,
        threads=threads,
    )

    ov = load_overrides(recipe.resolve_path(recipe.overrides_path)) if recipe.overrides_path else None

    candidates = mine_candidates(
        splits.train,
        categories,
        recipe.mining,
        extractor_bin=extractor_bin,
        threads=threads,
        ban_keywords=ov.ban_keywords if ov else None,
    )

    fitted = fit_lexical_model(
        candidates,
        splits.train,
        categories,
        recipe.lexical,
        recipe.fitting,
        extractor_bin=extractor_bin,
        threads=threads,
        seed=recipe.corpus.seed,
    )

    cal_w, cal_b, cal_cfg, cal_info = calibrate_model(
        fitted,
        splits.val,
        categories,
        recipe.lexical,
        recipe.calibration,
        extractor_bin=extractor_bin,
        threads=threads,
    )

    final_kws = fitted.keywords
    final_hints = fitted.boundary_hints
    if ov is not None:
        final_kws, final_hints, cal_w, cal_b = apply_overrides(
            final_kws,
            final_hints,
            cal_w,
            cal_b,
            categories,
            ov,
            extractor_bin=extractor_bin,
            threads=threads,
        )

    training_meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_stats": splits.stats,
        "fitting_stats": fitted.stats,
        "calibration_info": cal_info,
    }
    artifact = build_artifact(
        lexical_cfg=cal_cfg,
        categories=categories,
        biases=cal_b,
        keywords=final_kws,
        boundary_hints=final_hints,
        weights_matrix=cal_w,
        training_meta=training_meta,
    )

    formats = args.formats.split(",") if args.formats else recipe.export.formats
    exported_paths: dict[str, str] = {}
    for fmt in formats:
        fmt = fmt.strip()
        if not fmt:
            continue
        saved = save_weight_table(artifact, out_dir, recipe.export.filename_prefix, fmt)
        exported_paths[fmt] = str(saved)

    report: dict = {
        "exported_files": exported_paths,
        "corpus_stats": splits.stats,
        "fitting_stats": fitted.stats,
        "calibration_info": cal_info,
    }

    if splits.val:
        val_eval = evaluate_artifact(
            artifact,
            splits.val,
            extractor_bin=extractor_bin,
            threads=threads,
            target_precision=recipe.calibration.default_min_precision,
            min_tau_accept=recipe.calibration.min_tau_accept,
            max_noise_false_accept_rate=recipe.calibration.max_noise_false_accept_rate,
        )
        report["val_eval"] = val_eval
        rec_tau = val_eval["recommended_cascade"]["tau_accept"]
        rec_delta = val_eval["recommended_cascade"]["delta_margin"]
    else:
        rec_tau = recipe.calibration.target_accept_threshold
        rec_delta = 1.0

    if splits.test:
        test_eval = evaluate_artifact(
            artifact,
            splits.test,
            extractor_bin=extractor_bin,
            threads=threads,
            tau_accept=rec_tau,
            delta_margin=rec_delta,
            target_precision=recipe.calibration.default_min_precision,
        )
        report["test_eval"] = test_eval

    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Trained weight table: {len(artifact.keywords)} keywords, {sum(len(k.weights) for k in artifact.keywords)} postings")
    for fmt, p in exported_paths.items():
        print(f"  - exported [{fmt}]: {p}")
    print(f"  - report: {report_path}")
    if "val_eval" in report:
        vo = report["val_eval"]["overall"]
        vc = report["val_eval"]["recommended_cascade"]
        print(
            f"  - val  top1={vo['top1_accuracy']:.3f} macro_f1={vo['macro_f1']:.3f} "
            f"noise_abstain={vo['noise_zero_hit_abstain_rate']:.3f} "
            f"| cascade(tau={vc['tau_accept']:.2f}, delta={vc['delta_margin']:.2f}) "
            f"prec={vc['overall_cascade_precision']:.3f} cov={vc['cascade_coverage']:.3f}"
        )
    if "test_eval" in report:
        to = report["test_eval"]["overall"]
        tc = report["test_eval"]["recommended_cascade"]
        print(
            f"  - test top1={to['top1_accuracy']:.3f} macro_f1={to['macro_f1']:.3f} "
            f"noise_abstain={to['noise_zero_hit_abstain_rate']:.3f} "
            f"| cascade(tau={tc['tau_accept']:.2f}, delta={tc['delta_margin']:.2f}) "
            f"prec={tc['overall_cascade_precision']:.3f} cov={tc['cascade_coverage']:.3f}"
        )
    return 0


def cmd_mine(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.recipe)
    categories = load_categories(recipe.resolve_path(recipe.categories_path))
    threads = args.threads if args.threads is not None else recipe.threads
    extractor_bin = args.extractor_bin or recipe.extractor_bin

    splits = load_and_split_corpus(
        recipe.corpus,
        categories,
        resolve_path_fn=recipe.resolve_path,
        extractor_bin=extractor_bin,
        threads=threads,
    )
    ov = load_overrides(recipe.resolve_path(recipe.overrides_path)) if recipe.overrides_path else None
    candidates = mine_candidates(
        splits.train,
        categories,
        recipe.mining,
        extractor_bin=extractor_bin,
        threads=threads,
        ban_keywords=ov.ban_keywords if ov else None,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for kw, hint in candidates:
            f.write(f"{kw}\t{hint}\n")
    print(f"[OK] Mined {len(candidates)} candidate keywords -> {out_path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    artifact = load_weight_table(args.table)
    valid_cats = {c.name for c in artifact.categories}
    samples = load_corpus_file(args.corpus, valid_cats, forced_split=None, is_noise=args.noise)
    report = evaluate_artifact(
        artifact,
        samples,
        extractor_bin=args.extractor_bin,
        threads=args.threads,
        tau_accept=args.tau,
        delta_margin=args.delta,
        target_precision=args.target_precision,
        min_tau_accept=args.min_tau,
        max_noise_false_accept_rate=args.max_noise_fa,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


import yaml

def _print_audit_summary(report: dict) -> None:
    s = report["summary"]
    print(
        f"[Audit] samples={s['total_samples']} (labeled={s['labeled_total']}, noise={s['noise_total']}) "
        f"| audited_fp={s['audited_fp']} audited_noise_fa={s['audited_noise_fa']} "
        f"| flagged_keywords={s['flagged_keywords']} suggested_bans={s['suggested_ban_count']}"
    )
    for row in report["top_bad_keywords"][:20]:
        cats_str = ", ".join(f"{c['category']}:{c['count']}" for c in row["top_pred_categories"][:3])
        print(
            f"  - {row['keyword']!r}: bad={row['bad_hits']}/{row['total_hits']} "
            f"(rate={row['bad_rate']:.2f}, fp={row['fp_hits']}, noise_fa={row['noise_fa_hits']}, "
            f"contrib={row['total_bad_contrib']:.2f}) -> [{cats_str}]"
        )


def cmd_audit(args: argparse.Namespace) -> int:
    artifact = load_weight_table(args.table)
    valid_cats = {c.name for c in artifact.categories}
    samples = []
    for corpus_path in args.corpus:
        samples.extend(load_corpus_file(corpus_path, valid_cats, forced_split=None, is_noise=args.noise))

    report = audit_weight_table(
        artifact,
        samples,
        extractor_bin=args.extractor_bin,
        threads=args.threads,
        min_score=args.min_score,
        top_n=args.top,
        min_bad_hits=args.min_bad_hits,
        min_bad_rate=args.min_bad_rate,
    )

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_ban_yaml:
        out_yaml = Path(args.out_ban_yaml)
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        out_yaml.write_text(
            yaml.safe_dump({"ban_keywords": report["suggested_ban_keywords"]}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    if args.out_json or args.out_ban_yaml:
        _print_audit_summary(report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    artifact = load_weight_table(args.table)
    cfg = artifact.lexical_config
    print(
        f"WeightTable v{artifact.format_version} | normalizer={artifact.normalizer} "
        f"| scoring={cfg.scoring_mode} tf={cfg.tf_mode} overlap={cfg.overlap_mode} boundary={cfg.boundary_mode}"
    )
    print(f"Categories ({len(artifact.categories)}), Keywords ({len(artifact.keywords)}):")
    by_cat: dict[str, list[tuple[str, float]]] = {c.name: [] for c in artifact.categories}
    for kw in artifact.keywords:
        for pw in kw.weights:
            by_cat[pw.category].append((kw.keyword, pw.weight))

    for c in artifact.categories:
        print(f"\n[{c.id}] {c.name} (bias={c.bias:.3f})")
        print(f"  description: {c.description}")
        if c.prompt:
            print(f"  prompt: {c.prompt}")
        items = sorted(by_cat[c.name], key=lambda x: -abs(x[1]))[: args.top]
        preview = ", ".join(f"{k}:{w:+.3f}" for k, w in items)
        print(f"  top keywords ({len(by_cat[c.name])} total): {preview}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    artifact = load_weight_table(args.input)
    out_path = Path(args.output)
    saved = save_weight_table(artifact, out_path.parent, out_path.stem, args.format)
    if saved != out_path:
        saved.replace(out_path)
    print(f"[OK] Converted {args.input} -> {out_path} ({args.format})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rena-lexical-trainer", description="Offline lexical weight-table trainer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run full training, calibration, evaluation, and export pipeline")
    p_train.add_argument("--recipe", required=True, help="Path to recipe.yaml")
    p_train.add_argument("--out-dir", required=True, help="Directory for exported weight tables and eval_report.json")
    p_train.add_argument("--formats", default=None, help="Override export formats, comma-separated (jsonl,csv,bin)")
    p_train.add_argument("--extractor-bin", default=None, help="Explicit path to rena-lexical-extractor")
    p_train.add_argument("--threads", type=int, default=None, help="Override C++ extractor thread count")
    p_train.set_defaults(func=cmd_train)

    p_mine = sub.add_parser("mine", help="Mine candidate keywords from training corpus to vocab TSV")
    p_mine.add_argument("--recipe", required=True, help="Path to recipe.yaml")
    p_mine.add_argument("--out", required=True, help="Output candidate vocab TSV path")
    p_mine.add_argument("--extractor-bin", default=None, help="Explicit path to rena-lexical-extractor")
    p_mine.add_argument("--threads", type=int, default=None, help="Override C++ extractor thread count")
    p_mine.set_defaults(func=cmd_mine)

    p_eval = sub.add_parser("evaluate", help="Evaluate an exported weight table on a JSONL/CSV corpus")
    p_eval.add_argument("--table", required=True, help="Path to .jsonl / .csv / .rlwt weight table")
    p_eval.add_argument("--corpus", required=True, help="Path to test .jsonl or .csv")
    p_eval.add_argument("--noise", action="store_true", help="Treat all records in corpus as OOD noise")
    p_eval.add_argument("--tau", type=float, default=None, help="Cascade accept probability threshold")
    p_eval.add_argument("--delta", type=float, default=None, help="Cascade raw_score margin threshold")
    p_eval.add_argument("--target-precision", type=float, default=0.95, help="Target cascade precision for sweep")
    p_eval.add_argument("--min-tau", type=float, default=0.0, help="Minimum cascade accept probability for sweep")
    p_eval.add_argument("--max-noise-fa", type=float, default=None, help="Maximum OOD noise false-accept rate for sweep")
    p_eval.add_argument("--extractor-bin", default=None, help="Explicit path to rena-lexical-extractor")
    p_eval.add_argument("--threads", type=int, default=1, help="C++ extractor thread count")
    p_eval.set_defaults(func=cmd_evaluate)

    p_audit = sub.add_parser("audit", help="Attribute false positives and noise false alarms back to hit keywords")
    p_audit.add_argument("--table", required=True, help="Path to .jsonl / .csv / .rlwt weight table")
    p_audit.add_argument("--corpus", action="append", required=True, help="Path to val/test .jsonl or .csv (repeatable)")
    p_audit.add_argument("--noise", action="store_true", help="Treat all records in corpus as OOD noise")
    p_audit.add_argument("--min-score", type=float, default=0.0, help="Only audit top-1 predictions with score >= min-score")
    p_audit.add_argument("--top", type=int, default=100, help="Number of top bad keywords/pairs to retain")
    p_audit.add_argument("--min-bad-hits", type=int, default=3, help="Minimum bad hits for suggested_ban_keywords")
    p_audit.add_argument("--min-bad-rate", type=float, default=0.6, help="Minimum bad_hits / total_hits ratio for suggested bans")
    p_audit.add_argument("--out-json", default=None, help="Optional output JSON audit report path")
    p_audit.add_argument("--out-ban-yaml", default=None, help="Optional output YAML snippet with suggested ban_keywords")
    p_audit.add_argument("--extractor-bin", default=None, help="Explicit path to rena-lexical-extractor")
    p_audit.add_argument("--threads", type=int, default=1, help="C++ extractor thread count")
    p_audit.set_defaults(func=cmd_audit)

    p_insp = sub.add_parser("inspect", help="Inspect categories, metadata, and top keywords of a weight table")
    p_insp.add_argument("--table", required=True, help="Path to .jsonl / .csv / .rlwt weight table")
    p_insp.add_argument("--top", type=int, default=15, help="Top keywords to display per category")
    p_insp.set_defaults(func=cmd_inspect)

    p_conv = sub.add_parser("convert", help="Convert weight table losslessly between jsonl, csv, and bin")
    p_conv.add_argument("--input", required=True, help="Input weight table path")
    p_conv.add_argument("--output", required=True, help="Output weight table path")
    p_conv.add_argument("--format", required=True, choices=("jsonl", "csv", "bin"), help="Output format")
    p_conv.set_defaults(func=cmd_convert)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
