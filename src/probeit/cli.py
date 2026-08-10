"""Command line interface.

Built on ``argparse`` rather than a CLI framework so that ``pip install
probeit`` gives you a working command with no extra dependencies.

    probeit datasets
    probeit run    --dataset agreement-minimal-pairs --model gpt2 --all
    probeit audit  --datasets all --models gpt2,EleutherAI/pythia-160m
    probeit studies
    probeit verify studies/self_reference_4way
    probeit figures results/gpt2.json --out figs/
    probeit cache info
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

__all__ = ["main"]


def _print(*parts: Any) -> None:
    print(*parts, flush=True)


# -- commands ---------------------------------------------------------------


def cmd_datasets(args) -> int:
    from probeit.data import registry

    if args.studies:
        _load_studies(args.studies_dir)
    _print(registry.describe_all())
    if args.verbose:
        for entry in registry.list_datasets():
            dataset = registry.load(entry.name)
            _print()
            _print(dataset.describe())
    return 0


def cmd_studies(args) -> int:
    from probeit.study.spec import discover

    specs = discover(args.dir)
    if not specs:
        _print(f"no studies found under {args.dir!r}")
        return 0
    _print(f"{'name':<28} {'dataset':<28} {'model':<24} pinned")
    _print("-" * 96)
    for spec in specs:
        _print(
            f"{spec.name:<28} {spec.dataset:<28} {spec.model:<24} "
            f"{len(spec.expected)} values (tol {spec.tolerance})"
        )
    return 0


def cmd_run(args) -> int:
    import probeit as pb
    from probeit.report import schema

    _load_studies(args.studies_dir)
    dataset = pb.datasets.load(args.dataset)
    _print(dataset.describe())
    _print()

    activations = _get_activations(args, dataset)
    _print(f"activations: {activations}")
    _print()

    wanted = _selected_analyses(args)
    results: list[Any] = []
    result: Any

    if "audit" in wanted:
        result = pb.probe.audit(activations, dataset, model_name=args.model)
        _print(result.summary())
        _print()
        results.append(result)
    if "probe" in wanted:
        result = pb.probe.linear(activations, dataset)
        _print(result.summary())
        _print()
        results.append(result)
    if "cka" in wanted:
        result = pb.geometry.cka(activations, dataset, method=args.cka_method)
        _print(result.summary())
        _print()
        results.append(result)
    if "rsa" in wanted:
        result = pb.geometry.rsa(activations, dataset, n_permutations=args.permutations)
        _print(result.summary())
        _print()
        results.append(result)
    if "projection" in wanted:
        result = pb.geometry.project(activations, dataset)
        _print(result.summary())
        _print()
        results.append(result)

    if args.out:
        path = schema.save(
            results,
            args.out,
            model={"name": args.model, "backend": args.backend},
            dataset={"name": args.dataset, "hash": dataset.content_hash()},
        )
        _print(f"wrote {path}")
    return 0


def cmd_audit(args) -> int:
    import probeit as pb
    from probeit.report import schema, tables

    _load_studies(args.studies_dir)

    names = (
        [entry.name for entry in pb.datasets.list_datasets(include_diagnostic=False)]
        if args.datasets == "all"
        else [n.strip() for n in args.datasets.split(",")]
    )
    models = [m.strip() for m in args.models.split(",")]

    audits = []
    for model_id in models:
        model = _load_model(model_id, args.backend, args.dtype, args.device)
        for name in names:
            dataset = pb.datasets.load(name)
            _print(f"-- {name} on {model_id}")
            activations = pb.extract(
                model,
                dataset,
                layers=args.layers,
                max_length=args.max_length,
                batch_size=args.batch_size,
                cache=not args.no_cache,
            )
            result = pb.probe.audit(activations, dataset, model_name=model_id)
            _print(result.summary())
            _print()
            audits.append(result)

    _print()
    _print("=" * 100)
    _print("SELECTIVITY AUDIT")
    _print("=" * 100)
    _print(tables.audit_table(audits, fmt=args.format))

    if args.out:
        path = schema.save(audits, args.out, config={"models": models, "datasets": names})
        _print()
        _print(f"wrote {path}")
    return 0


def cmd_verify(args) -> int:
    from probeit.study.spec import discover, load_spec
    from probeit.study.verify import verify

    specs = discover(args.path) if Path(args.path).name == "" else None
    if specs is None:
        target = Path(args.path)
        specs = (
            discover(target)
            if target.is_dir() and not _is_study_dir(target)
            else [load_spec(target)]
        )

    if not specs:
        _print(f"no studies found at {args.path!r}")
        return 1

    failed = 0
    for spec in specs:
        result = verify(spec, tolerance=args.tolerance)
        _print(result.summary())
        _print()
        if not result.passed:
            failed += 1
    if failed:
        _print(f"{failed}/{len(specs)} studies failed verification")
    return 1 if failed else 0


def cmd_figures(args) -> int:
    from probeit.report.figures import figure_set

    written = figure_set(args.record, args.out)
    for path in written:
        _print(f"wrote {path}")
    if not written:
        _print("record contained nothing plottable")
    return 0


def cmd_cache(args) -> int:
    from probeit.extraction.cache import cache_root, clear_cache

    root = cache_root()
    if args.action == "info":
        entries = sorted(root.glob("*.npz")) if root.exists() else []
        total = sum(p.stat().st_size for p in entries)
        _print(f"cache root  {root}")
        _print(f"entries     {len(entries)}")
        _print(f"size        {total / 1e6:.1f} MB")
    elif args.action == "clear":
        _print(f"removed {clear_cache()} files from {root}")
    return 0


# -- helpers ----------------------------------------------------------------


def _is_study_dir(path: Path) -> bool:
    return (path / "study.py").exists() or (path / "study.json").exists()


def _load_studies(directory: str | None) -> None:
    """Import studies so they can register their datasets."""
    if not directory:
        return
    from probeit.study.spec import discover

    discover(directory)


def _selected_analyses(args) -> set[str]:
    if args.all:
        return {"audit", "cka", "rsa", "projection"}
    chosen = {
        name for name in ("probe", "audit", "cka", "rsa", "projection") if getattr(args, name)
    }
    return chosen or {"audit"}


def _load_model(model_id: str, backend: str, dtype: str, device: str | None):
    import probeit as pb

    _print(f"loading {model_id} ({backend})")
    return pb.load(model_id, backend=backend, dtype=dtype, device=device)


def _get_activations(args, dataset):
    import probeit as pb

    model = _load_model(args.model, args.backend, args.dtype, args.device)
    return pb.extract(
        model,
        dataset,
        layers=args.layers,
        pooling=args.pooling,
        max_length=args.max_length,
        batch_size=args.batch_size,
        cache=not args.no_cache,
        verbose=True,
    )


def _add_model_arguments(parser) -> None:
    parser.add_argument("--model", default="gpt2", help="Hugging Face id or TransformerLens alias")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "tlens"])
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--device", default=None)
    parser.add_argument("--layers", default="all", help="'all', '0-11', '0,4,8' or 'embed'")
    parser.add_argument(
        "--pooling", default="mean", choices=["mean", "bos_masked_mean", "last", "max"]
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--studies-dir", default="studies", help="where to look for studies")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probeit",
        description="Probing classifiers you can trust: selectivity, leakage-free CV, honest statistics.",
    )
    from probeit._version import __version__

    parser.add_argument("--version", action="version", version=f"probeit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("datasets", help="list registered datasets")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--studies", action="store_true", help="also load studies")
    p.add_argument("--studies-dir", default="studies")
    p.set_defaults(func=cmd_datasets)

    p = sub.add_parser("studies", help="list discovered studies")
    p.add_argument("--dir", default="studies")
    p.set_defaults(func=cmd_studies)

    p = sub.add_parser("run", help="run analyses on one dataset and model")
    p.add_argument("--dataset", required=True)
    _add_model_arguments(p)
    p.add_argument("--all", action="store_true", help="audit + cka + rsa + projection")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--cka", action="store_true")
    p.add_argument("--rsa", action="store_true")
    p.add_argument("--projection", action="store_true")
    p.add_argument("--cka-method", default="linear", choices=["linear", "debiased", "rbf"])
    p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--out", default=None, help="write a JSON result record here")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("audit", help="the selectivity audit across datasets and models")
    p.add_argument("--datasets", default="all")
    p.add_argument("--models", default="gpt2")
    _add_model_arguments(p)
    p.add_argument("--format", default="markdown", choices=["markdown", "text"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("verify", help="re-run a study and diff against its expectations")
    p.add_argument("path", help="a study directory, study.py, study.json, or a studies/ root")
    p.add_argument("--tolerance", type=float, default=None)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("figures", help="draw figures from a result record")
    p.add_argument("record")
    p.add_argument("--out", default="figs")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("cache", help="inspect or clear the activation cache")
    p.add_argument("action", choices=["info", "clear"])
    p.set_defaults(func=cmd_cache)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        _print("\ninterrupted")
        return 130
    except Exception as exc:
        _print(f"error: {type(exc).__name__}: {exc}")
        if "--traceback" in (argv or sys.argv):  # pragma: no cover
            raise
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
