"""Figures, drawn from records rather than from models.

Every function here takes a :class:`~probeit.report.schema.ResultRecord` (or a
path to one) and never touches a model, a GPU or an activation cache. Redrawing
a paper's whole figure set is then a one-second operation on a laptop, which is
the difference between a reviewer checking your plots and not.

``matplotlib`` is an optional extra; importing this module without it raises a
clear error rather than failing at draw time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from probeit.report.schema import ResultRecord, load

__all__ = [
    "figure_set",
    "plot_audit",
    "plot_cka",
    "plot_patching",
    "plot_probe",
    "plot_projection",
    "plot_rsa",
]

_ACCENT = "#1f6feb"
_MUTED = "#8b949e"
_WARN = "#d1242f"
_OK = "#1a7f37"


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("figures need matplotlib: pip install 'probeit[figures]'") from exc
    return plt


def _as_record(record: ResultRecord | str | Path) -> ResultRecord:
    return record if isinstance(record, ResultRecord) else load(record)


def _finish(fig, out: str | Path | None, dpi: int = 150):
    if out is not None:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    return fig


def plot_probe(record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0):
    """Layerwise accuracy with CI band, control accuracy, and selectivity."""
    plt = _plt()
    entry = _as_record(record).by_kind("probe")[index]

    layers = np.array(entry["layers"])
    accuracy = np.array(entry["accuracy"], dtype=float)
    low = np.array(entry["ci_low"], dtype=float)
    high = np.array(entry["ci_high"], dtype=float)

    has_control = entry.get("control_accuracy") is not None
    fig, axes = plt.subplots(1, 2 if has_control else 1, figsize=(11 if has_control else 6, 4))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    ax.plot(layers, accuracy, "o-", color=_ACCENT, label="task", zorder=3)
    ax.fill_between(layers, low, high, color=_ACCENT, alpha=0.18, lw=0)
    if has_control:
        ax.plot(
            layers,
            np.array(entry["control_accuracy"], dtype=float),
            "s--",
            color=_WARN,
            label="control task",
            zorder=3,
        )
    ax.axhline(
        entry["chance_accuracy"],
        ls=":",
        color=_MUTED,
        label=f"chance ({entry['chance_accuracy']:.2f})",
    )
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{entry['dataset']}  [{entry['pipeline']}]")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, ls=":")

    if has_control:
        ax = axes[1]
        selectivity = np.array(entry["selectivity"], dtype=float)
        sel_low = np.array(entry["selectivity_ci_low"], dtype=float)
        sel_high = np.array(entry["selectivity_ci_high"], dtype=float)
        colour = _OK if np.nanmax(selectivity) >= 0.15 else _WARN
        ax.plot(layers, selectivity, "o-", color=colour, zorder=3)
        ax.fill_between(layers, sel_low, sel_high, color=colour, alpha=0.18, lw=0)
        ax.axhline(0, color=_MUTED, lw=1)
        ax.set_xlabel("layer")
        ax.set_ylabel("selectivity  (task - control)")
        ax.set_title("selectivity, with paired bootstrap CI")
        ax.grid(alpha=0.25, ls=":")

    fig.tight_layout()
    return _finish(fig, out)


def plot_audit(record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0):
    """The audit figure: legacy vs corrected vs control, and the leak."""
    plt = _plt()
    entry = _as_record(record).by_kind("audit")[index]

    layers = np.array(entry["layers"])
    legacy = np.array(entry["legacy_by_layer"], dtype=float)
    corrected = np.array(entry["corrected_by_layer"], dtype=float)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(layers, legacy, "o-", color=_WARN, label="legacy (random split, global scaling)")
    left.plot(layers, corrected, "o-", color=_ACCENT, label="corrected (group split, in-fold)")
    if entry.get("control_by_layer") is not None:
        left.plot(
            layers,
            np.array(entry["control_by_layer"], dtype=float),
            "s--",
            color=_MUTED,
            label="control task",
        )
    left.axhline(entry["chance_accuracy"], ls=":", color=_MUTED, lw=1)
    left.fill_between(layers, corrected, legacy, color=_WARN, alpha=0.12, lw=0)
    left.set_xlabel("layer")
    left.set_ylabel("accuracy")
    left.set_ylim(0, 1.02)
    left.set_title(f"{entry['dataset']} on {entry['model']}")
    left.legend(frameon=False, fontsize=8)
    left.grid(alpha=0.25, ls=":")

    bars = {
        "legacy\npeak": entry["legacy_peak"],
        "corrected\npeak": entry["corrected_peak"],
        "control\npeak": entry.get("control_peak") or 0.0,
        "selectivity": entry.get("peak_selectivity") or 0.0,
    }
    colours = [
        _WARN,
        _ACCENT,
        _MUTED,
        _OK if (entry.get("peak_selectivity") or 0) >= 0.15 else _WARN,
    ]
    right.bar(list(bars), list(bars.values()), color=colours)
    right.axhline(entry["chance_accuracy"], ls=":", color=_MUTED, lw=1)
    for index_, value in enumerate(bars.values()):
        right.text(index_, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    right.set_ylim(0, 1.1)
    right.set_ylabel("accuracy")
    right.set_title(f"leak = {entry['leak']:+.3f}    {entry['verdict'].split(' -')[0]}")
    right.grid(alpha=0.25, ls=":", axis="y")

    fig.tight_layout()
    return _finish(fig, out)


def plot_cka(record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0):
    """Layerwise CKA with jackknife bands, the re-pairing null, and significance.

    Filled markers survive the null after correction; hollow ones do not. The
    dashed grey line is the mean CKA under a random re-pairing of the examples
    -- a score sitting on it is gross geometry, not matched structure.
    """
    plt = _plt()
    entry = _as_record(record).by_kind("cka")[index]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    layers = np.array(entry["layers"])
    has_statistics = entry.get("has_statistics", False)

    for name in entry["comparisons"]:
        values = np.array(entry["values"][name], dtype=float)
        (line,) = ax.plot(layers, values, "-", label=f"vs {name}", alpha=0.9)
        colour = line.get_color()

        if "ci_low" in entry:
            ax.fill_between(
                layers,
                np.array(entry["ci_low"][name], dtype=float),
                np.array(entry["ci_high"][name], dtype=float),
                color=colour,
                alpha=0.15,
                lw=0,
            )
        if has_statistics:
            significant = np.array(entry["significant"][name], dtype=bool)
            ax.plot(layers[significant], values[significant], "o", color=colour)
            ax.plot(layers[~significant], values[~significant], "o", mfc="white", mec=colour)
            ax.plot(
                layers,
                np.array(entry["null_mean"][name], dtype=float),
                ":",
                color=colour,
                lw=1,
                alpha=0.55,
            )
        else:
            ax.plot(layers, values, "o", color=colour)

    ax.set_xlabel("layer")
    ax.set_ylabel(f"CKA ({entry['method']})")
    title = f"{entry['dataset']} -- reference: {entry['reference']}"
    if has_statistics:
        title += f"\nfilled = beats the re-pairing null ({entry['correction']}, a={entry['alpha']})"
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    return _finish(fig, out)


def plot_projection(
    record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0
):
    """Silhouette by layer against the label-shuffled null."""
    plt = _plt()
    entry = _as_record(record).by_kind("projection")[index]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    layers = np.array(entry["layers"])
    silhouette = np.array(entry["silhouette"], dtype=float)

    if entry.get("has_statistics"):
        significant = np.array(entry["significant"], dtype=bool)
        ax.fill_between(
            layers,
            np.array(entry["ci_low"], dtype=float),
            np.array(entry["ci_high"], dtype=float),
            color=_ACCENT,
            alpha=0.15,
            lw=0,
        )
        ax.plot(
            layers,
            np.array(entry["null_mean"], dtype=float),
            ":",
            color=_MUTED,
            label="shuffled-label null",
        )
        ax.plot(layers, silhouette, "-", color=_ACCENT, label="silhouette")
        ax.plot(layers[significant], silhouette[significant], "o", color=_OK)
        ax.plot(layers[~significant], silhouette[~significant], "o", mfc="white", mec=_WARN)
        ax.set_title(
            f"{entry['dataset']} -- filled = beats shuffled labels "
            f"({entry['correction']}, a={entry['alpha']})",
            fontsize=10,
        )
    else:
        ax.plot(layers, silhouette, "o-", color=_ACCENT, label="silhouette")
        ax.set_title(entry["dataset"], fontsize=10)

    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel(f"silhouette ({entry['metric']})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    return _finish(fig, out)


def plot_rsa(record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0):
    """RSA correlations with significance after FDR correction marked."""
    plt = _plt()
    entry = _as_record(record).by_kind("rsa")[index]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    layers = np.array(entry["layers"])
    for name in entry["rdm_names"]:
        correlation = np.array(entry["correlations"][name], dtype=float)
        significant = np.array(entry["significant"][name], dtype=bool)
        (line,) = ax.plot(layers, correlation, "-", label=name, alpha=0.85)
        ax.plot(layers[significant], correlation[significant], "o", color=line.get_color())
        ax.plot(
            layers[~significant],
            correlation[~significant],
            "o",
            mfc="white",
            mec=line.get_color(),
        )
    ax.axhline(0, color=_MUTED, lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("Spearman r  (empirical vs hypothesis RDM)")
    ax.set_title(
        f"{entry['dataset']} -- filled = survives {entry['correction']} at alpha={entry['alpha']}"
    )
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    return _finish(fig, out)


def plot_patching(record: ResultRecord | str | Path, out: str | Path | None = None, index: int = 0):
    """Layerwise causal patching effect with bootstrap CIs."""
    plt = _plt()
    entry = _as_record(record).by_kind("patching")[index]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    layers = np.array(entry["layers"])
    effect = np.array(entry["effect"], dtype=float)
    low = np.array(entry["ci_low"], dtype=float)
    high = np.array(entry["ci_high"], dtype=float)

    if entry.get("has_statistics"):
        significant = np.array(entry["significant"], dtype=bool)
        colours: Any = [_ACCENT if flag else _MUTED for flag in significant]
    else:
        significant = None
        colours = _ACCENT

    ax.bar(layers, effect, color=colours, alpha=0.85)
    ax.errorbar(
        layers, effect, yerr=[effect - low, high - effect], fmt="none", ecolor="black", capsize=3
    )
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("layer patched")
    ax.set_ylabel(f"delta {entry['metric']}")

    title = f"{entry['dataset']} -- scope={entry['scope']}, n={entry['n_pairs']} pairs"
    if significant is not None:
        title += (
            f"\ncoloured = survives the sign-flip null ({entry['correction']}, a={entry['alpha']})"
        )
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, ls=":", axis="y")
    fig.tight_layout()
    return _finish(fig, out)


def figure_set(record: ResultRecord | str | Path, out_dir: str | Path) -> list[Path]:
    """Draw every figure the record supports. Returns the paths written."""
    resolved = _as_record(record)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    plotters: dict[str, Any] = {
        "probe": plot_probe,
        "audit": plot_audit,
        "cka": plot_cka,
        "rsa": plot_rsa,
        "projection": plot_projection,
        "patching": plot_patching,
    }

    written: list[Path] = []
    for kind, plotter in plotters.items():
        for index in range(len(resolved.by_kind(kind))):
            suffix = "" if index == 0 else f"_{index}"
            path = directory / f"{kind}{suffix}.png"
            plotter(resolved, out=path, index=index)
            written.append(path)
    return written
