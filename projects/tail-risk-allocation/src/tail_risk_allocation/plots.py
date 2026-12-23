"""Optional threshold-diagnostic plots (needs matplotlib, imported lazily)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .threshold import mean_residual_life, parameter_stability


def threshold_diagnostics(losses: np.ndarray, path: str | Path, title: str = "",
                          chosen: float | None = None) -> Path:
    """Save a three-panel figure: mean residual life, shape and modified scale against threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mrl = mean_residual_life(losses)
    stab = parameter_stability(losses, np.linspace(0.75, 0.985, 25))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    ax.plot(mrl["threshold"], mrl["mean_excess"], color="black", lw=1.2)
    ax.fill_between(mrl["threshold"], mrl["lower"], mrl["upper"], color="0.8")
    ax.set_title("Mean residual life")
    ax.set_xlabel("threshold u")
    ax.set_ylabel("mean excess")
    for ax, col, se, name in ((axes[1], "xi", "xi_se", "Shape xi"),
                              (axes[2], "mod_scale", "mod_scale_se", "Modified scale beta - xi u")):
        ax.errorbar(stab["threshold"], stab[col], yerr=1.96 * stab[se], fmt="o", ms=3,
                    color="black", ecolor="0.6", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("threshold u")
    if chosen is not None:
        for ax in axes:
            ax.axvline(chosen, color="tab:red", lw=1, ls="--")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
