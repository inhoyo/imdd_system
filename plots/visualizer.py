"""Plot generation from already-computed simulated data (R2: nothing here
recomputes or fabricates a metric -- it only visualizes `sig`/`MetricsResult`
contents that already exist).
"""
from __future__ import annotations

import os

import numpy as np

from plots.theme import ACCENT, ACCENT2, LEVEL_COLORS, apply_theme


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_soft_symbol_histogram(sig, metrics, out_dir: str, dpi: int = 140):
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    if "rx_soft_symbols" not in sig.metadata or sig.metadata.get("rx_soft_symbols_are_hard_decided"):
        return None
    n_pre = sig.preamble_len_sym
    soft = sig.metadata["rx_soft_symbols"][n_pre:]
    decided = sig.metadata["decided_symbols"][n_pre:]

    fig, ax = plt.subplots(figsize=(7, 4))
    for k in range(4):
        vals = soft[decided == k]
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=80, alpha=0.75, color=LEVEL_COLORS[k], label=f"level {k}")
    ax.set_xlabel("Rx soft decision value (normalized)")
    ax.set_ylabel("count")
    ax.set_title("Rx decision-variable histogram (payload)")
    ax.legend()
    path = os.path.join(out_dir, "soft_symbol_histogram.png")
    _save(fig, path)
    return path


def plot_psd(sig, out_dir: str, dpi: int = 140):
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    snaps = sig.metadata.get("snapshots", [])
    if not snaps:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for snap in snaps[-1:]:
        f, pxx = snap["psd_f"], snap["psd_pxx"]
        if len(f) == 0:
            continue
        ax.semilogy(f / 1e9, pxx, color=ACCENT)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("PSD")
    ax.set_title(f"PSD at final stage ({snaps[-1]['block']})")
    path = os.path.join(out_dir, "psd_final_stage.png")
    _save(fig, path)
    return path


def plot_link_budget(metrics, out_dir: str, dpi: int = 140):
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    stages = metrics.link_budget.power_stages_dBm
    if not stages:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    ax.bar(names, vals, color=ACCENT)
    ax.set_ylabel("Power (dBm)")
    ax.set_title("Link power budget")
    ax.tick_params(axis="x", rotation=30)
    path = os.path.join(out_dir, "link_budget.png")
    _save(fig, path)
    return path


def plot_ber_bar(metrics, cfg, out_dir: str, dpi: int = 140):
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    fig, ax = plt.subplots(figsize=(5, 4))
    ber = metrics.ber.ber
    threshold = cfg.fec.pre_fec_ber_threshold
    ax.bar(["measured", "FEC threshold"], [ber, threshold], color=[ACCENT, ACCENT2])
    ax.set_yscale("log")
    ax.set_ylabel("BER")
    lo, hi = metrics.ber.ci_lo, metrics.ber.ci_hi
    ax.errorbar([0], [ber], yerr=[[ber - lo], [hi - ber]], fmt="none", ecolor="white", capsize=4)
    label = "LOW-CONFIDENCE" if metrics.ber.low_confidence else f"n_errors={metrics.ber.n_errors}"
    ax.set_title(f"Pre-FEC BER ({label})")
    path = os.path.join(out_dir, "ber_summary.png")
    _save(fig, path)
    return path


def generate_all_plots(sig, metrics, cfg, out_dir: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fn in (plot_soft_symbol_histogram, plot_psd):
        p = fn(sig, out_dir, cfg.plots.dpi) if fn is plot_psd else fn(sig, metrics, out_dir, cfg.plots.dpi)
        if p:
            paths.append(p)
    for fn in (plot_link_budget,):
        p = fn(metrics, out_dir, cfg.plots.dpi)
        if p:
            paths.append(p)
    p = plot_ber_bar(metrics, cfg, out_dir, cfg.plots.dpi)
    if p:
        paths.append(p)
    return paths
