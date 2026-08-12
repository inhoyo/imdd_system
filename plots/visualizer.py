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


def plot_eye_diagrams(sig, out_dir: str, dpi: int = 140) -> list:
    """One classic overlaid-trace eye diagram PER DSP stage that called
    `core.dsp_utils.capture_eye_trace` (`sig.metadata['eye_captures']`),
    in pipeline order -- genuinely simulated data at every stage, not a
    single idealized/fabricated eye (R2). A partially open or asymmetric
    eye at an early (not-yet-matched-filtered / not-yet-timing-corrected)
    stage is real signal evolution through the chain, not a plotting bug --
    see `core.dsp_utils.capture_eye_trace`'s docstring."""
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    captures = sig.metadata.get("eye_captures", [])
    paths = []
    for i, cap in enumerate(captures):
        traces, sps_ = cap["traces"], cap["sps"]
        if len(traces) == 0:
            continue
        t_ui = (np.arange(traces.shape[1]) - sps_) / sps_

        fig, ax = plt.subplots(figsize=(7, 5))
        alpha = float(np.clip(30.0 / len(traces), 0.01, 0.6))
        for tr in traces:
            ax.plot(t_ui, tr, color=ACCENT, alpha=alpha, linewidth=0.8)
        ax.set_xlabel("Time (UI)")
        ax.set_ylabel(f"{cap['domain']} ({cap['units']})")
        ax.set_title(f"Eye diagram: {cap['label']} ({len(traces)} traces, {sps_} samples/UI)")
        path = os.path.join(out_dir, f"eye_{i:02d}_{cap['label']}.png")
        _save(fig, path)
        paths.append(path)
    return paths


def plot_constellation(sig, out_dir: str, dpi: int = 140):
    """Optical-field constellation (Re(E) vs Im(E)) at symbol-center
    instants, pre-photodetector -- shows phase/chirp effects that the
    intensity-only Rx-side histogram can't (PAM4 IMDD has no I/Q Rx, so
    this is the one place in the chain a genuine 2-D constellation exists)."""
    import matplotlib.pyplot as plt
    apply_theme(dpi)
    cap = sig.metadata.get("constellation_capture")
    if not cap or len(cap["field"]) == 0:
        return None
    field, symbols = cap["field"], cap["symbols"]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for k in range(4):
        mask = symbols == k
        if not np.any(mask):
            continue
        ax.scatter(field[mask].real * 1e3, field[mask].imag * 1e3, s=8, alpha=0.5,
                   color=LEVEL_COLORS[k], label=f"level {k}", edgecolors="none")
    ax.set_xlabel(r"Re(E) ($\sqrt{mW}$)")
    ax.set_ylabel(r"Im(E) ($\sqrt{mW}$)")
    ax.set_title(f"Optical field constellation, pre-PD ({len(field)} symbols)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(markerscale=2)
    path = os.path.join(out_dir, "constellation.png")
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
    dpi = cfg.plots.dpi
    paths = list(plot_eye_diagrams(sig, out_dir, dpi))
    for p in (
        plot_constellation(sig, out_dir, dpi),
        plot_soft_symbol_histogram(sig, metrics, out_dir, dpi),
        plot_psd(sig, out_dir, dpi),
        plot_link_budget(metrics, out_dir, dpi),
        plot_ber_bar(metrics, cfg, out_dir, dpi),
    ):
        if p:
            paths.append(p)
    return paths
