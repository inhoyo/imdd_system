"""Pipeline runner: assembles the full §4 block order (including the three
PNP insertion points) and writes a self-contained run directory:

    results/runs/<timestamp>_<shorthash>/
        manifest.json   resolved config, git hash, seed, package versions
        summary.txt     human-readable report
        metrics.json    MetricsResult, machine-readable
        plots/*.png
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import warnings
from datetime import datetime, timezone

import numpy as np

from channel.fiber import Fiber
from channel.laser import Laser
from channel.modulator import Modulator
from channel.photodetector import Photodetector
from core.config import Config, provenance_banner
from metrics.aggregate import compute_metrics
from pnp.optical_equalizer import PNPElectricalSurrogate, PNPOpticalEqualizer
from receiver.fec import FECAnalyzer
from receiver.rx_dsp import RxDSP
from transmitter.bit_source import BitSource
from transmitter.dac import DAC
from transmitter.mapper import Mapper
from transmitter.pulse_shaper import PulseShaper
from transmitter.tx_dsp import TxDSP


def _git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _package_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "yaml", "matplotlib"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = "not installed"
    return versions


def run_pipeline(cfg: Config, run_dir: str = None, save_outputs: bool = True):
    """Run the full simulation for one resolved `Config`. Returns
    `(sig, metrics, warning_list, run_dir)`."""
    caught_warnings = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        sig = BitSource(cfg).generate()
        sig = Mapper(cfg).map(sig)
        sig = PulseShaper(cfg).shape(sig)
        sig = TxDSP(cfg).process(sig)
        sig = DAC(cfg).convert(sig)
        sig = Laser(cfg).emit(sig)

        if cfg.pnp.enabled and cfg.pnp.position == "pre_fiber":
            sig = PNPOpticalEqualizer(cfg).apply(sig)

        sig = Modulator(cfg).modulate(sig)
        sig = Fiber(cfg).propagate(sig)

        if cfg.pnp.enabled and cfg.pnp.position == "pre_pd":
            sig = PNPOpticalEqualizer(cfg).apply(sig)

        sig = Photodetector(cfg).detect(sig)

        if cfg.pnp.enabled and cfg.pnp.position == "post_pd":
            sig = PNPElectricalSurrogate(cfg).apply(sig)

        sig = RxDSP(cfg).process(sig)
        sig = FECAnalyzer(cfg).evaluate(sig)
        metrics = compute_metrics(sig, cfg)

        caught_warnings = [str(wi.message) for wi in w]

    if save_outputs:
        run_dir = run_dir or _default_run_dir(cfg)
        _write_outputs(sig, metrics, cfg, caught_warnings, run_dir)

    return sig, metrics, caught_warnings, run_dir


def _default_run_dir(cfg: Config) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_hash = _git_hash()
    name = f"{ts}_{short_hash}"
    return os.path.join("results", "runs", name)


def _write_outputs(sig, metrics, cfg, caught_warnings, run_dir: str):
    os.makedirs(run_dir, exist_ok=True)
    plots_dir = os.path.join(run_dir, "plots")

    manifest = {
        "scenario_name": cfg.meta.scenario_name,
        "git_hash": _git_hash(),
        "seed": cfg.simulation.seed,
        "package_versions": _package_versions(),
        "config": dataclasses.asdict(cfg),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(run_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    metrics_dict = _json_safe(metrics.to_dict())
    with open(os.path.join(run_dir, "metrics.json"), "w") as fh:
        json.dump(metrics_dict, fh, indent=2, default=str)

    n_err_checks = sum(1 for c in sig.checks if c.severity == "error" and not c.passed)
    n_warn_checks = sum(1 for c in sig.checks if c.severity == "warn" and not c.passed)

    summary_lines = [
        provenance_banner(cfg), "",
        f"pre-FEC BER: {metrics.ber.ber:.6e}  "
        f"(n_errors={metrics.ber.n_errors}, 95% CI=[{metrics.ber.ci_lo:.3e}, {metrics.ber.ci_hi:.3e}]) "
        f"{'LOW-CONFIDENCE' if metrics.ber.low_confidence else ''}",
        f"Q-factor: {metrics.q_factor_dB:.3f} dB ({cfg.metrics.q_factor_convention})",
        f"SER estimate (Gray, high-SNR approx): {metrics.ser_estimate:.6e}",
    ]
    if metrics.tdecq_approx_dB is not None:
        summary_lines.append(f"TDECQ_approx: {metrics.tdecq_approx_dB:.3f} dB (NOT standards-conformant, see metrics/tdecq.py)")
    summary_lines += ["", metrics.link_budget.as_table_str(), ""]
    if metrics.fec_result.get("post_fec_ber_model_estimate") is not None:
        summary_lines.append(
            f"FEC ({metrics.fec_result['code']}) semi-analytic post-FEC BER MODEL ESTIMATE: "
            f"{metrics.fec_result['post_fec_ber_model_estimate']:.3e} "
            "(assumes i.i.d. bit errors -- see receiver/fec.py)"
        )
    if metrics.fec_result.get("margin_dB") is not None:
        summary_lines.append(f"Margin vs FEC threshold: {metrics.fec_result['margin_dB']:.2f} dB")
    if metrics.pnp_result is not None:
        summary_lines += ["", f"PNP result: {json.dumps(_json_safe(metrics.pnp_result), default=str)[:2000]}"]
    summary_lines += ["", f"Checks: {n_err_checks} FAILED (error), {n_warn_checks} flagged (warn)"]
    if caught_warnings:
        summary_lines += ["", "Warnings raised during the run:"] + [f"  - {w}" for w in caught_warnings]

    with open(os.path.join(run_dir, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary_lines) + "\n")

    if cfg.plots.enabled:
        from plots.visualizer import generate_all_plots
        generate_all_plots(sig, metrics, cfg, plots_dir)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, complex):
        return {"re": obj.real, "im": obj.imag}
    if dataclasses.is_dataclass(obj):
        return _json_safe(dataclasses.asdict(obj))
    return obj
