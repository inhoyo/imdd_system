"""ParameterSweep: run the pipeline over a list of values for one dotted
config path (e.g. "channel.fiber_length_km" or "pnp.enabled"), writing a
sweep.csv plus a manifest, matching the results/sweeps/<timestamp>_<param>/
layout.
"""
from __future__ import annotations

import copy
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from core.config import Config
from simulation.pipeline import _git_hash, _json_safe


def _get_path(cfg: Config, path: str):
    obj = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _set_path(cfg: Config, path: str, value: Any) -> Config:
    cfg = copy.deepcopy(cfg)
    parts = path.split(".")
    obj = cfg
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)
    return cfg


def _run_one(args):
    cfg, param_path, value = args
    from simulation.pipeline import run_pipeline
    sig, metrics, warnings_list, _ = run_pipeline(cfg, save_outputs=False)
    row = {
        param_path: value,
        "pre_fec_ber": metrics.ber.ber,
        "n_errors": metrics.ber.n_errors,
        "n_trials": metrics.ber.n_trials,
        "low_confidence": metrics.ber.low_confidence,
        "q_factor_dB": metrics.q_factor_dB,
        "tdecq_approx_dB": metrics.tdecq_approx_dB,
        "post_fec_ber_model_estimate": metrics.fec_result.get("post_fec_ber_model_estimate"),
        "margin_dB": metrics.fec_result.get("margin_dB"),
        "n_warnings": len(warnings_list),
        "n_check_errors": sum(1 for c in sig.checks if c.severity == "error" and not c.passed),
    }
    return row


class ParameterSweep:
    def __init__(self, base_cfg: Config, param_path: str, values: list):
        self.base_cfg = base_cfg
        self.param_path = param_path
        self.values = values

    def run(self, parallel: bool = False, max_workers: int = None) -> list:
        jobs = [(_set_path(self.base_cfg, self.param_path, v), self.param_path, v) for v in self.values]
        if parallel:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                rows = list(ex.map(_run_one, jobs))
        else:
            rows = [_run_one(job) for job in jobs]
        return rows

    def run_and_save(self, out_dir: str = None, parallel: bool = False, max_workers: int = None) -> str:
        rows = self.run(parallel=parallel, max_workers=max_workers)
        out_dir = out_dir or self._default_dir()
        os.makedirs(out_dir, exist_ok=True)

        csv_path = os.path.join(out_dir, "sweep.csv")
        fieldnames = list(rows[0].keys()) if rows else [self.param_path]
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(_json_safe(row))

        manifest = {
            "param_path": self.param_path, "values": _json_safe(self.values),
            "git_hash": _git_hash(), "generated_at": datetime.now(timezone.utc).isoformat(),
            "base_scenario": self.base_cfg.meta.scenario_name,
        }
        with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2, default=str)

        if self.base_cfg.plots.enabled:
            self._plot(rows, out_dir)

        return out_dir

    def _default_dir(self) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_param = self.param_path.replace(".", "_")
        return os.path.join("results", "sweeps", f"{ts}_{safe_param}")

    def _plot(self, rows: list, out_dir: str):
        import matplotlib.pyplot as plt
        from plots.theme import ACCENT, apply_theme
        apply_theme(self.base_cfg.plots.dpi)
        os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
        xs = [r[self.param_path] for r in rows]
        ys = [r["pre_fec_ber"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(xs, ys, "o-", color=ACCENT)
        ax.axhline(self.base_cfg.fec.pre_fec_ber_threshold, color="#ff7a45", linestyle="--", label="FEC threshold")
        ax.set_xlabel(self.param_path)
        ax.set_ylabel("pre-FEC BER")
        ax.set_title(f"Sweep: {self.param_path}")
        ax.legend()
        fig.savefig(os.path.join(out_dir, "plots", "ber_vs_param.png"), bbox_inches="tight")
        plt.close(fig)
