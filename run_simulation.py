#!/usr/bin/env python3
"""CLI entry point.

    python run_simulation.py --scenario config/scenarios/dr_1310nm_2km.yaml
    python run_simulation.py --scenario config/scenarios/cwdm_1270nm_40km.yaml --pnp
    python run_simulation.py --sweep channel.fiber_length_km --sweep-values 2,10,20,40
"""
from __future__ import annotations

import argparse
import sys

from core.config import ConfigError, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="LUXONNIC IMDD O-Band Transceiver Simulator")
    parser.add_argument("--config", default="config/default_config.yaml", help="base config YAML")
    parser.add_argument("--scenario", default=None, help="scenario override YAML (deep-merged onto --config)")
    parser.add_argument("--pnp", action="store_true", help="force pnp.enabled=True")
    parser.add_argument("--pnp-position", default=None, choices=["pre_fiber", "pre_pd", "post_pd"])
    parser.add_argument("--seed", type=int, default=None, help="override simulation.seed")
    parser.add_argument("--sweep", default=None, help="dotted config path to sweep, e.g. channel.fiber_length_km")
    parser.add_argument("--sweep-values", default=None, help="comma-separated values for --sweep")
    parser.add_argument("--parallel", action="store_true", help="run sweep jobs in parallel processes")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config, args.scenario)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return 1

    if args.pnp:
        cfg.pnp.enabled = True
    if args.pnp_position:
        cfg.pnp.position = args.pnp_position
    if args.seed is not None:
        cfg.simulation.seed = args.seed
    if args.no_plots:
        cfg.plots.enabled = False

    if args.sweep:
        if not args.sweep_values:
            print("--sweep requires --sweep-values", file=sys.stderr)
            return 1
        raw_values = args.sweep_values.split(",")
        values = []
        for v in raw_values:
            try:
                values.append(int(v))
            except ValueError:
                try:
                    values.append(float(v))
                except ValueError:
                    values.append(v == "true" if v in ("true", "false") else v)
        from simulation.sweep import ParameterSweep
        sweep = ParameterSweep(cfg, args.sweep, values)
        out_dir = sweep.run_and_save(parallel=args.parallel)
        print(f"Sweep complete -> {out_dir}")
        return 0

    from simulation.pipeline import run_pipeline
    sig, metrics, warnings_list, run_dir = run_pipeline(cfg)
    print(f"Run complete -> {run_dir}")
    print(f"pre-FEC BER: {metrics.ber.ber:.6e} (n_errors={metrics.ber.n_errors})")
    n_err_checks = sum(1 for c in sig.checks if c.severity == "error" and not c.passed)
    if n_err_checks:
        print(f"WARNING: {n_err_checks} error-severity physics checks failed during this run", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
