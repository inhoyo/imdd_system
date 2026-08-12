"""End-to-end pipeline smoke tests: must run without crashing, produce a
BER in [0,1] with an honest confidence report, and R9's "no unconditional
success" -- error-severity checks must be surfaced, not swallowed."""
import pytest

from simulation.pipeline import run_pipeline


def test_pipeline_runs_end_to_end_no_plots(small_cfg):
    small_cfg.plots.enabled = False
    sig, metrics, warnings_list, run_dir = run_pipeline(small_cfg, save_outputs=False)
    assert 0.0 <= metrics.ber.ber <= 1.0
    assert metrics.ber.n_trials > 0
    assert metrics.ber.confidence == small_cfg.metrics.confidence_level


def test_pipeline_writes_expected_output_files(small_cfg, tmp_path):
    small_cfg.plots.enabled = False
    run_dir = str(tmp_path / "run")
    run_pipeline(small_cfg, run_dir=run_dir, save_outputs=True)
    import os
    assert os.path.exists(os.path.join(run_dir, "manifest.json"))
    assert os.path.exists(os.path.join(run_dir, "summary.txt"))
    assert os.path.exists(os.path.join(run_dir, "metrics.json"))


def test_pipeline_with_pnp_pre_pd_enabled_does_not_crash(small_cfg):
    small_cfg.plots.enabled = False
    small_cfg.pnp.enabled = True
    small_cfg.pnp.position = "pre_pd"
    small_cfg.training.max_iter = 20  # keep the smoke test fast
    sig, metrics, warnings_list, run_dir = run_pipeline(small_cfg, save_outputs=False)
    assert 0.0 <= metrics.ber.ber <= 1.0
    assert metrics.pnp_result is not None


def test_pipeline_with_pnp_post_pd_electrical_surrogate(small_cfg):
    small_cfg.plots.enabled = False
    small_cfg.pnp.enabled = True
    small_cfg.pnp.position = "post_pd"
    small_cfg.training.max_iter = 20
    sig, metrics, warnings_list, run_dir = run_pipeline(small_cfg, save_outputs=False)
    assert metrics.pnp_result["is_electrical_surrogate"] is True


def test_low_confidence_flagged_on_a_small_run(small_cfg):
    small_cfg.plots.enabled = False
    small_cfg.simulation.n_bits = 2000
    small_cfg.simulation.n_preamble_symbols = 200
    sig, metrics, warnings_list, run_dir = run_pipeline(small_cfg, save_outputs=False)
    if metrics.ber.n_errors < 20:
        assert metrics.ber.low_confidence


def test_no_block_raises_energy_conservation_error(small_cfg):
    small_cfg.plots.enabled = False
    sig, metrics, warnings_list, run_dir = run_pipeline(small_cfg, save_outputs=False)
    failed_errors = [c for c in sig.checks if c.severity == "error" and not c.passed]
    assert failed_errors == [], f"error-severity physics checks failed: {failed_errors}"
