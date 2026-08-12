"""PNP-PIC optical equalizer: a passive, MZI-based tapped-delay-line FIR
filter operating directly on the complex optical field, before the
photodetector's nonlinear square-law detection.

    E_out(t) = sum_{k=0}^{N-1} w_k * f_k * E_in(t - k*tap_delay)

`w_k` are the trained (programmable) complex tap weights; `f_k` are the
FIXED per-tap physical factors from `pnp/physical_model.py` (insertion loss,
fabrication phase/amplitude error). Because this is a passive delay LINE
(light can only be delayed, never advanced), every tap except k=0 can only
cancel POST-cursor ISI, not pre-cursor -- a real physical constraint of this
architecture, not an implementation gap.

Training (R6: preamble only) fits the tap weights against a target built
from the signal's OWN achieved per-level power in the preamble (same
grouping-by-known-symbol technique `channel/modulator.py`'s RLM diagnostic
and `receiver/slicer.py`'s RLM thresholds use) -- i.e. "make every sample as
close as the best already-achieved level power for its symbol," a direct
photonic analogue of the Rx FFE's LMS training, evaluated at the known
symbol-center instants only (`core/dsp_utils.symbol_center_indices`).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import capture_eye_trace, symbol_center_indices
from core.signal import Domain, LogEntry, Signal
from pnp.physical_model import build_physical_model
from pnp.training import train_gradient, train_ls_field, train_spsa


def _tap_kernel(w: np.ndarray, passive_factor: np.ndarray, step: int) -> np.ndarray:
    n_taps = len(w)
    kernel = np.zeros((n_taps - 1) * step + 1, dtype=complex)
    kernel[::step] = w * passive_factor
    return kernel


def _apply_taps(field: np.ndarray, w: np.ndarray, passive_factor: np.ndarray, step: int) -> np.ndarray:
    kernel = _tap_kernel(w, passive_factor, step)
    out_full = np.convolve(field, kernel, mode="full")
    return out_full[:len(field)]


class PNPOpticalEqualizer:
    def __init__(self, cfg):
        self.cfg = cfg

    def apply(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.OPTICAL_FIELD)
        t0 = time.perf_counter()
        pnp = self.cfg.pnp
        checks = PhysicsCheck("PNPOpticalEqualizer")

        symbol_period = 1.0 / sig.symbol_rate
        tap_delay_s = symbol_period / 2.0 if pnp.tap_spacing == "T/2" else symbol_period
        step = int(round(tap_delay_s * sig.fs))
        checks.assert_true(
            "tap_delay_is_integer_samples", abs(tap_delay_s * sig.fs - step) < 1e-6,
            "PNP tap delay does not land on an integer number of simulation "
            "samples", severity="error", value=tap_delay_s * sig.fs,
        )

        phys_rng = sig.rng.get("pnp_phase_error")
        physical_model = build_physical_model(self.cfg, phys_rng)
        passive_factor = physical_model.per_tap_passive_factor(include_insertion_loss=pnp.charge_insertion_loss)
        if not pnp.charge_insertion_loss:
            checks.assert_true(
                "power_matched_ab_comparison", False,
                "pnp.charge_insertion_loss=False: this run does NOT charge the "
                "PNP's own insertion loss, so a PNP-on vs PNP-off A/B "
                "comparison using this run is not power-matched (config's own "
                "documented caveat)", severity="warn",
            )

        field = sig.optical_field
        idx_centers = symbol_center_indices(len(sig.symbols), sig.sps, sig.delay_samples, len(field))
        n_preamble = min(sig.preamble_len_sym, len(idx_centers))
        idx_train = idx_centers[:n_preamble]
        symbols_train = sig.symbols[:n_preamble]

        p_inst = np.abs(field[idx_train]) ** 2
        level_target_power = np.array([
            np.mean(p_inst[symbols_train == k]) if np.any(symbols_train == k) else np.nan
            for k in range(4)
        ])
        checks.assert_true(
            "pnp_target_levels_estimated", np.all(np.isfinite(level_target_power)),
            "one or more PAM4 levels never occurred in the preamble seen by "
            "the PNP block; cannot build a training target", severity="error",
        )
        target_power = level_target_power[symbols_train]

        preamble_end = n_preamble * sig.sps + (pnp.n_taps * step)  # small guard for FIR history
        field_train = field[:min(preamble_end, len(field))]

        objective = self.cfg.training.objective

        def objective_fn(w: np.ndarray) -> float:
            filtered = _apply_taps(field_train, w, passive_factor, step)
            valid = idx_train < len(filtered)
            p = np.abs(filtered[idx_train[valid]]) ** 2
            return float(np.mean((p - target_power[valid]) ** 2))

        if pnp.weights_init != "identity":
            raise NotImplementedError(f"pnp.weights_init={pnp.weights_init!r} not implemented; only 'identity'")
        w0 = np.zeros(pnp.n_taps, dtype=complex)
        w0[0] = 1.0

        method = self.cfg.training.method
        history = None
        if method == "spsa":
            w_trained, history = train_spsa(
                objective_fn, w0, self.cfg.training.max_iter, self.cfg.training.step_size,
                sig.rng.get("pnp_training"), pnp.passive_constraint,
            )
        elif method == "gradient":
            w_trained, history = train_gradient(
                objective_fn, w0, self.cfg.training.max_iter, self.cfg.training.step_size, pnp.passive_constraint,
            )
        elif method == "ls_field":
            if objective != "mse_field":
                checks.assert_true(
                    "ls_field_objective_consistent", False,
                    "training.method='ls_field' solves a field-domain least-"
                    "squares problem regardless of training.objective; "
                    f"configured objective={objective!r} is ignored",
                    severity="warn",
                )
            n_eq = len(idx_train)
            A = np.zeros((n_eq, pnp.n_taps), dtype=complex)
            for k in range(pnp.n_taps):
                src_idx = idx_train - k * step
                valid = src_idx >= 0
                A[valid, k] = field_train[src_idx[valid]] * passive_factor[k]
            target_field = np.sqrt(target_power) * np.exp(1j * np.angle(field_train[idx_train]))
            w_trained = train_ls_field(A, target_field, pnp.passive_constraint)
        else:
            raise ValueError(f"unknown training.method={method!r}")

        final_loss = objective_fn(w_trained)
        initial_loss = objective_fn(w0)

        field_out = _apply_taps(field, w_trained, passive_factor, step)
        realized_w = w_trained * passive_factor
        dominant_tap = int(np.argmax(np.abs(realized_w)))
        delay_estimate_samples = dominant_tap * step  # approximation, see module docstring

        sig.optical_field = field_out
        sig.data = field_out
        sig.delay_samples += delay_estimate_samples
        sig.update_power_dBm()
        sig.assert_invariants()

        checks.assert_true(
            "passivity_respected", np.sum(np.abs(w_trained)) <= 1.0 + 1e-6,
            "trained PNP weights violate sum|w_k| <= 1 (passive-device energy "
            "conservation) -- projection bug", severity="error",
            value=float(np.sum(np.abs(w_trained))), threshold=1.0,
        )
        checks.assert_true(
            "training_improved_objective", final_loss <= initial_loss * 1.0001,
            "PNP training did not improve the training objective over the "
            "identity-weight starting point (R8: report this plainly, do not "
            "hide it)", severity="warn", value=final_loss, threshold=initial_loss,
        )

        insertion_loss_dB = physical_model.total_insertion_loss_dB()
        sig.metadata["pnp_result"] = {
            "position": pnp.position, "weights": w_trained.tolist(),
            "insertion_loss_dB_per_tap": insertion_loss_dB.tolist(),
            "initial_training_loss": initial_loss, "final_training_loss": final_loss,
            "training_method": method,
        }

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("PNPOpticalEqualizer")
        sig.log.append(LogEntry(
            block="PNPOpticalEqualizer",
            params={"n_taps": pnp.n_taps, "tap_spacing": pnp.tap_spacing, "position": pnp.position,
                    "training_method": method},
            duration_s=time.perf_counter() - t0,
            diagnostics={"initial_loss": initial_loss, "final_loss": final_loss,
                         "weights_abs": np.abs(w_trained).tolist()},
        ))
        capture_eye_trace(sig, self.cfg, f"PNP_{pnp.position}_optical_power", use_intensity=True)
        return sig


class PNPElectricalSurrogate:
    """Ablation control for `pnp.position='post_pd'` (§4 pipeline): the SAME
    tap count / spacing / passive-weight-budget FIR, but applied to the
    already-squared PHOTOCURRENT_A signal instead of the coherent optical
    field.

    Its purpose is isolating WHICH part of the PNP-PIC's value proposition
    is "operate on the field before the nonlinear detector" versus just
    "have N adaptive taps of equalization": a real electrical FIR of the
    same tap budget can cancel amplitude-domain post-cursor ISI in the
    photocurrent, but -- unlike the optical version -- can never undo a
    dispersion-induced phase relationship that already collapsed through
    the detector's |E|^2 nonlinearity. Idealized (no waveguide/splitter
    hardware loss model): the comparison this exists for is about domain
    placement, not about re-litigating the optical version's insertion-loss
    finding.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def apply(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.PHOTOCURRENT_A)
        t0 = time.perf_counter()
        pnp = self.cfg.pnp
        checks = PhysicsCheck("PNPElectricalSurrogate")

        symbol_period = 1.0 / sig.symbol_rate
        tap_delay_s = symbol_period / 2.0 if pnp.tap_spacing == "T/2" else symbol_period
        step = int(round(tap_delay_s * sig.fs))

        x = sig.data.real
        idx_centers = symbol_center_indices(len(sig.symbols), sig.sps, sig.delay_samples, len(x))
        n_preamble = min(sig.preamble_len_sym, len(idx_centers))
        idx_train = idx_centers[:n_preamble]
        symbols_train = sig.symbols[:n_preamble]

        i_inst = x[idx_train]
        level_target = np.array([
            np.mean(i_inst[symbols_train == k]) if np.any(symbols_train == k) else np.nan
            for k in range(4)
        ])
        target = level_target[symbols_train]

        def _apply_real_taps(sig_x, w):
            kernel = np.zeros((pnp.n_taps - 1) * step + 1)
            kernel[::step] = w
            out = np.convolve(sig_x, kernel, mode="full")
            return out[:len(sig_x)]

        preamble_end = min(n_preamble * sig.sps + pnp.n_taps * step, len(x))
        x_train = x[:preamble_end]

        def objective_fn_real(w_complex: np.ndarray) -> float:
            w = w_complex.real
            filtered = _apply_real_taps(x_train, w)
            valid = idx_train < len(filtered)
            return float(np.mean((filtered[idx_train[valid]] - target[valid]) ** 2))

        w0 = np.zeros(pnp.n_taps, dtype=complex)
        w0[0] = 1.0
        w_trained, history = train_spsa(
            objective_fn_real, w0, self.cfg.training.max_iter, self.cfg.training.step_size,
            sig.rng.get("pnp_training"), pnp.passive_constraint,
        )
        w_real = w_trained.real

        sig.data = _apply_real_taps(x, w_real)
        sig.assert_invariants()

        checks.assert_true(
            "passivity_respected", np.sum(np.abs(w_real)) <= 1.0 + 1e-6,
            "electrical surrogate weights violate sum|w_k| <= 1", severity="error",
            value=float(np.sum(np.abs(w_real))),
        )
        sig.metadata["pnp_result"] = {
            "position": "post_pd", "weights": w_real.tolist(), "is_electrical_surrogate": True,
        }
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("PNPElectricalSurrogate")
        sig.log.append(LogEntry(
            block="PNPElectricalSurrogate", params={"n_taps": pnp.n_taps},
            duration_s=time.perf_counter() - t0, diagnostics={"final_loss": objective_fn_real(w_trained)},
        ))
        capture_eye_trace(sig, self.cfg, "PNP_post_pd_electrical_surrogate")
        return sig
