"""Symbol timing recovery on T/2-spaced ADC samples.

This simulator does not model a symbol-clock frequency offset between Tx and
Rx (no ppm/drift impairment in the config schema) -- the only timing unknown
is a roughly-constant sampling PHASE set by the free-running ADC clock
relative to the (unknown, to the Rx) Tx symbol clock. Given that, "recover
timing" reduces to *estimating one scalar fractional-sample offset* and
correcting it, rather than needing a full continuously-adapting NCO/loop-
filter tracking loop (R10, documented simplification: a textbook Gardner/
Mueller-Muller implementation is normally a recursive per-symbol loop meant
to track slow drift; here we instead grid-search the same error-detector
formula for its zero/minimum over the preamble, which is exact for a
time-invariant offset and is what a converged loop would settle to anyway).

- Gardner (non-data-aided), Gardner 1986, IEEE Trans. Commun.:
      e[k] = y_mid[k] * (y_on[k] - y_on[k-1])
- Mueller & Muller (decision-directed), Mueller & Muller 1976, IEEE Trans.
  Commun.: here "decisions" are the KNOWN preamble symbol levels (R6: this
  is exactly what an adaptation-only-on-preamble block is for):
      e[k] = a[k-1]*y_on[k] - a[k]*y_on[k-1]
  M&M is decision-directed and assumes the on-time samples it's fed already
  approximately track the transmitted levels. At this point in the pipeline
  they don't yet (Rx equalization hasn't run -- that's downstream), so a
  blind global search of the M&M error surface here is unreliable (verified
  empirically: on the un-equalized waveform its error curve can fail to
  cross zero at all within one symbol period). This mirrors a real
  receiver architecture: M&M is a *tracking* detector, normally started
  from a coarse lock. So 'mueller_muller' here runs the same non-data-aided
  Gardner search first for coarse acquisition, then refines locally (+/-0.3
  samples) with the M&M error curve -- acquisition + tracking, not a fudge.
- 'ideal': oracle correction computed directly from the cumulative known
  group delay `sig.delay_samples` bookkept since pulse shaping (§3.2) --
  used as a ground-truth baseline / to isolate timing-recovery-induced
  penalty from everything else.

Whichever method is used, the estimated correction is cross-checked against
the bookkept `sig.delay_samples`'s fractional part and a mismatch >0.25 UI is
flagged (this is the alignment sanity check called out in §3.2/§10.1).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import capture_eye_trace, fractional_delay_fft
from core.signal import Domain, LogEntry, Signal
from transmitter.mapper import LEVELS_NORM


def _gardner_error(y: np.ndarray, sps: int) -> float:
    on = y[0::sps]
    mid = y[1::sps] if sps >= 2 else y[0::sps]
    n = min(len(on) - 1, len(mid))
    if n < 2:
        return float("nan")
    e = mid[:n] * (on[1:n + 1] - on[0:n])
    return float(np.mean(e))


def _mm_error(y: np.ndarray, sps: int, levels: np.ndarray) -> float:
    on = y[0::sps]
    n = min(len(on), len(levels)) - 1
    if n < 2:
        return float("nan")
    e = levels[:n] * on[1:n + 1] - levels[1:n + 1] * on[0:n]
    return float(np.mean(e))


def _find_stable_zero_crossing(candidates: np.ndarray, errors: np.ndarray) -> float:
    """Find the phase where the timing-error-detector curve crosses zero
    going from negative to positive (increasing `candidates`).

    A TED has BOTH a stable and an unstable equilibrium per symbol period
    (Mengali & D'Andrea, *Synchronization Techniques for Digital Receivers*,
    ch. 8): only one sign of crossing is the attractor of the standard
    negative-feedback loop update `phase -= K*e`. Linearizing e(phase) near
    an equilibrium phase*, that update is `d(phase)/dt ~= -K*e'(phase*)*
    (phase-phase*)`, which converges only if `e'(phase*) > 0` -- i.e. a
    negative-to-positive crossing. We grid-search once (§ module docstring)
    instead of iterating a real loop, so we must select this crossing type
    explicitly rather than relying on loop dynamics to find it.
    """
    sign = np.sign(errors)
    idx = np.where((sign[:-1] <= 0) & (sign[1:] > 0))[0]
    if len(idx) == 0:
        # no clean positive-going crossing in range; fall back to the
        # candidate with smallest |error|
        return float(candidates[np.argmin(np.abs(errors))])
    # if multiple, take the one nearest zero offset (most a-priori plausible
    # for a free-running ADC with no deliberate large skew)
    best_i = idx[np.argmin(np.abs(candidates[idx]))]
    c0, c1 = candidates[best_i], candidates[best_i + 1]
    e0, e1 = errors[best_i], errors[best_i + 1]
    frac = -e0 / (e1 - e0) if e1 != e0 else 0.0
    return float(c0 + frac * (c1 - c0))


class TimingRecovery:
    def __init__(self, cfg):
        self.cfg = cfg

    def recover(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SAMPLES_LSB)
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("TimingRecovery")
        sps = sig.sps
        method = rx.timing_recovery
        x = sig.data.real
        preamble_len_samples = sig.preamble_len_sym * sps

        true_frac = sig.delay_samples - np.floor(sig.delay_samples)

        preamble_x = x[:preamble_len_samples]

        def _gardner_search(lo, hi, n):
            candidates = np.linspace(lo, hi, n)
            errors = np.array([_gardner_error(fractional_delay_fft(preamble_x, c), sps) for c in candidates])
            return _find_stable_zero_crossing(candidates, errors)

        if method == "ideal":
            correction = -true_frac
        elif method == "gardner":
            correction = _gardner_search(-sps / 2.0, sps / 2.0, 81)
        elif method == "mueller_muller":
            coarse = _gardner_search(-sps / 2.0, sps / 2.0, 81)  # acquisition
            levels = LEVELS_NORM[sig.symbols[:sig.preamble_len_sym]]
            candidates = np.linspace(coarse - 0.3, coarse + 0.3, 41)  # tracking refinement
            errors = np.array([_mm_error(fractional_delay_fft(preamble_x, c), sps, levels) for c in candidates])
            correction = _find_stable_zero_crossing(candidates, errors)
        else:
            raise ValueError(f"unknown receiver.timing_recovery={method!r}")

        x_corrected = fractional_delay_fft(x, correction)
        sig.data = x_corrected
        sig.delay_samples += correction

        # This is the first point in the chain where the sampling PHASE has
        # actually been resolved (by whichever method ran above); its
        # fractional delay is ~0 by construction, so this capture should
        # show a properly phase-centered eye even where earlier captures
        # (PD, ADC) look partially closed/asymmetric purely from residual
        # phase, not just ISI/noise.
        capture_eye_trace(sig, self.cfg, "08_TimingRecovery_post_correction")

        mismatch_ui = abs(correction - (-true_frac)) / sps
        checks.assert_true(
            "timing_estimate_matches_bookkeeping", mismatch_ui <= 0.25,
            "estimated timing correction disagrees with the bookkept cumulative "
            "group delay by more than 0.25 UI",
            severity="warn", value=mismatch_ui, threshold=0.25,
        )

        sig.assert_invariants()
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("TimingRecovery")
        sig.log.append(LogEntry(
            block="TimingRecovery",
            params={"method": method},
            duration_s=time.perf_counter() - t0,
            diagnostics={"correction_samples": correction, "mismatch_ui": mismatch_ui},
        ))
        return sig
