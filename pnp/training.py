"""PNP tap-weight training: LS (field-domain, closed form), gradient
(finite-difference steepest descent), SPSA (Spall 1992).

SPSA is the config default deliberately: it needs only 2 objective
evaluations per iteration REGARDLESS of the number of taps, and needs no
analytic gradient of the objective through the (possibly nonlinear,
photocurrent-domain) forward model -- exactly the situation a real photonic
chip's control loop is in (you can only run the device and measure an
output, not differentiate it), which is the right way to train something
described as a physically-constrained hardware equalizer.

Reference: J.C. Spall, "Multivariate stochastic approximation using a
simultaneous perturbation gradient approximation," IEEE Trans. Automatic
Control 37(3), 1992. Gain sequences use Spall's standard defaults
(alpha=0.602, gamma=0.101) -- not tuned per scenario (R1).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def project_passive(w: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Project onto the passive-device feasible set sum|w_k| <= 1 (energy
    conservation: a lossless/passive linear optical network cannot amplify)."""
    if not enabled:
        return w
    total = np.sum(np.abs(w))
    if total > 1.0 and total > 0:
        return w / total
    return w


def train_ls_field(field_history: np.ndarray, target: np.ndarray, passive_constraint: bool = True) -> np.ndarray:
    """Closed-form complex least squares: minimize ||field_history @ w - target||^2.

    `field_history[t, k]` must already contain E(t - k*tap_delay) for each
    tap k (built by the caller, which knows the actual tap spacing/delay
    line); this function is purely the linear-algebra solve + passivity
    projection, kept separate so it's testable on its own.
    """
    w, *_ = np.linalg.lstsq(field_history, target, rcond=None)
    return project_passive(w, passive_constraint)


def train_gradient(objective_fn: Callable[[np.ndarray], float], w0: np.ndarray, max_iter: int,
                    step_size: float, passive_constraint: bool = True, fd_eps: float = 1e-3) -> tuple[np.ndarray, list]:
    """Finite-difference steepest descent on a (possibly nonlinear, e.g.
    photocurrent-domain) scalar objective. O(max_iter * 2*n_taps) forward
    evaluations."""
    w = w0.astype(complex).copy()
    n = len(w)
    history = []
    for _ in range(max_iter):
        base = objective_fn(w)
        grad = np.zeros(n, dtype=complex)
        for i in range(n):
            wp = w.copy(); wp[i] += fd_eps
            grad[i] += (objective_fn(wp) - base) / fd_eps
            wp = w.copy(); wp[i] += 1j * fd_eps
            grad[i] += 1j * (objective_fn(wp) - base) / fd_eps
        w = w - step_size * grad
        w = project_passive(w, passive_constraint)
        history.append(base)
    return w, history


def train_spsa(objective_fn: Callable[[np.ndarray], float], w0: np.ndarray, max_iter: int,
                step_size: float, rng: np.random.Generator, passive_constraint: bool = True) -> tuple[np.ndarray, list]:
    w = w0.astype(complex).copy()
    n = len(w)
    a0 = step_size
    c0 = max(step_size, 1e-2)
    alpha, gamma = 0.602, 0.101  # Spall's standard defaults
    big_a = max_iter / 10.0
    history = []
    for k in range(max_iter):
        ak = a0 / ((k + 1 + big_a) ** alpha)
        ck = c0 / ((k + 1) ** gamma)
        delta_re = rng.choice([-1.0, 1.0], size=n)
        delta_im = rng.choice([-1.0, 1.0], size=n)
        w_plus = w + ck * (delta_re + 1j * delta_im)
        w_minus = w - ck * (delta_re + 1j * delta_im)
        y_plus = objective_fn(w_plus)
        y_minus = objective_fn(w_minus)
        diff = (y_plus - y_minus) / (2.0 * ck)
        ghat = diff / delta_re + 1j * (diff / delta_im)
        w = w - ak * ghat
        w = project_passive(w, passive_constraint)
        history.append(0.5 * (y_plus + y_minus))
    return w, history
