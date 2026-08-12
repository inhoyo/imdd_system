"""BER counting, Clopper-Pearson CI, Q-factor, LOW-CONFIDENCE flagging (R5)."""
import numpy as np

from metrics.ber import (LOW_CONFIDENCE_ERROR_COUNT, ber_report,
                          clopper_pearson_interval, count_errors,
                          q_factor_from_ber, ser_from_ber_gray)


def test_count_errors_basic():
    a = np.array([0, 1, 1, 0, 1], dtype=np.uint8)
    b = np.array([0, 1, 0, 0, 1], dtype=np.uint8)
    n_err, n = count_errors(a, b)
    assert n_err == 1 and n == 5


def test_clopper_pearson_interval_contains_true_rate():
    # simulate many binomial draws, verify ~95% of the intervals contain p
    rng = np.random.default_rng(0)
    p_true = 0.01
    n_trials = 2000
    hits = 0
    n_sim = 300
    for _ in range(n_sim):
        n_err = rng.binomial(n_trials, p_true)
        lo, hi = clopper_pearson_interval(n_err, n_trials)
        if lo <= p_true <= hi:
            hits += 1
    assert hits / n_sim > 0.90  # loose bound, avoids flakiness


def test_low_confidence_flag_below_20_errors():
    r = ber_report(19, 100000)
    assert r.low_confidence
    r2 = ber_report(20, 100000)
    assert not r2.low_confidence
    assert LOW_CONFIDENCE_ERROR_COUNT == 20


def test_q_factor_monotonic_in_ber():
    q_low_ber = q_factor_from_ber(1e-6)
    q_high_ber = q_factor_from_ber(1e-2)
    assert q_low_ber > q_high_ber  # lower BER -> higher Q


def test_ser_from_ber_gray_is_roughly_double():
    assert abs(ser_from_ber_gray(1e-4, bits_per_symbol=2) - 2e-4) < 1e-12
