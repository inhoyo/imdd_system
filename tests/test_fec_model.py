"""RS semi-analytic model (receiver/fec.py): sanity checks on the block
failure probability formula -- monotonic in p_bit, ~0 well below threshold,
~1 well above the code's correction capability."""
from receiver.fec import _rs_block_failure_probability


KP4 = {"n": 544, "k": 514, "t": 15, "m": 10}


def test_rs_failure_probability_monotonic_in_bit_error_rate():
    p_low = _rs_block_failure_probability(1e-6, **KP4)
    p_mid = _rs_block_failure_probability(1e-4, **KP4)
    p_high = _rs_block_failure_probability(1e-2, **KP4)
    assert p_low < p_mid < p_high


def test_rs_failure_probability_near_zero_far_below_threshold():
    p = _rs_block_failure_probability(1e-8, **KP4)
    assert p < 1e-6


def test_rs_failure_probability_near_one_far_above_capability():
    p = _rs_block_failure_probability(0.1, **KP4)
    assert p > 0.999


def test_rs_failure_probability_bounds():
    for p_bit in (0.0, 1e-5, 2.4e-4, 1e-2, 0.5, 1.0):
        p = _rs_block_failure_probability(p_bit, **KP4)
        assert 0.0 <= p <= 1.0
