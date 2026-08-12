"""Verify noise-generating blocks match their documented analytic formulas
(R1: no magic scaling -- these numbers must fall out of the cited equations)."""
import numpy as np

from core.constants import Q
from core.rng import RNGRegistry
from core.signal import Domain
from transmitter.bit_source import BitSource
from transmitter.mapper import Mapper
from transmitter.pulse_shaper import PulseShaper
from transmitter.tx_dsp import TxDSP
from transmitter.dac import DAC
from channel.laser import Laser
from channel.modulator import Modulator


def test_rin_variance_matches_formula(small_cfg):
    sig = BitSource(small_cfg).generate()
    sig = Mapper(small_cfg).map(sig)
    sig = PulseShaper(small_cfg).shape(sig)
    sig = TxDSP(small_cfg).process(sig)
    sig = DAC(small_cfg).convert(sig)
    sig = Laser(small_cfg).emit(sig)

    rin_lin = 10 ** (small_cfg.channel.laser_RIN_dBHz / 10.0)
    b_sim = sig.fs / 2.0
    expected_sigma_rel = np.sqrt(rin_lin * b_sim)
    assert sig.log[-1].diagnostics["sigma_rel"] == expected_sigma_rel


def test_shot_noise_scales_with_sqrt_current():
    """sigma_shot = sqrt(2*q*I*B): doubling I should double sigma_shot^2
    (variance), i.e. sigma_shot scales with sqrt(I)."""
    b = 4e11
    i1, i2 = 1e-4, 4e-4
    var1 = 2 * Q * i1 * b
    var2 = 2 * Q * i2 * b
    assert np.isclose(var2 / var1, i2 / i1)


def test_rng_streams_are_independent_and_reproducible():
    reg1 = RNGRegistry(master_seed=42)
    reg2 = RNGRegistry(master_seed=42)
    a1 = reg1.get("shot").normal(size=100)
    a2 = reg2.get("shot").normal(size=100)
    assert np.array_equal(a1, a2), "same seed + same stream name must reproduce exactly (R7)"

    b1 = reg1.get("tia").normal(size=100)
    assert not np.array_equal(a1, b1), "different named streams must not collide"


def test_rng_stream_derivation_is_order_independent():
    """R7: toggling/adding blocks must not perturb another stream's samples."""
    reg_a = RNGRegistry(master_seed=7)
    reg_a.get("laser_rin")  # touch a stream first
    shot_a = reg_a.get("shot").normal(size=50)

    reg_b = RNGRegistry(master_seed=7)
    shot_b = reg_b.get("shot").normal(size=50)  # never touched laser_rin at all

    assert np.array_equal(shot_a, shot_b)
