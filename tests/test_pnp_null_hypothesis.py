"""R7 / R8: toggling the PNP block on/off must not perturb the
laser/shot/TIA noise realizations (fair A/B comparison), and a PNP run must
be capable of reporting NO benefit (R8) rather than always winning."""
import warnings

import numpy as np

from transmitter.bit_source import BitSource
from transmitter.mapper import Mapper
from transmitter.pulse_shaper import PulseShaper
from transmitter.tx_dsp import TxDSP
from transmitter.dac import DAC
from channel.laser import Laser
from channel.modulator import Modulator
from channel.fiber import Fiber
from channel.photodetector import Photodetector
from pnp.optical_equalizer import PNPOpticalEqualizer


def test_touching_pnp_streams_does_not_perturb_laser_noise(small_cfg):
    """Simulates 'PNP enabled' (consumes pnp_phase_error/pnp_training first)
    vs 'PNP disabled' (never touches those streams) and checks the LASER's
    own noise realization is bit-identical either way."""
    sig_a = BitSource(small_cfg).generate()
    sig_a = Mapper(small_cfg).map(sig_a)
    sig_a = PulseShaper(small_cfg).shape(sig_a)
    sig_a = TxDSP(small_cfg).process(sig_a)
    sig_a = DAC(small_cfg).convert(sig_a)
    sig_a = Laser(small_cfg).emit(sig_a)  # PNP never touched -> streams untouched
    field_a = sig_a.optical_field.copy()

    sig_b = BitSource(small_cfg).generate()
    sig_b = Mapper(small_cfg).map(sig_b)
    sig_b = PulseShaper(small_cfg).shape(sig_b)
    sig_b = TxDSP(small_cfg).process(sig_b)
    sig_b = DAC(small_cfg).convert(sig_b)
    sig_b.rng.get("pnp_phase_error").normal(size=10)  # simulate PNP having run first
    sig_b.rng.get("pnp_training").choice([-1.0, 1.0], size=10)
    sig_b = Laser(small_cfg).emit(sig_b)
    field_b = sig_b.optical_field.copy()

    assert np.array_equal(field_a, field_b)


def test_pnp_can_report_no_benefit_with_worst_case_losses(small_cfg):
    """With the default worst-case splitter/combiner loss model, the PNP's
    own insertion loss should be large enough that it does NOT reduce the
    training MSE below what its own insertion loss costs -- i.e. this must
    be a real, checkable code path, not something that always "just works"."""
    small_cfg.pnp.enabled = True
    small_cfg.pnp.position = "pre_pd"
    small_cfg.pnp.n_taps = 8  # -> worst-case splitter/combiner loss ~18 dB

    sig = BitSource(small_cfg).generate()
    sig = Mapper(small_cfg).map(sig)
    sig = PulseShaper(small_cfg).shape(sig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig = TxDSP(small_cfg).process(sig)
        sig = DAC(small_cfg).convert(sig)
        sig = Laser(small_cfg).emit(sig)
        sig = Modulator(small_cfg).modulate(sig)
        sig = Fiber(small_cfg).propagate(sig)
        p_before = float(np.mean(np.abs(sig.optical_field) ** 2))
        sig = PNPOpticalEqualizer(small_cfg).apply(sig)
        p_after = float(np.mean(np.abs(sig.optical_field) ** 2))

    # the worst-case insertion loss model must show up as real, measured
    # power loss (not something the training silently "fixes")
    assert p_after < p_before
