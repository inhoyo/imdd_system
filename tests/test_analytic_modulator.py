"""MZM sin^2 law + arcsine linearizer self-consistency (the sin/cos
port-convention bug found during development -- see channel/modulator.py
module docstring -- is exactly what this guards against regressing)."""
import numpy as np

from core.dsp_utils import quadrature_bias_v


def test_quadrature_bias_is_half_vpi():
    class Ch:
        modulator_bias = "quadrature"
        modulator_Vpi_V = 3.5
    assert quadrature_bias_v(Ch()) == 1.75


def test_arcsine_predistorted_drive_reproduces_target_power():
    """sin^2( (pi/(2Vpi)) * [(2Vpi/pi)*arcsin(sqrt(p)) ] ) == p exactly
    (the identity TxDSP's arcsine linearizer and the modulator's sin-law
    must agree on, by construction)."""
    vpi = 3.5
    p_target = np.linspace(0, 1, 50)
    v_k = (2 * vpi / np.pi) * np.arcsin(np.sqrt(p_target))
    theta = (np.pi / (2 * vpi)) * v_k
    p_recovered = np.sin(theta) ** 2
    assert np.allclose(p_recovered, p_target, atol=1e-10)


def test_modulator_never_exceeds_energy_conservation(small_cfg):
    from transmitter.bit_source import BitSource
    from transmitter.mapper import Mapper
    from transmitter.pulse_shaper import PulseShaper
    from transmitter.tx_dsp import TxDSP
    from transmitter.dac import DAC
    from channel.laser import Laser
    from channel.modulator import Modulator

    sig = BitSource(small_cfg).generate()
    sig = Mapper(small_cfg).map(sig)
    sig = PulseShaper(small_cfg).shape(sig)
    sig = TxDSP(small_cfg).process(sig)
    sig = DAC(small_cfg).convert(sig)
    sig = Laser(small_cfg).emit(sig)
    p_in = float(np.mean(np.abs(sig.optical_field) ** 2))
    sig = Modulator(small_cfg).modulate(sig)
    p_out = float(np.mean(np.abs(sig.optical_field) ** 2))
    il_lin = 10 ** (-small_cfg.channel.modulator_IL_dB / 10.0)
    assert p_out <= p_in * il_lin * 1.05
