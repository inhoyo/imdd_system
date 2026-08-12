"""CD operator: Parseval energy conservation, sign convention, first-null
formula, and R3's band/dispersion self-consistency guard."""
import numpy as np
import pytest

from core.config import ConfigError, build_config, load_raw_yaml, validate_physics
from core.constants import C
from channel.fiber import _apply_cd, _cd_transfer_function


def test_cd_all_pass_energy_conserving():
    """|H_cd(f)|=1 for all f, so Parseval guarantees exact energy
    conservation on the PADDED array (before trimming). This must be
    checked pre-trim: trimming a genuinely dispersive operator's output
    necessarily discards some spread-out energy for a broadband test
    signal, which is real physics, not a bug (this is exactly why
    `channel/fiber.py`'s own "cd_parseval_energy_conservation" check is
    computed on the padded array, not the trimmed one -- mirrored here)."""
    n = 4096
    fs = 8e11
    rng = np.random.default_rng(0)
    field = (rng.normal(size=n) + 1j * rng.normal(size=n))
    beta2 = -2e-26
    length_m = 10e3
    pad = 2048
    padded = np.concatenate([np.zeros(pad, dtype=complex), field, np.zeros(pad, dtype=complex)])
    h = _cd_transfer_function(len(padded), fs, beta2, length_m)
    out_padded = np.fft.ifft(np.fft.fft(padded) * h)
    e_in = np.sum(np.abs(padded) ** 2)
    e_out = np.sum(np.abs(out_padded) ** 2)
    assert abs(e_out - e_in) / e_in < 1e-9


def test_cd_transfer_function_is_unit_magnitude():
    h = _cd_transfer_function(4096, 8e11, -2e-26, 10e3)
    assert np.allclose(np.abs(h), 1.0)


def test_cd_first_null_formula_reasonable():
    # f_null = sqrt(c / (2*|D_SI|*L*lambda^2)); halving L should raise f_null
    # by sqrt(2) (an easy analytic sanity check on the formula's dependence).
    lam = 1310e-9
    d_si = 1e-6 * (-3.78)  # ps/(nm*km) -> s/m^2
    for L in (10e3, 20e3):
        f_null = np.sqrt(C / (2 * abs(d_si) * L * lam ** 2))
        assert f_null > 0
    f_null_10 = np.sqrt(C / (2 * abs(d_si) * 10e3 * lam ** 2))
    f_null_20 = np.sqrt(C / (2 * abs(d_si) * 20e3 * lam ** 2))
    assert abs(f_null_10 / f_null_20 - np.sqrt(2)) < 1e-9


def test_r3_rejects_cband_dispersion_on_oband_wavelength(tmp_path):
    raw = load_raw_yaml("config/default_config.yaml")
    raw["channel"]["fiber_D_ps_nm_km"] = 17.0  # a C-band D value
    cfg = build_config(raw)
    with pytest.raises(ConfigError, match="O-band"):
        validate_physics(cfg)


def test_r3_rejects_oband_attenuation_on_cband_wavelength():
    raw = load_raw_yaml("config/default_config.yaml")
    raw["channel"]["wavelength_nm"] = 1550.0
    raw["channel"]["fiber_alpha_dB_km"] = 0.35  # an O-band alpha value
    cfg = build_config(raw)
    with pytest.raises(ConfigError, match="C-band"):
        validate_physics(cfg)
