"""Typed configuration loader + physical-consistency validation (§5).

Two independent defenses against the YAML-1.1 float trap (§5.1), where a
literal like `100e9` parses as `str` (needs a decimal point AND an explicit
sign on the exponent, e.g. `1.0e+11`):

1. `_coerce_field` below refuses to silently `float("100e9")` a str value for
   a numeric field — it raises `ConfigError` naming the offending field and
   explaining the fix. Silently coercing would hide the authoring bug instead
   of catching it.
2. `tests/test_reproducibility.py` (loader test) asserts every numeric field
   on every raw parsed scenario file is already `(int, float)`, not `str`.

Unknown keys anywhere in the config tree raise `ConfigError` (typo defense).
"""
from __future__ import annotations

import dataclasses
import math
import os
import typing
import warnings
from dataclasses import dataclass
from typing import Optional

import yaml

from core.checks import PhysicsWarning


class ConfigError(Exception):
    """Raised on malformed, inconsistent, or physically impossible config."""


# ======================================================================
# Schema
# ======================================================================
@dataclass
class MetaConfig:
    scenario_name: str
    notes: str = ""


@dataclass
class SimulationConfig:
    n_bits: int
    symbol_rate: float
    sps: int
    seed: int
    n_preamble_symbols: int
    memory_guard_GB: float = 4.0
    # NOTE: §6.1 of the spec requires a selectable PRBS13Q/PRBS31Q/random bit
    # source, but the §5.2 YAML skeleton omits the knob for it. Added here
    # (self-designed extension, not a tuned physical constant) so that
    # requirement is actually satisfiable; default matches the PRBS13Q
    # mentioned first in §6.1.
    bit_source: str = "prbs13q"  # prbs13q | prbs31q | random


@dataclass
class ModulationConfig:
    format: str = "PAM4"
    bits_per_symbol: int = 2
    gray_coding: bool = True


@dataclass
class TransmitterConfig:
    pulse_shape: str = "rrc"
    pulse_rolloff: float = 0.1
    pulse_span_symbols: int = 32
    arcsine_linearize: bool = True
    ffe_taps: int = 15
    ffe_enabled: bool = True
    dac_enob: float = 6.0
    dac_fs: float = 2.0e11
    dac_fullscale_Vpp: float = 1.8
    dac_bw_3dB_Hz: float = 4.5e10
    dac_filter_order: int = 4
    dac_jitter_rms_s: float = 3.0e-13
    dac_include_zoh: bool = True


@dataclass
class ChannelConfig:
    wavelength_nm: float
    fiber_alpha_dB_km: float
    fiber_length_km: float
    fiber_type: str = "G652"
    fiber_lambda_zero_nm: float = 1312.0
    fiber_slope_ps_nm2_km: float = 0.09
    fiber_D_ps_nm_km: Optional[float] = None
    connector_loss_dB: float = 1.0
    enable_spm: bool = False
    fiber_gamma_W_km: float = 1.3
    polarization_mode: str = "scalar"
    # NOTE: self-designed extension (not in the §5.2 YAML skeleton). §6.8
    # requires logging "the analytic DGD estimate PMD_coeff*sqrt(L)" but the
    # skeleton never defines PMD_coeff. Default is a typical G.652 PMD
    # coefficient (ITU-T G.652 specifies <=0.2 ps/sqrt(km) for most
    # sub-categories; 0.1 ps/sqrt(km) is a common modern-fiber value and
    # matches the spec's own worked example: 0.1*sqrt(2 km) ~= 0.14 ps).
    pmd_coeff_ps_sqrtkm: float = 0.1
    laser_power_dBm: float = 0.0
    laser_RIN_dBHz: float = -155.0
    laser_linewidth_Hz: float = 1.0e5
    modulator_type: str = "MZM"
    modulator_Vpi_V: float = 3.5
    modulator_bias: str = "quadrature"
    modulator_bias_V: Optional[float] = None
    modulator_IL_dB: float = 5.0
    modulator_bw_3dB_Hz: float = 4.0e10
    modulator_chirp_alpha: float = 0.0
    # NOTE: self-designed extension (not in the §5.2 YAML skeleton). §6.7
    # gives the EAM transmission formula T(V) = 10**(-ER_slope*(V-V0)/10),
    # clipped to [T_min, 1], but the skeleton never defines ER_slope/V0/
    # T_min. Added with defaults typical of a 100G-class EAB so
    # modulator_type='EAM' is fully realized rather than a stub; unused by
    # every provided scenario (all use modulator_type=MZM).
    eam_extinction_ratio_dB: float = 10.0
    eam_v_swing_V: float = 2.0
    eam_v0_V: float = 0.0
    eam_Tmin_dB: float = -20.0
    pd_responsivity_A_W: float = 0.8
    pd_bandwidth_Hz: float = 6.0e10
    pd_dark_current_A: float = 1.0e-8
    tia_input_noise_pA_rtHz: float = 20.0
    pd_noise_sources: tuple = ("shot", "tia", "rin", "dark")


@dataclass
class ReceiverConfig:
    adc_enob: float = 6.0
    adc_fs: float = 2.0e11
    adc_bw_3dB_Hz: float = 5.5e10
    adc_fullscale_mode: str = "auto_agc"
    adc_fullscale_A: Optional[float] = None
    adc_jitter_rms_s: float = 3.0e-13
    timing_recovery: str = "gardner"
    ffe_taps: int = 15
    ffe_spacing: str = "T/2"
    ffe_algorithm: str = "lms"
    ffe_mu: float = 1.0e-3
    dfe_taps: int = 5
    dfe_enabled: bool = True
    mlse_enabled: bool = True
    mlse_memory: int = 3
    mlse_max_symbols: int = 200000
    level_recovery: str = "rlm"


@dataclass
class FECConfig:
    code: str = "KP4"
    pre_fec_ber_threshold: float = 2.4e-4
    model: str = "rs_semianalytic"
    report_margin: bool = True
    warn_on_burst_errors: bool = True


@dataclass
class PNPConfig:
    enabled: bool = False
    position: str = "pre_pd"
    n_taps: int = 8
    tap_spacing: str = "T/2"
    weights_init: str = "identity"
    passive_constraint: bool = True
    nonlinearity: str = "none"
    waveguide_platform: str = "silicon"
    waveguide_ng: float = 4.2
    waveguide_loss_dB_cm: float = 1.5
    splitter_combiner_loss_dB: Optional[float] = None
    phase_shifter_loss_dB: float = 0.2
    phase_error_std_rad: float = 0.0
    amplitude_error_std: float = 0.0
    charge_insertion_loss: bool = True


@dataclass
class TrainingConfig:
    method: str = "spsa"
    n_pilot_symbols: int = 4096
    max_iter: int = 400
    objective: str = "mse_photocurrent"
    step_size: float = 0.02


@dataclass
class MetricsConfig:
    compute_tdecq_approx: bool = True
    eye_target_ber: float = 2.4e-4
    q_factor_convention: str = "20log10"
    confidence_level: float = 0.95


@dataclass
class PlotsConfig:
    enabled: bool = True
    show: bool = False
    theme: str = "luxonnic_dark"
    dpi: int = 140
    max_eye_traces: int = 2000


@dataclass
class Config:
    meta: MetaConfig
    simulation: SimulationConfig
    modulation: ModulationConfig
    transmitter: TransmitterConfig
    channel: ChannelConfig
    receiver: ReceiverConfig
    fec: FECConfig
    pnp: PNPConfig
    training: TrainingConfig
    metrics: MetricsConfig
    plots: PlotsConfig


_SECTION_CLASSES: dict[str, type] = {
    "meta": MetaConfig,
    "simulation": SimulationConfig,
    "modulation": ModulationConfig,
    "transmitter": TransmitterConfig,
    "channel": ChannelConfig,
    "receiver": ReceiverConfig,
    "fec": FECConfig,
    "pnp": PNPConfig,
    "training": TrainingConfig,
    "metrics": MetricsConfig,
    "plots": PlotsConfig,
}

_NUMERIC_KINDS = (int, float)


def _is_optional(tp) -> bool:
    return typing.get_origin(tp) is typing.Union and type(None) in typing.get_args(tp)


def _unwrap_optional(tp):
    args = [a for a in typing.get_args(tp) if a is not type(None)]
    return args[0] if args else tp


def _coerce_field(cls_name: str, field_name: str, tp, value):
    if value is None:
        if _is_optional(tp):
            return None
        raise ConfigError(f"{cls_name}.{field_name} is null but is not optional")
    tp = _unwrap_optional(tp)

    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"{cls_name}.{field_name} expects float, got bool")
        if isinstance(value, str):
            raise ConfigError(
                f"{cls_name}.{field_name} = {value!r} parsed as str, not float. "
                "This is the YAML-1.1 scientific-notation trap (§5.1): PyYAML "
                "requires a decimal point AND an explicit exponent sign, e.g. "
                "'1.0e+11' not '1e11' or '100e9'. Fix the literal in the YAML file."
            )
        if isinstance(value, _NUMERIC_KINDS):
            return float(value)
        raise ConfigError(f"{cls_name}.{field_name} expects float, got {type(value).__name__}")

    if tp is int:
        if isinstance(value, bool):
            raise ConfigError(f"{cls_name}.{field_name} expects int, got bool")
        if isinstance(value, str):
            raise ConfigError(
                f"{cls_name}.{field_name} = {value!r} parsed as str, not int. "
                "Check for accidental quoting or the YAML-1.1 float trap (§5.1)."
            )
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ConfigError(f"{cls_name}.{field_name} expects int, got {value!r}")

    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{cls_name}.{field_name} expects bool, got {value!r}")
        return value

    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{cls_name}.{field_name} expects str, got {value!r}")
        return value

    if tp is tuple or typing.get_origin(tp) in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{cls_name}.{field_name} expects a list, got {value!r}")
        return tuple(value)

    # Fallback: pass through (shouldn't hit for this schema)
    return value


def _build_section(cls: type, raw: dict, section_name: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"config section '{section_name}' must be a mapping, got {type(raw).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(fields)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section_name}': {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, f in fields.items():
        if name in raw:
            kwargs[name] = _coerce_field(cls.__name__, name, hints[name], raw[name])
        elif f.default is not dataclasses.MISSING:
            kwargs[name] = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            kwargs[name] = f.default_factory()  # type: ignore[misc]
        else:
            raise ConfigError(f"missing required key '{name}' in '{section_name}'")
    return cls(**kwargs)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_raw_yaml(path: str) -> dict:
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    return raw


def build_config(raw: dict) -> Config:
    unknown = set(raw) - set(_SECTION_CLASSES)
    if unknown:
        raise ConfigError(f"unknown top-level config section(s): {sorted(unknown)}")
    missing = set(_SECTION_CLASSES) - set(raw)
    if missing:
        raise ConfigError(f"missing top-level config section(s): {sorted(missing)}")
    sections = {
        name: _build_section(cls, raw[name], name)
        for name, cls in _SECTION_CLASSES.items()
    }
    return Config(**sections)


def load_config(default_path: str, scenario_path: Optional[str] = None) -> Config:
    """Load `default_config.yaml`, optionally deep-merged with a scenario
    override file, then validate physical self-consistency (§5.3)."""
    raw = load_raw_yaml(default_path)
    if scenario_path is not None:
        override = load_raw_yaml(scenario_path)
        raw = _deep_merge(raw, override)
    cfg = build_config(raw)
    validate_physics(cfg)
    return cfg


# ======================================================================
# §5.3 physical-consistency validation
# ======================================================================
O_BAND_NM = (1260.0, 1360.0)
C_BAND_NM = (1530.0, 1565.0)


def derived_dispersion_ps_nm_km(cfg: ChannelConfig) -> float:
    """D_eff = S * (lambda - lambda_zero), the standard single-mode-fiber
    dispersion model near the zero-dispersion wavelength (ITU-T G.652,
    ITU-T G.650.1 Appendix). S = dispersion slope [ps/(nm^2*km)]."""
    return cfg.fiber_slope_ps_nm2_km * (cfg.wavelength_nm - cfg.fiber_lambda_zero_nm)


def validate_physics(cfg: Config) -> None:
    ch = cfg.channel
    lam = ch.wavelength_nm
    d_derived = derived_dispersion_ps_nm_km(ch)

    if ch.fiber_D_ps_nm_km is None:
        d_eff = d_derived
    else:
        d_eff = ch.fiber_D_ps_nm_km
        if d_derived != 0 and abs(d_eff - d_derived) / abs(d_derived) > 0.20:
            warnings.warn(
                f"channel.fiber_D_ps_nm_km={d_eff} deviates >20% from the "
                f"slope-derived value S*(lambda-lambda_zero)={d_derived:.3f} "
                "ps/(nm*km); double-check fiber_lambda_zero_nm/fiber_slope_ps_nm2_km.",
                PhysicsWarning,
            )

    # --- Band/dispersion consistency ---
    if O_BAND_NM[0] <= lam <= O_BAND_NM[1]:
        if abs(d_eff) > 6.0:
            raise ConfigError(
                f"wavelength_nm={lam} is O-band but effective dispersion "
                f"D={d_eff:.3f} ps/(nm*km) exceeds the O-band bound of "
                "6.0 ps/(nm*km) (near-zero-dispersion window, ITU-T G.652). "
                "This looks like a C-band D value (~17 ps/(nm*km)) applied to "
                "an O-band link (R3)."
            )

    # --- Band/attenuation consistency ---
    if O_BAND_NM[0] <= lam <= O_BAND_NM[1]:
        if not (0.30 <= ch.fiber_alpha_dB_km <= 0.50):
            raise ConfigError(
                f"wavelength_nm={lam} is O-band; fiber_alpha_dB_km="
                f"{ch.fiber_alpha_dB_km} is outside the O-band range "
                "[0.30, 0.50] dB/km (R3)."
            )
    elif C_BAND_NM[0] <= lam <= C_BAND_NM[1]:
        if not (0.17 <= ch.fiber_alpha_dB_km <= 0.25):
            raise ConfigError(
                f"wavelength_nm={lam} is C-band; fiber_alpha_dB_km="
                f"{ch.fiber_alpha_dB_km} is outside the C-band range "
                "[0.17, 0.25] dB/km (R3)."
            )

    # --- Rate consistency ---
    sim_fs = cfg.simulation.sps * cfg.simulation.symbol_rate
    for name, fs in (("transmitter.dac_fs", cfg.transmitter.dac_fs),
                      ("receiver.adc_fs", cfg.receiver.adc_fs)):
        ratio = sim_fs / fs
        if abs(ratio - round(ratio)) > 1e-6 * max(1.0, round(ratio)):
            raise ConfigError(
                f"simulation grid rate sps*symbol_rate={sim_fs:.6e} Hz is not "
                f"an integer multiple of {name}={fs:.6e} Hz; rational "
                "resampling requires this relationship."
            )
        if fs / cfg.simulation.symbol_rate < 1:
            raise ConfigError(f"{name}={fs:.3e} Hz is below symbol_rate; cannot represent one sample/symbol")

    # --- Nyquist ---
    occ_bw = (1.0 + cfg.transmitter.pulse_rolloff) * cfg.simulation.symbol_rate / 2.0
    if occ_bw >= cfg.transmitter.dac_fs / 2.0:
        raise ConfigError(
            f"RRC occupied bandwidth {occ_bw:.3e} Hz >= dac_fs/2="
            f"{cfg.transmitter.dac_fs/2:.3e} Hz; increase dac_fs or reduce rolloff."
        )
    if occ_bw >= cfg.receiver.adc_fs / 2.0:
        raise ConfigError(
            f"RRC occupied bandwidth {occ_bw:.3e} Hz >= adc_fs/2="
            f"{cfg.receiver.adc_fs/2:.3e} Hz; increase adc_fs or reduce rolloff."
        )

    # --- PNP nonlinearity vs passivity ---
    if (cfg.pnp.enabled and cfg.pnp.nonlinearity != "none"
            and cfg.pnp.position == "pre_pd" and cfg.pnp.passive_constraint):
        raise ConfigError(
            "pnp.nonlinearity != 'none' contradicts pnp.passive_constraint=True "
            "at pnp.position='pre_pd': a passive MZI mesh (only beamsplitters + "
            "phase shifters) can only realize a linear unitary/sub-unitary "
            "operation on the optical field. A genuine field-domain "
            "nonlinearity requires active gain or absorption elements — see "
            "pnp/nonlinearity.py. Either set nonlinearity='none', or set "
            "passive_constraint=False to explicitly model an active device."
        )

    # --- Preamble budget ---
    total_symbols = (cfg.simulation.n_bits // cfg.modulation.bits_per_symbol)
    if not (cfg.simulation.n_preamble_symbols < 0.25 * total_symbols):
        raise ConfigError(
            f"n_preamble_symbols={cfg.simulation.n_preamble_symbols} is >= 25% "
            f"of total_symbols={total_symbols}; too little payload would remain "
            "for a statistically meaningful BER count disjoint from the "
            "adaptation preamble (R6). Increase n_bits or shrink the preamble."
        )

    # --- Memory guard ---
    n_samples = total_symbols * cfg.simulation.sps
    # conservative: complex128 optical field + real data/t arrays, ~4 full-length
    # arrays alive concurrently at peak (data, optical_field, t, one scratch buffer).
    bytes_per_sample_complex = 16
    n_live_arrays = 4
    peak_bytes = n_samples * bytes_per_sample_complex * n_live_arrays
    peak_GB = peak_bytes / 1e9
    if peak_GB > cfg.simulation.memory_guard_GB:
        suggested_n_bits = int(cfg.simulation.n_bits * (cfg.simulation.memory_guard_GB / peak_GB) * 0.9)
        raise ConfigError(
            f"estimated peak memory {peak_GB:.2f} GB exceeds "
            f"memory_guard_GB={cfg.simulation.memory_guard_GB}. Reduce "
            f"simulation.n_bits to about {suggested_n_bits} or raise "
            "memory_guard_GB if you have the RAM."
        )


def provenance_banner(cfg: Config) -> str:
    """Startup banner (§5.3) listing derived quantities."""
    from core.constants import C

    ch = cfg.channel
    d_eff = ch.fiber_D_ps_nm_km if ch.fiber_D_ps_nm_km is not None else derived_dispersion_ps_nm_km(ch)
    lam_m = ch.wavelength_nm * 1e-9
    d_si = d_eff * 1e-6  # s/m^2  (ps/(nm*km) -> s/m^2)
    beta2 = -d_si * lam_m ** 2 / (2 * math.pi * C)
    L_m = ch.fiber_length_km * 1e3
    if d_si != 0:
        f_null = math.sqrt(C / (2 * abs(d_si) * L_m * lam_m ** 2))
    else:
        f_null = float("inf")
    sim_fs = cfg.simulation.sps * cfg.simulation.symbol_rate
    total_symbols = cfg.simulation.n_bits // cfg.modulation.bits_per_symbol
    expected_errors = total_symbols * cfg.fec.pre_fec_ber_threshold

    lines = [
        f"scenario: {cfg.meta.scenario_name}",
        f"wavelength: {ch.wavelength_nm} nm | D_eff: {d_eff:.3f} ps/(nm*km) | "
        f"beta2: {beta2:.4e} s^2/m",
        f"CD first fading null: {f_null/1e9:.2f} GHz",
        f"sim grid rate: {sim_fs:.4e} Sa/s | sps: {cfg.simulation.sps} | "
        f"symbol_rate: {cfg.simulation.symbol_rate:.4e} Baud",
        f"total symbols: {total_symbols} | preamble: {cfg.simulation.n_preamble_symbols} | "
        f"payload: {total_symbols - cfg.simulation.n_preamble_symbols}",
        f"expected errors at FEC threshold ({cfg.fec.pre_fec_ber_threshold:.2e}): "
        f"{expected_errors:.1f}",
    ]
    return "\n".join(lines)
