"""§5.1 YAML-1.1 float trap defense, and R7 end-to-end reproducibility:
same seed -> bit-identical results."""
import glob
import os

import pytest
import yaml

from core.config import ConfigError, build_config, load_raw_yaml


ALL_SCENARIO_FILES = ["config/default_config.yaml"] + glob.glob("config/scenarios/*.yaml")


def test_default_config_has_no_string_valued_numeric_fields():
    """Loader-level regression test for the YAML-1.1 scientific-notation
    trap (e.g. `100e9` parsing as `str`, not `float`)."""
    raw = load_raw_yaml("config/default_config.yaml")
    numeric_like_suffixes = ("_Hz", "_V", "_A", "_W", "_dB", "_dBm", "_dBHz", "_s", "_rad",
                              "rate", "mu", "step_size", "confidence_level")
    offenders = []
    for section_name, section in raw.items():
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if isinstance(value, str) and any(s in key for s in numeric_like_suffixes):
                try:
                    float(value)  # looks numeric but parsed as str -> the trap
                    offenders.append(f"{section_name}.{key} = {value!r}")
                except ValueError:
                    pass
    assert not offenders, f"YAML-1.1 float trap detected: {offenders}"


def test_scientific_notation_without_decimal_point_raises_config_error():
    raw = load_raw_yaml("config/default_config.yaml")
    raw["simulation"]["symbol_rate"] = "1e11"  # the trap: parses as str
    with pytest.raises(ConfigError, match="YAML-1.1"):
        build_config(raw)


def test_unknown_config_key_raises():
    raw = load_raw_yaml("config/default_config.yaml")
    raw["simulation"]["not_a_real_field"] = 1
    with pytest.raises(ConfigError, match="unknown key"):
        build_config(raw)


@pytest.mark.parametrize("path", ALL_SCENARIO_FILES)
def test_all_shipped_scenarios_load_and_validate(path):
    from core.config import load_config
    load_config("config/default_config.yaml", path if path != "config/default_config.yaml" else None)


def test_same_seed_gives_bit_identical_bits(small_cfg):
    from transmitter.bit_source import BitSource
    sig_a = BitSource(small_cfg).generate()
    sig_b = BitSource(small_cfg).generate()
    assert (sig_a.bits == sig_b.bits).all()


def test_different_seed_gives_different_noise(small_cfg):
    import copy
    import warnings
    from transmitter.bit_source import BitSource
    from transmitter.mapper import Mapper
    from transmitter.pulse_shaper import PulseShaper
    from transmitter.tx_dsp import TxDSP
    from transmitter.dac import DAC
    from channel.laser import Laser

    cfg_a = small_cfg
    cfg_b = copy.deepcopy(small_cfg)
    cfg_b.simulation.seed = small_cfg.simulation.seed + 1

    def run(cfg):
        sig = BitSource(cfg).generate()
        sig = Mapper(cfg).map(sig)
        sig = PulseShaper(cfg).shape(sig)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sig = TxDSP(cfg).process(sig)
            sig = DAC(cfg).convert(sig)
            sig = Laser(cfg).emit(sig)
        return sig

    field_a = run(cfg_a).optical_field
    field_b = run(cfg_b).optical_field
    assert not (field_a == field_b).all()
