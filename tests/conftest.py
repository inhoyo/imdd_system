import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import load_config  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "config", "default_config.yaml")
SCENARIOS_DIR = os.path.join(REPO_ROOT, "config", "scenarios")


@pytest.fixture
def default_cfg():
    return load_config(DEFAULT_CONFIG)


@pytest.fixture
def small_cfg():
    """A much smaller config for fast unit tests (fewer bits)."""
    cfg = load_config(DEFAULT_CONFIG)
    cfg.simulation.n_bits = 20000
    cfg.simulation.n_preamble_symbols = 2000
    return cfg
