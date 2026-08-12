"""Named, order-independent RNG stream registry (R7).

Each stream is derived as::

    SeedSequence(entropy=master_seed, spawn_key=(stream_key(name),))

i.e. constructed fresh from the *name* every time, not by repeatedly calling
`.spawn()` on a shared sequence. That is what makes stream derivation
order-independent: adding, removing, or reordering blocks (and therefore the
order in which `.get(name)` is first called) cannot perturb any other
stream's noise realization, because nothing about a stream's derivation
depends on when/whether other streams were requested.

Deviation from the naive sketch (documented per R10): a natural first idea is
`spawn_key=(hash(name),)`. Python's builtin `hash()` for `str` is randomized
per-process via `PYTHONHASHSEED` (a security hardening feature) unless that
env var is pinned, so two runs of the *same* process would already disagree,
silently breaking reproducibility (R7). We use `stream_key()` below instead:
an 8-byte slice of SHA-256(name), which is deterministic across processes,
machines, and Python versions.
"""
from __future__ import annotations

import hashlib

import numpy as np

REQUIRED_STREAMS: tuple[str, ...] = (
    "bits",
    "laser_rin",
    "laser_phase",
    "dac_jitter",
    "dac_thermal",
    "shot",
    "tia",
    "adc_jitter",
    "adc_thermal",
    "pnp_phase_error",
    "fiber_pol",
    # NOTE: self-designed addition (not in the original §3.4 list). SPSA
    # weight training (pnp/training.py) needs its own source of randomness
    # for the +/-1 perturbation directions; without a named stream for it,
    # R7 (order-independent, per-source RNG streams) would be violated by
    # falling back to some ad hoc global generator.
    "pnp_training",
)


def stream_key(name: str) -> int:
    """Deterministic (process/machine-independent) integer key for `name`."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class RNGRegistry:
    """Deterministic, order-independent RNG streams keyed by name."""

    def __init__(self, master_seed: int):
        self.master_seed = int(master_seed)
        self._generators: dict[str, np.random.Generator] = {}

    def get(self, name: str) -> np.random.Generator:
        if name not in self._generators:
            seq = np.random.SeedSequence(self.master_seed, spawn_key=(stream_key(name),))
            self._generators[name] = np.random.default_rng(seq)
        return self._generators[name]

    def __repr__(self) -> str:
        return f"RNGRegistry(master_seed={self.master_seed}, active_streams={sorted(self._generators)})"
