"""Explicitly non-passive PNP nonlinearity options.

A passive MZI mesh (beamsplitters + phase shifters only, no gain/absorption
medium) can only realize a LINEAR, sub-unitary operation on the optical
field -- that's the whole content of `pnp.passive_constraint` (§9.2-
equivalent) and is enforced at config-load time (`core/config.py:
validate_physics`, which raises if `nonlinearity != 'none'` together with
`passive_constraint=True` at `position='pre_pd'`).

`nonlinearity='none'` (the only value used by every provided scenario) is a
no-op here. Anything else would require an ACTIVE device (e.g. an SOA
operated into gain compression, or a saturable absorber) with its own
carrier-dynamics/gain-recovery-time model, which is not implemented --
listed here, honestly, as future work rather than silently ignored (R2).
"""
from __future__ import annotations

import numpy as np


def apply_nonlinearity(field: np.ndarray, mode: str, cfg) -> np.ndarray:
    if mode == "none":
        return field
    raise NotImplementedError(
        f"pnp.nonlinearity={mode!r} requires an active (gain/absorption) "
        "device model, which is not implemented. Only 'none' (passive, "
        "linear MZI mesh) is currently realized. If you need this, it "
        "would require: (1) setting pnp.passive_constraint=False so config "
        "validation permits an active device at this position, and (2) "
        "implementing the specific active nonlinearity's physics here "
        "(e.g. an SOA saturation model with its own carrier lifetime, "
        "which is a materially different, non-instantaneous kind of "
        "nonlinearity than a Kerr-type one)."
    )
