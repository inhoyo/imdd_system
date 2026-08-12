"""The `Signal` data model that flows through every pipeline block (R4).

Every block asserts the input `domain`/`units` it expects and sets the output
`domain`/`units` explicitly. This is what makes "modulator before laser"
structurally impossible (R4/§4): `Modulator.modulate()` asserts
`sig.optical_field is not None`, which is only true after `Laser.emit()` has
run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np

from core.rng import RNGRegistry


class Domain(str, Enum):
    BITS = "BITS"
    SYMBOLS = "SYMBOLS"
    ELECTRICAL_NORM = "ELECTRICAL_NORM"
    ELECTRICAL_V = "ELECTRICAL_V"
    OPTICAL_FIELD = "OPTICAL_FIELD"
    PHOTOCURRENT_A = "PHOTOCURRENT_A"
    SAMPLES_LSB = "SAMPLES_LSB"
    DECIDED_SYMBOLS = "DECIDED_SYMBOLS"
    DECIDED_BITS = "DECIDED_BITS"


# Canonical units tag per domain (§3.1). Blocks should set sig.units to this
# value when they set sig.domain, unless there is a documented reason not to.
CANONICAL_UNITS: dict[Domain, str] = {
    Domain.BITS: "-",
    Domain.SYMBOLS: "-",
    Domain.ELECTRICAL_NORM: "-",
    Domain.ELECTRICAL_V: "V",
    Domain.OPTICAL_FIELD: "sqrt(W)",
    Domain.PHOTOCURRENT_A: "A",
    Domain.SAMPLES_LSB: "LSB",
    Domain.DECIDED_SYMBOLS: "-",
    Domain.DECIDED_BITS: "-",
}


class DomainError(Exception):
    """Raised when a block receives a Signal in a domain/units it cannot consume."""


@dataclass
class LogEntry:
    block: str
    params: dict[str, Any]
    duration_s: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class Signal:
    # --- payload ---
    data: np.ndarray
    optical_field: Optional[np.ndarray]
    domain: Domain
    units: str

    # --- time / rate ---
    t: np.ndarray
    fs: float
    sps: int
    symbol_rate: float

    # --- reference / truth ---
    modulation: str
    bits: np.ndarray
    symbols: np.ndarray
    preamble_len_sym: int
    gray_map: np.ndarray

    # --- optical parameters ---
    wavelength_m: float
    power_dBm: float

    # --- bookkeeping ---
    delay_samples: float
    rng: RNGRegistry

    log: list[LogEntry] = field(default_factory=list)
    checks: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Domain / invariant enforcement (R4)
    # ------------------------------------------------------------------
    def assert_domain(self, *allowed: Domain) -> None:
        if self.domain not in allowed:
            names = ", ".join(d.value for d in allowed)
            raise DomainError(
                f"expected domain in [{names}], got {self.domain.value}"
            )

    def assert_invariants(self, atol_fs: float = 1e-3) -> None:
        if len(self.t) != len(self.data):
            raise DomainError(
                f"len(t)={len(self.t)} != len(data)={len(self.data)}"
            )
        if self.optical_field is not None and len(self.optical_field) != len(self.data):
            raise DomainError(
                f"len(optical_field)={len(self.optical_field)} != len(data)={len(self.data)}"
            )
        expected_fs = self.sps * self.symbol_rate
        if abs(self.fs - expected_fs) > atol_fs:
            raise DomainError(
                f"fs={self.fs} != sps*symbol_rate={expected_fs} (sps={self.sps}, "
                f"symbol_rate={self.symbol_rate}); a block changed rate without "
                "resampling explicitly"
            )

    def set_domain(self, domain: Domain, units: Optional[str] = None) -> None:
        self.domain = domain
        self.units = units if units is not None else CANONICAL_UNITS[domain]

    # ------------------------------------------------------------------
    # Power bookkeeping
    # ------------------------------------------------------------------
    def update_power_dBm(self, ref_impedance_ohm: float = 50.0) -> Optional[float]:
        """Recompute `power_dBm` from the current representation.

        - OPTICAL_FIELD: P[W] = mean(|E|^2), since `optical_field` is defined
          (§3.1) such that abs(E)**2 is instantaneous optical power in W.
        - ELECTRICAL_V: average power dissipated into a standard
          `ref_impedance_ohm` (50 ohm) reference load. This is a documented
          convention (R10), not a physical requirement of the drive circuit;
          it exists only so pre/post stage power figures are comparable.
        - ELECTRICAL_NORM, BITS, SYMBOLS, SAMPLES_LSB, DECIDED_*: dimensionless
          or digital-code domains; "power" is not a meaningful physical
          quantity there, so power_dBm is left unchanged.
        - PHOTOCURRENT_A: a current, not a power; power_dBm is left unchanged.
          Use `metrics.link_budget` for photocurrent-domain statistics.
        """
        if self.domain == Domain.OPTICAL_FIELD and self.optical_field is not None:
            p_w = float(np.mean(np.abs(self.optical_field) ** 2))
            self.power_dBm = 10.0 * np.log10(p_w / 1e-3) if p_w > 0 else -np.inf
            return self.power_dBm
        if self.domain == Domain.ELECTRICAL_V:
            p_w = float(np.mean(self.data.real ** 2)) / ref_impedance_ohm
            self.power_dBm = 10.0 * np.log10(p_w / 1e-3) if p_w > 0 else -np.inf
            return self.power_dBm
        return self.power_dBm

    # ------------------------------------------------------------------
    # Snapshots (§3.3) — bounded-size views for plotting, never full copies
    # ------------------------------------------------------------------
    def add_snapshot(self, block: str, max_psd_points: int = 4096) -> None:
        from scipy import signal as _sps  # local import to keep core light

        n_time = min(64 * self.sps, len(self.data))
        samples = np.asarray(self.data[:n_time]).copy()

        x = np.asarray(self.data)
        decim = max(1, len(x) // (max_psd_points * 8))
        x_dec = x[::decim]
        fs_dec = self.fs / decim
        nperseg = min(len(x_dec), max(256, max_psd_points // 2))
        if len(x_dec) >= 8:
            f, pxx = _sps.welch(x_dec.real if np.iscomplexobj(x_dec) else x_dec,
                                 fs=fs_dec, nperseg=nperseg)
        else:
            f, pxx = np.array([]), np.array([])

        stats = {
            "mean": complex(np.mean(x)) if np.iscomplexobj(x) else float(np.mean(x)),
            "std": float(np.std(x.real)) if np.iscomplexobj(x) else float(np.std(x)),
            "min": float(np.min(x.real)) if np.iscomplexobj(x) else float(np.min(x)),
            "max": float(np.max(x.real)) if np.iscomplexobj(x) else float(np.max(x)),
            "papr_dB": _papr_dB(x),
        }

        power_dBm = None
        if self.domain == Domain.OPTICAL_FIELD:
            p_w = float(np.mean(np.abs(x) ** 2))
            power_dBm = 10.0 * np.log10(p_w / 1e-3) if p_w > 0 else float("-inf")
        elif self.domain == Domain.ELECTRICAL_V:
            p_w = float(np.mean(x.real ** 2)) / 50.0
            power_dBm = 10.0 * np.log10(p_w / 1e-3) if p_w > 0 else float("-inf")

        self.metadata.setdefault("snapshots", []).append({
            "block": block,
            "domain": self.domain.value,
            "units": self.units,
            "samples": samples,
            "psd_f": f,
            "psd_pxx": pxx,
            "stats": stats,
            "power_dBm": power_dBm,
        })


def _papr_dB(x: np.ndarray) -> float:
    p = np.abs(x) ** 2 if np.iscomplexobj(x) else x.astype(float) ** 2
    mean_p = np.mean(p)
    if mean_p <= 0:
        return float("nan")
    return 10.0 * np.log10(np.max(p) / mean_p)
