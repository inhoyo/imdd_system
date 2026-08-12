"""PAM4 Gray mapper (§6.2).

Bit pairs -> symbol index -> normalized level:

    bits   symbol   level (normalized to [-1,+1])
    00       0        -3/3
    01       1        -1/3
    11       2        +1/3
    10       3        +3/3

This is a Gray code: adjacent levels differ by exactly one bit. At high SNR,
almost all symbol errors are to the nearest neighbor level, i.e. a 1-bit
error, so bit error rate (BER) approx= symbol error rate (SER) / 2
(bits_per_symbol), rather than being multiplied by the number of bits that
happen to differ between the *true* and *decided* symbol (which can be 2 for
a non-Gray code's worst-case adjacent confusion). Reference: any digital
communications text, e.g. Proakis & Salehi §7.2 (Gray coding).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.signal import Domain, Signal

GRAY_MAP = np.array([
    [0, 0],  # symbol 0 -> -3/3
    [0, 1],  # symbol 1 -> -1/3
    [1, 1],  # symbol 2 -> +1/3
    [1, 0],  # symbol 3 -> +3/3
], dtype=np.uint8)

LEVELS_NORM = np.array([-3.0, -1.0, 1.0, 3.0]) / 3.0

_BIT_PAIR_TO_SYMBOL = np.zeros(4, dtype=int)
for _idx, (_b0, _b1) in enumerate(GRAY_MAP):
    _BIT_PAIR_TO_SYMBOL[_b0 * 2 + _b1] = _idx


class Mapper:
    def __init__(self, cfg):
        self.cfg = cfg

    def map(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.BITS)
        t0 = time.perf_counter()

        bps = self.cfg.modulation.bits_per_symbol
        if bps != 2:
            raise NotImplementedError("only PAM4 (bits_per_symbol=2) is implemented")
        if len(sig.data) % bps != 0:
            raise ValueError(f"bit array length {len(sig.data)} not a multiple of {bps}")

        pairs = sig.data.reshape(-1, bps).astype(int)
        binary_value = pairs[:, 0] * 2 + pairs[:, 1]
        symbols = _BIT_PAIR_TO_SYMBOL[binary_value]

        sig.symbols = symbols.copy()
        sig.data = symbols.astype(int)
        sig.gray_map = GRAY_MAP.copy()
        sig.t = np.arange(len(symbols), dtype=float)
        sig.set_domain(Domain.SYMBOLS)
        sig.assert_invariants()

        checks = PhysicsCheck("Mapper")
        checks.assert_true(
            "symbol_count",
            len(symbols) == len(sig.bits) // bps,
            "mapped symbol count does not match bits/bits_per_symbol",
            severity="error",
            value=len(symbols),
        )
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Mapper")
        sig.log.append(_log_entry("Mapper", {"bits_per_symbol": bps}, time.perf_counter() - t0))
        return sig


def _log_entry(block, params, dt, diagnostics=None):
    from core.signal import LogEntry
    return LogEntry(block=block, params=params, duration_s=dt, diagnostics=diagnostics or {})
