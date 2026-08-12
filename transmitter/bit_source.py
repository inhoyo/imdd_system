"""Bit source: PRBS or uniform-random bits, with a preamble prefix (§6.1).

The preamble is the first `n_preamble_symbols` symbols' worth of bits: a
known, spectrally rich (PRBS) sequence so equalizer adaptation (Tx FFE, Rx
FFE/DFE, PNP weights) is well-conditioned even when `bit_source=random` is
selected for the payload. R6 (no train/test leakage) is enforced by
`sig.preamble_len_sym`, which every adaptive block must respect and BER
counting must exclude.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.rng import RNGRegistry
from core.signal import Domain, LogEntry, Signal
from transmitter.mapper import GRAY_MAP

# Fibonacci LFSR tap sets for maximal-length sequences (Xilinx XAPP052-style
# tap tables). NOTE (R10): these are standard maximal-length polynomials, but
# we do not claim bit-exact conformance to the ITU-T O.150 reference PRBS13/
# PRBS31 sequences (which fix the exact polynomial AND the seed/inversion
# convention for interoperability testing). For this simulator, what matters
# physically is a long, spectrally flat, non-repeating-within-record
# pseudorandom bit sequence to drive realistic DSP adaptation and BER
# counting -- not bit-exact standards conformance.
_PRBS_TAPS = {
    13: (13, 12, 2, 1),   # x^13+x^12+x^2+x+1
    31: (31, 28),         # x^31+x^28+1 (matches ITU-T O.150 PRBS31)
}


def prbs_bits(order: int, n_bits: int) -> np.ndarray:
    if order not in _PRBS_TAPS:
        raise NotImplementedError(f"PRBS order {order} not implemented; supported: {sorted(_PRBS_TAPS)}")
    taps = _PRBS_TAPS[order]
    reg = np.ones(order, dtype=np.uint8)  # all-ones seed avoids the all-zero lock state
    out = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        fb = 0
        for tp in taps:
            fb ^= reg[tp - 1]
        out[i] = reg[order - 1]
        reg[1:] = reg[:-1]
        reg[0] = fb
    return out


class BitSource:
    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self) -> Signal:
        t0 = time.perf_counter()
        sim = self.cfg.simulation
        mod = self.cfg.modulation

        rng_registry = RNGRegistry(sim.seed)
        bits_rng = rng_registry.get("bits")

        bps = mod.bits_per_symbol
        n_bits = sim.n_bits
        if n_bits % bps != 0:
            raise ValueError(f"simulation.n_bits={n_bits} not a multiple of bits_per_symbol={bps}")

        source = sim.bit_source
        if source == "prbs13q":
            bits = prbs_bits(13, n_bits)
        elif source == "prbs31q":
            bits = prbs_bits(31, n_bits)
        elif source == "random":
            bits = bits_rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        else:
            raise ValueError(f"unknown simulation.bit_source={source!r}")

        symbol_rate = sim.symbol_rate
        sps = sim.sps
        fs = sps * symbol_rate

        sig = Signal(
            data=bits.copy(),
            optical_field=None,
            domain=Domain.BITS,
            units="-",
            t=np.arange(n_bits, dtype=float),
            fs=fs,
            sps=sps,
            symbol_rate=symbol_rate,
            modulation=mod.format,
            bits=bits.copy(),
            symbols=np.zeros(0, dtype=int),
            preamble_len_sym=sim.n_preamble_symbols,
            gray_map=GRAY_MAP.copy(),
            wavelength_m=self.cfg.channel.wavelength_nm * 1e-9,
            power_dBm=float("nan"),
            delay_samples=0.0,
            rng=rng_registry,
        )
        sig.assert_invariants()

        checks = PhysicsCheck("BitSource")
        preamble_len_bits = sim.n_preamble_symbols * bps
        checks.assert_true(
            "preamble_fits_in_record",
            preamble_len_bits < n_bits,
            "preamble is longer than the whole simulated bit record",
            severity="error",
            value=preamble_len_bits,
            threshold=n_bits,
        )
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("BitSource")
        sig.log.append(LogEntry(
            block="BitSource",
            params={"n_bits": n_bits, "bit_source": source, "seed": sim.seed},
            duration_s=time.perf_counter() - t0,
        ))
        return sig
