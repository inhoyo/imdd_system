"""Rx DSP orchestrator: PHOTOCURRENT_A -> DECIDED_BITS (§4 pipeline).

    ADC -> TimingRecovery -> FFE -> (MLSE | DFE | neither) -> Slicer

MLSE takes priority over DFE when both are enabled (see
`receiver/equalizer.py` module docstring for why cascading them would be
redundant/inconsistent); this choice is logged so it's visible in the run
manifest, not silently decided.
"""
from __future__ import annotations

from core.signal import Signal
from receiver.adc import ADC
from receiver.equalizer import DFE, FFE, MLSE
from receiver.slicer import Slicer
from receiver.timing_recovery import TimingRecovery


class RxDSP:
    def __init__(self, cfg):
        self.cfg = cfg

    def process(self, sig: Signal) -> Signal:
        rx = self.cfg.receiver
        sig = ADC(self.cfg).convert(sig)
        sig = TimingRecovery(self.cfg).recover(sig)
        sig = FFE(self.cfg).equalize(sig)

        if rx.mlse_enabled and rx.dfe_enabled:
            sig.metadata["equalizer_priority_note"] = (
                "both dfe_enabled and mlse_enabled were true; MLSE was used and "
                "DFE was skipped (cascading full decision-feedback ISI "
                "cancellation followed by Viterbi re-estimation of the same "
                "ISI is redundant -- see receiver/equalizer.py)"
            )
        if rx.mlse_enabled:
            sig = MLSE(self.cfg).equalize(sig)
        elif rx.dfe_enabled:
            sig = DFE(self.cfg).equalize(sig)

        sig = Slicer(self.cfg).decide(sig)
        return sig
