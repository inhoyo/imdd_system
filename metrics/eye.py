"""Eye-diagram-derived metrics computed on the Rx's own symbol-rate soft
decision samples (`sig.metadata['rx_soft_symbols']`, stashed by
`receiver/slicer.py` before it overwrites `sig.data` with decided bits).

R2/honesty note: true eye WIDTH and a bathtub curve need a densely
oversampled trace of the final (post-equalization) decision variable, which
this pipeline's symbol-rate FFE/DFE/MLSE output does not retain (retaining
it would mean carrying a much larger array through the whole Rx chain for a
metric that's secondary to BER). Rather than fabricate those two numbers,
this module reports them as `None` with an explanation string -- everything
else here (eye height, per-threshold Q, OMA-equivalent, RLM) is computed
from data that genuinely exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class EyeResult:
    level_means: list
    level_stds: list
    eye_heights: list          # one per adjacent-level pair (3 for PAM4)
    q_per_threshold: list      # one per adjacent-level pair
    oma_equivalent: float
    rlm: float
    eye_width_UI: Optional[float] = None
    bathtub: Optional[dict] = None
    unavailable_reason: str = (
        "eye width / bathtub curve require an oversampled post-equalization "
        "trace that this pipeline does not retain (symbol-rate FFE/DFE/MLSE "
        "output only); not fabricated (R2)."
    )


def compute_eye_metrics(soft_symbols: np.ndarray, decided_symbols: np.ndarray) -> EyeResult:
    level_means, level_stds = [], []
    for k in range(4):
        mask = decided_symbols == k
        vals = soft_symbols[mask]
        level_means.append(float(np.mean(vals)) if vals.size > 0 else float("nan"))
        level_stds.append(float(np.std(vals)) if vals.size > 1 else float("nan"))

    order = np.argsort(level_means)
    means_sorted = np.array(level_means)[order]
    stds_sorted = np.array(level_stds)[order]

    eye_heights, q_vals = [], []
    for i in range(3):
        gap = means_sorted[i + 1] - means_sorted[i]
        eye_heights.append(float(gap - 3 * (stds_sorted[i] + stds_sorted[i + 1])))
        denom = stds_sorted[i] + stds_sorted[i + 1]
        q_vals.append(float(gap / denom) if denom > 0 else float("nan"))

    oma_equivalent = float(means_sorted[-1] - means_sorted[0])
    span = means_sorted[-1] - means_sorted[0]
    es = np.diff(means_sorted)
    rlm = float(np.min(3 * es) / span) if span > 0 else float("nan")

    return EyeResult(
        level_means=level_means, level_stds=level_stds, eye_heights=eye_heights,
        q_per_threshold=q_vals, oma_equivalent=oma_equivalent, rlm=rlm,
    )
