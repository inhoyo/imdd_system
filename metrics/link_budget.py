"""Power & noise budget table, assembled from the diagnostics every block
already recorded in `sig.log` / `sig.metadata` during the actual run (R2:
nothing here is recomputed from a separate idealized model -- it's a
readout of the same simulated data used everywhere else).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LinkBudgetEntry:
    block: str
    note: str
    value: float


@dataclass
class LinkBudgetResult:
    power_stages_dBm: list
    noise_budget: dict
    dominant_noise_source: str
    entries: list = field(default_factory=list)

    def as_table_str(self) -> str:
        lines = ["Power stages:"]
        for block, p in self.power_stages_dBm:
            lines.append(f"  {block:<20s} {p:8.3f} dBm")
        lines.append("Noise budget (post-PD/TIA bandwidth, measured std):")
        for name, val in self.noise_budget.items():
            lines.append(f"  {name:<20s} {val}")
        lines.append(f"Dominant noise source: {self.dominant_noise_source}")
        return "\n".join(lines)


def build_link_budget(sig) -> LinkBudgetResult:
    power_stages = [
        (snap["block"], snap["power_dBm"])
        for snap in sig.metadata.get("snapshots", [])
        if snap.get("power_dBm") is not None
    ]

    noise_budget = sig.metadata.get("noise_budget", {})
    dominant = noise_budget.get("dominant_source", "unknown")

    return LinkBudgetResult(
        power_stages_dBm=power_stages, noise_budget=noise_budget, dominant_noise_source=dominant,
    )
