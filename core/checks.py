"""Physics-check framework (R9: fail loudly, no silent passes).

Every block's `_check_physics(sig)` method builds a `PhysicsCheck` accumulator,
calls `.assert_true(...)` for each invariant/diagnostic, and returns
`.finalize()`. Failing an "error" severity check raises `PhysicsError`
immediately (hard stop). Failing a "warn" severity check emits a
`PhysicsWarning` (visible, structured, never swallowed) but lets the pipeline
continue so a full run can still produce a diagnosable result.

There is no "everything is fine" default message: a `CheckResult` only exists
because a specific named condition was evaluated, and its `passed` field
always reflects the actual outcome.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any


class PhysicsWarning(UserWarning):
    """A physics/engineering invariant was violated at 'warn' severity."""


class PhysicsError(Exception):
    """A physics/engineering invariant was violated at 'error' severity."""


@dataclass
class CheckResult:
    block: str
    name: str
    passed: bool
    severity: str  # 'info' | 'warn' | 'error'
    message: str
    value: Any = None
    threshold: Any = None


class PhysicsCheck:
    """Per-block accumulator used inside `_check_physics`."""

    def __init__(self, block_name: str):
        self.block = block_name
        self.results: list[CheckResult] = []

    def assert_true(
        self,
        name: str,
        condition: bool,
        message: str,
        severity: str = "warn",
        value: Any = None,
        threshold: Any = None,
    ) -> CheckResult:
        if severity not in ("info", "warn", "error"):
            raise ValueError(f"unknown severity {severity!r}")
        passed = bool(condition)
        result = CheckResult(
            block=self.block,
            name=name,
            passed=passed,
            severity=severity,
            message=message,
            value=value,
            threshold=threshold,
        )
        self.results.append(result)
        if not passed:
            full_msg = f"[{self.block}] {name}: {message}"
            if value is not None or threshold is not None:
                full_msg += f" (value={value!r}, threshold={threshold!r})"
            if severity == "error":
                raise PhysicsError(full_msg)
            elif severity == "warn":
                warnings.warn(full_msg, PhysicsWarning, stacklevel=2)
            # severity == "info": recorded but never raised/warned
        return result

    def info(self, name: str, value: Any, message: str = "") -> CheckResult:
        return self.assert_true(name, True, message, severity="info", value=value)

    def finalize(self) -> list[CheckResult]:
        return self.results
