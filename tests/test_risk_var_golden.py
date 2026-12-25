"""Pillar 5 depends on risk/var.py. Pillar 9 adds new modules beside it and must not change it.

The reference values in tests/fixtures/risk_var_golden.json were computed on origin/main
before any Pillar 9 work (2026-12-25). They are compared with a tight tolerance rather than a
byte hash, because BLAS and libm may differ in the last bit between macOS and Linux.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quant_research.risk.var import breaches, ewma_normal_var, historical_var, kupiec_pof

FIXTURE = Path(__file__).parent / "fixtures" / "risk_var_golden.json"
RTOL, ATOL = 1e-12, 1e-14


def _as_array(values: list[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _assert_close(name: str, got: np.ndarray, want: np.ndarray) -> None:
    same_nan = np.isnan(got) == np.isnan(want)
    close = np.isclose(got, want, rtol=RTOL, atol=ATOL, equal_nan=True)
    bad = np.flatnonzero(~(same_nan & close))
    assert bad.size == 0, (
        f"{name} changed at index {bad[0]}: got {got[bad[0]]!r}, reference {want[bad[0]]!r} "
        f"({bad.size} mismatches)"
    )


def test_pillar5_var_functions_unchanged() -> None:
    ref = json.loads(FIXTURE.read_text())
    r = np.random.default_rng(20261225).standard_t(5, 600) * 0.006
    h = historical_var(r)
    _assert_close("historical_var", h, _as_array(ref["historical_var"]))
    _assert_close("ewma_normal_var", ewma_normal_var(r), _as_array(ref["ewma_normal_var"]))
    b = breaches(r, h)
    assert b.tolist() == ref["breaches"], "breaches changed"
    k = kupiec_pof(int(b.sum()), b.size)
    for key, want in ref["kupiec"].items():
        assert np.isclose(k[key], want, rtol=RTOL, atol=ATOL), f"kupiec {key}: {k[key]} vs {want}"
