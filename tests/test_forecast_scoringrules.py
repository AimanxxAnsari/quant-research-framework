"""Cross-check our scores against scoringrules (test-only; skipped if it is not installed).

ADR-0072: the scores are our own code; scoringrules (Apache-2.0) is an outside reference.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.forecast import scores

sr = pytest.importorskip("scoringrules")

RNG = np.random.default_rng(20261225)
N = 500


def test_binary_scores_match() -> None:
    p = RNG.uniform(0.01, 0.99, N)
    y = (RNG.random(N) < p).astype(float)
    assert np.allclose(scores.brier(p, y), sr.brier_score(y, p), rtol=1e-12, atol=1e-15)
    assert np.allclose(scores.log_score_binary(p, y), sr.log_score(y, p), rtol=1e-10)


def test_density_log_scores_match() -> None:
    y, mu, s = RNG.normal(size=N), RNG.normal(size=N) * 0.1, RNG.uniform(0.3, 2.0, N)
    assert np.allclose(scores.log_score_normal(y, mu, s), sr.logs_normal(y, mu, s), rtol=1e-10)
    df = RNG.uniform(2.5, 30.0, N)
    assert np.allclose(scores.log_score_t(y, mu, s, df), sr.logs_t(y, df, mu, s), rtol=1e-10)


@pytest.mark.parametrize("tau", [0.025, 0.1, 0.5, 0.9])
def test_pinball_matches_quantile_score(tau: float) -> None:
    y, q = RNG.normal(size=N), RNG.normal(size=N)
    assert np.allclose(scores.pinball(y, q, tau), sr.quantile_score(y, q, tau), rtol=1e-12)
