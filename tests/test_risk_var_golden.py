"""Pillar 5 depends on risk/var.py. Pillar 9 adds new modules beside it and must not change it.

The hash below was taken on origin/main before any Pillar 9 work (2026-12-25). If it changes,
Pillar 5's published numbers may have changed too.
"""

from __future__ import annotations

import hashlib

import numpy as np

from quant_research.risk.var import breaches, ewma_normal_var, historical_var, kupiec_pof

GOLDEN = "abfb5dd17f29d10f6727be0e64da4ed2090209a9cd45f39a5b8dcab13eb31606"


def test_pillar5_var_functions_unchanged() -> None:
    r = np.random.default_rng(20261225).standard_t(5, 1500) * 0.006
    h = historical_var(r)
    e = ewma_normal_var(r)
    b = breaches(r, h)
    k = kupiec_pof(int(b.sum()), b.size)
    m = hashlib.sha256()
    for a in (h, e, b):
        m.update(np.ascontiguousarray(a).tobytes())
    m.update(repr(sorted(k.items())).encode())
    assert m.hexdigest() == GOLDEN
