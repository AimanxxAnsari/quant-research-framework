"""``SnapshotSource`` over the raw store (ADR-0003): every stored download, parsed.

Each stored snapshot of a dataset becomes one ``VintageSnapshot`` with the snapshot's own
SHA-256 and retrieval time, so ``first_published`` sees the revision history exactly as the
raw store kept it. ``unchanged`` events add nothing: the first stored copy already carries the
earliest time the bytes were seen. ``RawStore.read`` re-checks each file's hash.

Only raw series can be read here. Prices derived in the clean layer (the par-bond indices,
ADR-0017) are settled from their raw yields with a par-bond transform instead (ADR-0074).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime

import pandas as pd

from quant_research.data.raw_store import RawStore
from quant_research.forecast.errors import ResolutionError
from quant_research.forecast.resolve import VintageSnapshot

Parser = Callable[[bytes, str], pd.DataFrame]


def default_parsers() -> dict[str, Parser]:
    """The collectors' own parsers, by source name."""
    from quant_research.data.collectors import COLLECTORS

    return {name: mod.parse for name, mod in COLLECTORS.items()}


def frame_to_values(df: pd.DataFrame, dataset: str) -> dict[date, float]:
    """``date``/``value`` columns -> {date: value}; duplicate dates are refused."""
    if df.empty:
        return {}
    days = pd.to_datetime(df["date"]).dt.date
    if days.duplicated().any():
        raise ResolutionError(f"{dataset}: a snapshot has duplicate dates")
    return {d: float(v) for d, v in zip(days, df["value"], strict=True)}


class RawStoreSource:
    """Parsed snapshots of raw datasets, cached per (source, dataset)."""

    def __init__(self, store: RawStore, parsers: Mapping[str, Parser] | None = None) -> None:
        self.store = store
        self.parsers = dict(parsers) if parsers is not None else default_parsers()
        self._cache: dict[tuple[str, str], list[VintageSnapshot]] = {}

    def snapshots(self, source: str, dataset: str) -> Sequence[VintageSnapshot]:
        key = (source, dataset)
        if key not in self._cache:
            if source not in self.parsers:
                raise ResolutionError(f"no parser for raw source {source!r}")
            parse = self.parsers[source]
            out = []
            for e in self.store.events():
                if (e.source, e.dataset, e.status) != (source, dataset, "stored"):
                    continue
                values = frame_to_values(parse(self.store.read(e), dataset), dataset)
                out.append(VintageSnapshot(e.sha256, datetime.fromisoformat(e.retrieved_at),
                                           values))  # fmt: skip
            if not out:
                raise ResolutionError(f"the raw store has no snapshot of {source}/{dataset}")
            self._cache[key] = out
        return self._cache[key]
