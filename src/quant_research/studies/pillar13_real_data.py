"""Pillar 13 real-data study: registered constants and data loading.

Everything here is fixed by docs/projects/pillar-13/PREREGISTRATION.md (tagged
``pillar13-preregistration``). The 16 series, their first days, the excess returns, the costs,
the 30-year exclusion window, the first training sample, the refit schedule and the bootstrap
are the same as Pillar 11's, so they are imported from ``pillar11_real_data`` rather than copied.
Loading computes no statistic; the study driver refuses to run before the tag exists.
"""

from __future__ import annotations

import subprocess
from datetime import date

import pandas as pd

from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies import pillar11_real_data as p11

TAG = "pillar13-preregistration"
SERIES = p11.SERIES
MIN_TRAIN = p11.MIN_TRAIN  # first fit on the first 1,000 returns (section 4)
REFIT_EVERY = p11.REFIT_EVERY
CAP = p11.CAP
COST_MULTIPLIERS = p11.COST_MULTIPLIERS
SEED, BOOT_BLOCK, BOOT_REPS, ALPHA = p11.SEED, p11.BOOT_BLOCK, p11.BOOT_REPS, p11.ALPHA
STATES = (2, 3)  # two for the headline, three as the registered sensitivity
HEADLINE_STATES = 2
SPLIT = pd.Timestamp("2008-01-01")  # exploratory: before and after 2008
BOCPD_PRIOR_DAYS = 250  # prior variance from the first 250 returns (ADR-0082)

# section 7: the full history stops before the forward holdout, which opens once, later
HOLDOUT_START = pd.Timestamp("2027-12-01")
HOLDOUT_OPENS = date(2029, 12, 1)
HOLDOUT_TAG = "pillar13-holdout-opened"

# section 6: events fixed in the pre-registration, set beside the change points (no test)
EVENTS: tuple[tuple[str, str, str], ...] = (
    ("End of Bretton Woods", "1973-03-19", "1973-03-19"),
    ("Volcker disinflation", "1979-10-06", "1982-10-31"),
    ("1987 crash", "1987-10-19", "1987-10-19"),
    ("ERM crisis", "1992-09-16", "1992-09-16"),
    ("LTCM and Russian default", "1998-08-17", "1998-10-15"),
    ("Lehman", "2008-09-15", "2008-09-15"),
    ("Euro crisis", "2010-05-01", "2012-07-26"),
    ("Swiss franc floor removed", "2015-01-15", "2015-01-15"),
    ("March 2020", "2020-03-01", "2020-03-31"),
    ("2022 rate rise", "2022-03-16", "2022-12-31"),
)


def guard(settings: Settings, tag: str = TAG) -> None:
    """Refuse to touch real data unless the pre-registration tag exists."""
    res = subprocess.run(["git", "-C", str(settings.root), "tag", "-l", tag],
                         capture_output=True, text=True, check=False)  # fmt: skip
    if res.returncode != 0 or not res.stdout.strip():
        raise ConfigError(f"the pre-registration is not tagged ({tag}); no real-data run before it")


def returns(settings: Settings, label: str, end: pd.Timestamp | None = HOLDOUT_START) -> pd.Series:
    """Daily log returns from the registered first day. By default every return dated on or
    after the holdout start is cut off, so the full-history run cannot see the holdout."""
    r = p11.forecast_returns(settings, label)
    if end is not None:
        r = r.loc[r.index < end]
    if len(r) <= MIN_TRAIN:
        raise ConfigError(f"{label}: {len(r)} returns, need more than {MIN_TRAIN}")
    return r
