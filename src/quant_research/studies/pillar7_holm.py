"""Pillar 7, step 6: the Holm adjustment across the five headline tests, and the summary text.

Section 6 of docs/projects/pillar-7/PREREGISTRATION.md: a test rejects when its Holm-adjusted
p-value is below 0.05, adjusting across H1, H2, H3, H4a and H4b together. The p-values are read
from the result files the earlier steps saved in reports/pillar7/; nothing is re-run here and no
number is typed by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.errors import MissingValuesError
from quant_research.reporting import cell, md_table
from quant_research.validation.multiple_testing import holm

ALPHA = 0.05  # family-wise error rate, pre-registration section 6
# A survivor whose adjusted p is above this is called out as surviving with little margin; it is a
# reading aid for the text only and changes no decision.
NARROW = ALPHA / 5


@dataclass(frozen=True)
class Headline:
    """Where one headline test's numbers live in the saved results.

    ``estimate`` is the annualised mean net excess return (a decimal) for the portfolio tests and
    the pooled slope for H2. ``p`` is the two-sided p-value of the registered null.
    """

    test: str
    question: str
    file: str
    row: str
    estimate: str
    t: str
    p: str
    meta: str
    to_2008: str
    from_2009: str


HEADLINES = (
    Headline("H1", "FX carry (HML_FX)", "fx_carry.csv", "top_bottom x1", "mean_ann", "t", "p",
             "fx_meta.json", "top_bottom x1 to 2008", "top_bottom x1 from 2009"),
    Headline("H2", "Fama slope equals 1", "fama.csv", "pooled (fixed effects)", "slope",
             "t_vs_one", "p_vs_one", "fx_meta.json", "pooled to 2008", "pooled from 2009"),
    Headline("H3", "Treasury carry and roll-down", "bond_carry.csv", "top_bottom x1",
             "mean_ann", "t", "p", "bond_meta.json", "top_bottom x1 to 2008",
             "top_bottom x1 from 2009"),
    Headline("H4a", "Cross-sectional currency momentum", "momentum.csv", "xs_top_bottom x1",
             "mean_ann", "t", "p", "momentum_meta.json", "xs_top_bottom x1 to 2008",
             "xs_top_bottom x1 from 2009"),
    Headline("H4b", "Volatility-scaled trend, 16 series", "momentum.csv", "trend_all x1",
             "mean_ann", "t", "p", "momentum_meta.json", "trend_all x1 to 2008",
             "trend_all x1 from 2009"),
)  # fmt: skip


def available(out: Path) -> bool:
    """True when every file the five headline tests need exists in ``out``."""
    return all((out / h.file).exists() and (out / h.meta).exists() for h in HEADLINES)


def holm_table(out: Path) -> pd.DataFrame:
    """The five headline tests with their unadjusted and Holm-adjusted p-values.

    Input: the reports/pillar7 folder. Output: one row per test (index H1 to H4b) with the
    estimate (annual return as a decimal, or the H2 slope), its Newey-West or Driscoll-Kraay
    t-statistic against the registered null, both p-values, whether the test rejects at 5%
    after adjustment, the estimate before and after 2008-12-31, and the data-through date.
    Raises MissingValuesError if a needed p-value is missing.
    """
    rows = []
    for h in HEADLINES:
        df = pd.read_csv(out / h.file, index_col=0)
        meta = json.loads((out / h.meta).read_text(encoding="utf-8"))
        p = cell(df, h.row, h.p)
        if not np.isfinite(p):
            raise MissingValuesError(f"{h.test}: no p-value in {h.file} row {h.row!r}")
        rows.append({"test": h.test, "question": h.question,
                     "estimate": cell(df, h.row, h.estimate), "t": cell(df, h.row, h.t), "p": p,
                     "to_2008": cell(df, h.to_2008, h.estimate),
                     "from_2009": cell(df, h.from_2009, h.estimate),
                     "data_through": str(meta["data_through"])})  # fmt: skip
    table = pd.DataFrame(rows).set_index("test")
    table["p_holm"] = holm(table["p"].to_numpy())
    table["rejects"] = table["p_holm"] < ALPHA
    return table


def _p(p: float) -> str:
    return "below 0.0001" if p < 1e-4 else f"{p:.4f}"


def _est(test: str, v: float) -> str:
    return f"slope {v:.2f}" if test == "H2" else f"{100 * v:.2f}% a year"


def _names(tests: list[str]) -> str:
    if not tests:
        return "none"
    return tests[0] if len(tests) == 1 else ", ".join(tests[:-1]) + " and " + tests[-1]


def summary_text(table: pd.DataFrame) -> str:
    """Plain-English summary of which tests survive, built from the Holm table."""
    keep = [str(t) for t in table.index[table["rejects"]]]
    drop = [str(t) for t in table.index[~table["rejects"]]]
    lead = (
        f"Holm's step-down adjustment across the five headline tests leaves {len(keep)} of 5 "
        f"significant at the 5% family-wise level: {_names(keep)}. {_names(drop)} "
        f"{'does' if len(drop) == 1 else 'do'} not survive."
    )
    bullets = []
    for t in table.index:
        r = table.loc[t]
        word = "rejects" if r["rejects"] else "does not reject"
        bullets.append(
            f"- {t}, {r['question']}: {_est(str(t), float(r['estimate']))}, "
            f"unadjusted p {_p(float(r['p']))}, Holm p {_p(float(r['p_holm']))}, so it {word}."
        )
    parts = [lead, "\n".join(bullets)]
    close = [str(t) for t in keep if cell(table, t, "p_holm") > NARROW]
    if close:
        parts.append(
            f"{_names(close)} {'survives' if len(close) == 1 else 'survive'} with little "
            f"margin: adjusted p above {NARROW:.2f}, a fifth of the threshold."
        )
    if "H2" in keep:
        parts.append(
            "Rejecting a slope of 1 in H2 confirms the forward-premium puzzle: currencies with "
            "higher interest rates did not depreciate by the rate gap, as uncovered interest "
            "parity says they should. That is a statement about prices, not a trading result "
            "of its own; H1 tests whether trading on it paid."
        )
    return "\n\n".join(parts)


def holm_md(table: pd.DataFrame) -> str:
    """Markdown table of the five tests: estimate, t, both p-values and the verdict."""
    shown = pd.DataFrame(
        {
            "Question": table["question"],
            "Estimate": [_est(str(t), float(v)) for t, v in table["estimate"].items()],
            "t": [f"{v:.2f}" for v in table["t"]],
            "p": [_p(float(v)) for v in table["p"]],
            "Holm p": [_p(float(v)) for v in table["p_holm"]],
            "Rejects at 5%": ["yes" if v else "no" for v in table["rejects"]],
            "Data through": table["data_through"],
        },
        index=table.index,
    )
    shown.index.name = "Test"
    return md_table(shown)


def split_md(table: pd.DataFrame) -> str:
    """Markdown table of each headline estimate over the full history, to 2008 and from 2009."""
    shown = pd.DataFrame(
        {
            "Question": table["question"],
            "Full history": [_est(str(t), float(v)) for t, v in table["estimate"].items()],
            "To 2008": [_est(str(t), float(v)) for t, v in table["to_2008"].items()],
            "From 2009": [_est(str(t), float(v)) for t, v in table["from_2009"].items()],
        },
        index=table.index,
    )
    shown.index.name = "Test"
    return md_table(shown)
