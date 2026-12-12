"""Find the studies that ``qrf study <name>`` can run.

A study module opts in with a top-level ``STUDY_NAME = "<name>"`` and a ``run(settings)``
function. Names are read from the source files without importing them (studies pull in heavy
plotting and statistics code), so the command-line parser stays fast. Parallel work on several
pillars then never edits a shared list (ADR-0090).
"""

from __future__ import annotations

import ast
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from quant_research.errors import ConfigError

PACKAGE = "quant_research.studies"
ATTR = "STUDY_NAME"


def _declared_name(path: Path) -> str | None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target, value = node.targets[0], node.value
        if isinstance(target, ast.Name) and target.id == ATTR and isinstance(value, ast.Constant):
            return value.value if isinstance(value.value, str) else None
    return None


def discover(folder: Path | None = None) -> dict[str, str]:
    """Study name -> module name, for every module in the studies folder that declares one."""
    root = folder or Path(__file__).parent
    found: dict[str, str] = {}
    for path in sorted(root.glob("*.py")):
        name = _declared_name(path)
        if name is None:
            continue
        if name in found:
            raise ConfigError(f"study name {name!r} declared by {found[name]} and {path.stem}")
        found[name] = path.stem
    return found


def runner(name: str) -> Callable[[Any], object]:
    """Import the study called ``name`` and return its ``run`` function."""
    studies = discover()
    if name not in studies:
        raise ConfigError(f"unknown study {name!r}; known: {', '.join(sorted(studies))}")
    module = importlib.import_module(f"{PACKAGE}.{studies[name]}")
    run = getattr(module, "run", None)
    if not callable(run):
        raise ConfigError(f"study module {studies[name]} has no run(settings) function")
    return run
