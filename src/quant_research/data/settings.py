"""Paths, configuration and secrets.

Secrets come from environment variables, loaded from a git-ignored ``.env`` file at the
repository root. They are never logged or written to disk by the framework.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

from quant_research.errors import ConfigError


def repo_root(start: Path | None = None) -> Path:
    """Nearest parent directory containing pyproject.toml and config/."""
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists() and (p / "config").is_dir():
            return p
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    config_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def clean_dir(self) -> Path:
        return self.data_dir / "clean"

    @property
    def warehouse(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    def instruments(self) -> dict:
        """``instruments.yaml`` plus every ``instruments.d/*.yaml`` (one file per pillar, so
        parallel work never edits the same file, ADR-0090), merged section by section."""
        base = yaml.safe_load((self.config_dir / "instruments.yaml").read_text())
        extra_dir = self.config_dir / "instruments.d"
        extras = sorted(extra_dir.glob("*.yaml")) if extra_dir.is_dir() else []
        return merge_instruments(
            base, [(f.name, yaml.safe_load(f.read_text()) or {}) for f in extras]
        )

    def sources(self) -> dict:
        return yaml.safe_load((self.config_dir / "sources.yaml").read_text())["sources"]


def load_settings(root: Path | None = None, data_dir: Path | None = None) -> Settings:
    root = root or repo_root()
    load_dotenv(root / ".env", override=False)
    data = data_dir or Path(os.environ.get("QRF_DATA_DIR", root / "data"))
    return Settings(root=root, data_dir=Path(data), config_dir=root / "config")


@cache
def secret(name: str) -> str:
    """Read an API key from the environment; fail clearly (without echoing values)."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to .env (see .env.example).")
    return value


def merge_instruments(base: dict, extras: list[tuple[str, dict]]) -> dict:
    """Add each extra file's sections to ``base``. A section that is a mapping gains new
    entries; an entry or a non-mapping section defined twice is a ConfigError, so two files can
    never silently override each other."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for fname, extra in extras:
        if not isinstance(extra, dict):
            raise ConfigError(f"{fname}: top level must be a mapping of sections")
        for section, value in extra.items():
            if section not in out:
                out[section] = dict(value) if isinstance(value, dict) else value
                continue
            if not (isinstance(out[section], dict) and isinstance(value, dict)):
                raise ConfigError(f"{fname}: section {section!r} is already defined")
            clash = set(out[section]) & set(value)
            if clash:
                raise ConfigError(f"{fname}: {section} entries already defined: {sorted(clash)}")
            out[section].update(value)
    return out
