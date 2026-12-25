"""Hash chain under the ledger: canonical JSON lines, each holding the hash of the one before.

One line of the ledger file is the canonical JSON of

    {"body": {...}, "hash": h_n, "kind": "forecast" | "resolution",
     "prev_hash": h_(n-1), "schema_version": 1, "seq": n}

where ``h_n`` is the SHA-256 of the canonical JSON of the same object without ``hash``, and the
first line has ``prev_hash`` = 64 zeros. Canonical means sorted keys, no spaces, UTF-8, no NaN
or infinity. The line must be byte-for-byte that canonical text, so any change to a record
(even a space) fails verification, and so does deleting, inserting or reordering lines, since
every later ``prev_hash`` and ``seq`` stops matching.

What a chain cannot show on its own is that lines were cut off the end. That needs the head
hash recorded somewhere else, such as a pushed commit or tag (``verify_lines(expected_head=)``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from quant_research.forecast.errors import LedgerIntegrityError

SCHEMA_VERSION = 1
GENESIS = "0" * 64
Kind = Literal["forecast", "resolution"]
KINDS: tuple[Kind, ...] = ("forecast", "resolution")
_KEYS = {"body", "hash", "kind", "prev_hash", "schema_version", "seq"}


def canonical(obj: Any) -> str:
    """Canonical JSON text: sorted keys, no whitespace, UTF-8 characters kept, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)  # fmt: skip


def entry_hash(seq: int, prev_hash: str, kind: Kind, body: Mapping[str, Any]) -> str:
    """SHA-256 (hex) of the canonical form of one entry without its own hash."""
    unsigned = {"body": dict(body), "kind": kind, "prev_hash": prev_hash,
                "schema_version": SCHEMA_VERSION, "seq": seq}  # fmt: skip
    return hashlib.sha256(canonical(unsigned).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Entry:
    """One verified line of the ledger."""

    seq: int
    prev_hash: str
    kind: Kind
    body: dict[str, Any]
    hash: str

    @classmethod
    def make(cls, seq: int, prev_hash: str, kind: Kind, body: Mapping[str, Any]) -> Entry:
        """Build the next entry and compute its hash."""
        if kind not in KINDS:
            raise LedgerIntegrityError(f"unknown entry kind {kind!r}")
        return cls(seq, prev_hash, kind, dict(body), entry_hash(seq, prev_hash, kind, body))

    def to_line(self) -> str:
        """The canonical text of this entry, without the trailing newline."""
        return canonical({"body": self.body, "hash": self.hash, "kind": self.kind,
                          "prev_hash": self.prev_hash, "schema_version": SCHEMA_VERSION,
                          "seq": self.seq})  # fmt: skip


def _parse(line: str, lineno: int) -> Entry:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise LedgerIntegrityError(f"line {lineno}: not valid JSON ({exc.msg})") from exc
    if not isinstance(obj, dict) or set(obj) != _KEYS:
        raise LedgerIntegrityError(f"line {lineno}: expected exactly the keys {sorted(_KEYS)}")
    if obj["schema_version"] != SCHEMA_VERSION:
        raise LedgerIntegrityError(f"line {lineno}: unknown schema {obj['schema_version']!r}")
    if obj["kind"] not in KINDS or not isinstance(obj["body"], dict):
        raise LedgerIntegrityError(f"line {lineno}: bad kind or body")
    entry = Entry(obj["seq"], obj["prev_hash"], obj["kind"], obj["body"], obj["hash"])
    if entry.to_line() != line:
        raise LedgerIntegrityError(f"line {lineno}: not in canonical form (edited by hand?)")
    return entry


def verify_lines(lines: Iterable[str], expected_head: str | None = None) -> tuple[Entry, ...]:
    """Check a whole chain and return its entries, or raise ``LedgerIntegrityError``.

    ``lines`` are the file's lines without newlines. ``expected_head`` is the hash the last
    entry must have (for example the head recorded in a pushed commit); it catches lines cut
    off the end, which the chain alone cannot.
    """
    entries: list[Entry] = []
    prev = GENESIS
    for i, line in enumerate(lines):
        e = _parse(line, i + 1)
        if e.seq != i:
            raise LedgerIntegrityError(f"line {i + 1}: seq {e.seq}, expected {i} (moved or cut)")
        if e.prev_hash != prev:
            raise LedgerIntegrityError(f"line {i + 1}: prev_hash does not match line {i}")
        if entry_hash(e.seq, e.prev_hash, e.kind, e.body) != e.hash:
            raise LedgerIntegrityError(f"line {i + 1}: hash does not match its content")
        entries.append(e)
        prev = e.hash
    if expected_head is not None and prev != expected_head:
        raise LedgerIntegrityError(
            f"head is {prev[:12]}, expected {expected_head[:12]} (entries lost from the end?)"
        )
    return tuple(entries)


def split_lines(text: str) -> list[str]:
    """Lines of a ledger file. An unfinished last line (no newline) means a torn write."""
    if text == "":
        return []
    if not text.endswith("\n"):
        raise LedgerIntegrityError("the last line has no newline (an interrupted write?)")
    return text[:-1].split("\n")


def assert_append_only(old_text: str, new_text: str) -> None:
    """Raise unless ``new_text`` is ``old_text`` with whole, valid entries added at the end.

    Meant for review and CI: compare the ledger on a branch with the one on ``main``.
    """
    old = verify_lines(split_lines(old_text))
    new = verify_lines(split_lines(new_text))
    if len(new) < len(old):
        raise LedgerIntegrityError(f"{len(old) - len(new)} entries were removed")
    for a, b in zip(old, new, strict=False):
        if a.hash != b.hash:
            raise LedgerIntegrityError(f"entry {a.seq} was changed")
