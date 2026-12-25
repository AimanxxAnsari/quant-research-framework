"""Pillar 12: an append-only forecast ledger and proper scoring rules.

- ``records``: what a forecast and a resolution look like, validated on construction.
- ``chain``: canonical JSON lines in a SHA-256 hash chain; verification fails on any edit.
- ``ledger``: append-only file with the ledger rules (unique ids, sealed holdouts, no look-ahead).
- ``resolve``: settle a forecast on the first-published value, with the snapshot hash.

See docs/design/forecast-ledger.md, ADR-0070 and ADR-0071.
"""
