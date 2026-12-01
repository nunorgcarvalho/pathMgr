"""The shared check-result record, written by pathMgr as ``method: symbolic``.

This is pathMgr's own writer for the ``psgs.check_result/1`` JSON record (integration design
section 4.6). It imports nothing from popstatgensim: the two tools meet only through the JSON.
Records are plain dicts on the wire; :class:`CheckResult` is a thin typed wrapper that
validates the closed vocabularies and drops unset optional fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA = "psgs.check_result/1"
MEASUREMENT_ERROR_SCHEMA = "psgs.measurement_error/1"

VERDICTS = frozenset(
    {"holds", "violated", "inconclusive", "by_construction", "not_applicable",
     "not_run", "error"}
)
METHODS = frozenset({"spec", "simulation", "pedigree", "self", "symbolic"})
CHECKS = frozenset({"structural", "derived", "sensitivity"})

# Optional fields: written only when set, in this order after the required ones.
_OPTIONAL = (
    "scenario", "profile", "flags", "diagnosis", "instance", "reason", "lhs", "rhs", "deviation",
    "se", "z", "tolerance", "band", "confidence_z", "replicates", "replicates_needed",
    "error_scale", "because", "sweep", "in_force", "rests_on",
    "table", "figure", "messages", "provenance",
)


class RecordError(ValueError):
    """A result record that violates the shared format."""


@dataclass
class CheckResult:
    """One result record. ``subject`` is ``{"type": "claim", "id": "eq:rhog-t"}``.

    ``reason`` is required for ``not_applicable`` (the design says "with a reason"; the
    example record has no such field, so it is carried as ``reason``).
    ``tolerance`` is the rule applied (``{"abs": a}``, ``{"rel": r}`` or ``{"rel": r, "of": e}``);
    ``band`` is the half-width it came to (a number, or a list over the rows of ``table``).
    ``because`` (a structural result's reasons), ``error_scale``, ``replicates_needed`` and
    ``sweep`` are carried for the shared shape; the symbolic method leaves them unset.
    ``instance`` is the values of the claim's index letters at which the model evaluated it
    (``{"t": [0], "k": [1, 2]}``, design section 7).
    ``lhs``, ``rhs`` and ``deviation`` may be numbers or, for symbolic results, strings of
    the exact expression (the difference attached to a ``violated`` verdict).
    """

    subject: dict
    verdict: str
    check: str = "derived"
    method: str = "symbolic"
    scenario: str | None = None
    profile: str | None = None
    flags: list = field(default_factory=list)
    diagnosis: str | None = None
    instance: dict | None = None
    reason: str | None = None
    lhs: Any = None
    rhs: Any = None
    deviation: Any = None
    se: float | None = None
    z: float | None = None
    tolerance: dict | None = None
    band: Any = None
    confidence_z: float | None = None
    replicates: int | None = None
    replicates_needed: int | None = None
    error_scale: float | None = None
    because: list = field(default_factory=list)
    sweep: dict | None = None
    in_force: list = field(default_factory=list)
    rests_on: dict = field(default_factory=dict)
    table: list = field(default_factory=list)
    figure: dict | None = None
    messages: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.verdict not in VERDICTS:
            raise RecordError(f"unknown verdict {self.verdict!r}; expected one of {sorted(VERDICTS)}")
        if self.method not in METHODS:
            raise RecordError(f"unknown method {self.method!r}; expected one of {sorted(METHODS)}")
        if self.check not in CHECKS:
            raise RecordError(f"unknown check {self.check!r}; expected one of {sorted(CHECKS)}")
        if not isinstance(self.subject, dict) or not {"type", "id"} <= set(self.subject):
            raise RecordError("subject must be a dict with 'type' and 'id'")
        if self.verdict == "not_applicable" and not self.reason:
            raise RecordError("a not_applicable record needs a reason")

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "schema": SCHEMA,
            "subject": dict(self.subject),
            "check": self.check,
            "method": self.method,
        }
        for key in _OPTIONAL[:2]:
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        d["verdict"] = self.verdict
        for key in _OPTIONAL[2:]:
            v = getattr(self, key)
            if v is None or v == [] or v == {}:
                continue
            d[key] = v
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CheckResult":
        if d.get("schema") != SCHEMA:
            raise RecordError(f"expected schema {SCHEMA!r}, got {d.get('schema')!r}")
        known = {k: d[k] for k in ("subject", "verdict", "check", "method", *_OPTIONAL) if k in d}
        return cls(**known)


def claim_subject(claim_id: str) -> dict:
    """The ``subject`` of a record about a claim."""
    return {"type": "claim", "id": claim_id}


def measurement_error(study: str, id: str | None, error: str) -> dict:
    """An error line (``psgs.measurement_error/1``): a request that could not be served."""
    return {"schema": MEASUREMENT_ERROR_SCHEMA, "study": study, "id": id, "error": error}


def dumps(result: CheckResult | dict) -> str:
    """One record as a single JSON line (no trailing newline)."""
    d = result.to_dict() if isinstance(result, CheckResult) else CheckResult.from_dict(result).to_dict()
    return json.dumps(d, sort_keys=False, allow_nan=False)


def write_results(results: Iterable[CheckResult | dict], path: str | Path) -> int:
    """Write records as JSON lines (``results.jsonl``); returns the number written."""
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(dumps(r) + "\n")
            n += 1
    return n


def read_results(path: str | Path) -> Iterator[CheckResult]:
    """Read a JSON-lines file of records back, validating each."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("schema") == MEASUREMENT_ERROR_SCHEMA:  # an error line, not a result
                continue
            yield CheckResult.from_dict(d)
