"""Reader for the compiled plan (``psgs.plan/1``, integration design section 5.7).

The plan is plain JSON written by the psgs ``check compile`` command. This module reads it
without importing popstatgensim, keeping only what pathMgr needs: the symbols with their
``pathmgr`` bindings, the scenarios, and the claims with both sides as expression trees
(see :mod:`.exprtree`). Unknown extra keys are kept in ``raw`` and otherwise ignored, so
the format may grow without breaking this reader.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "psgs.plan/1"


class PlanError(ValueError):
    """A compiled plan that does not follow the format."""


@dataclass(frozen=True)
class PlanSymbol:
    """A document symbol: its id, LaTeX template, indices and per-tool bindings."""

    id: str
    tex: str = ""
    indices: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)
    on: dict = field(default_factory=dict)

    @property
    def pathmgr(self) -> dict | None:
        """The ``pathmgr`` binding (e.g. ``{"symbol": "V_A", "generation": "t"}``), or None."""
        return self.bindings.get("pathmgr")


SCENARIO_KINDS = ("simulation", "pedigree", "path_model")
#: the kinds evaluated exactly, which carry one ``spec`` and neither profiles nor replicates
EXACT_KINDS = ("pedigree", "path_model")


@dataclass(frozen=True)
class Scenario:
    """A named scenario of one of the three kinds of design section 4.5.

    ``simulation``: ``profiles`` (``{"toy": spec, "full": spec}``) and ``replicates``.
    ``pedigree`` (a hand-built pedigree, ``psgs.pedigree/1``) and ``path_model`` (a path model,
    ``pathmgr.path_model/1``, built by :mod:`.path_model`): one ``spec`` and no profiles or
    replicates. pathMgr evaluates only ``path_model`` scenarios, and reads ``pedigree`` ones
    when a path model names one as its pedigree. ``raw`` is the container as written.
    """

    name: str
    kind: str | None
    spec: dict | None = None
    profiles: dict = field(default_factory=dict)
    replicates: int | None = None
    description: str = ""
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def exact(self) -> bool:
        return self.kind in EXACT_KINDS

    def spec_for(self, profile: str | None = None) -> dict:
        """The spec for ``profile``; an exact kind has one spec, whatever the profile."""
        if self.exact:
            return self.spec
        if profile is None or profile not in self.profiles:
            raise KeyError(f"scenario {self.name!r} has no profile {profile!r}")
        return self.profiles[profile]


@dataclass(frozen=True)
class Claim:
    """A claim item. ``lhs`` and ``rhs`` are expression trees (JSON dicts)."""

    label: str
    relation: str
    lhs: dict
    rhs: dict
    position: int | None = None
    section: str | None = None
    quote: str | None = None
    for_: dict = field(default_factory=dict)
    scenarios: tuple = ()
    in_force: tuple = ()
    rests_on: tuple = ()
    methods: tuple = ()
    tolerance: dict = field(default_factory=dict)
    scope_as_of: Any = None
    claim_kind: str | None = None      # quantitative | qualitative
    options: dict = field(default_factory=dict)   # opaque: aggregate, mode, ...
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    def in_force_ids(self, status: str = "active") -> list[str]:
        """Ids of the assumptions in force with the given status (active | todo | skip).

        The compile step computes this; pathMgr never recomputes scope.
        """
        return [a["id"] for a in self.in_force if a.get("status") == status]

    @property
    def symbolic(self) -> bool:
        return "symbolic" in self.methods


@dataclass(frozen=True)
class Plan:
    document: dict
    conventions: dict
    symbols: dict          # id -> PlanSymbol
    scenarios: dict        # name -> Scenario
    items: tuple           # every item, in document order, as raw dicts
    claims: tuple          # Claim objects, in document order
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    def structural(self, assumption: str, scenario: str) -> str:
        """The compile step's structural verdict of an assumption in a scenario (design 5.7).

        One of ``holds``, ``violated``, ``by_construction``, ``assumed`` or ``not_evaluated``;
        a missing entry is ``not_evaluated``, as the design says a reader must treat it.
        """
        for item in self.items:
            if item.get("kind") == "assumption" and item.get("label") == assumption:
                entry = (item.get("structural") or {}).get(scenario) or {}
                return entry.get("verdict", "not_evaluated")
        raise KeyError(assumption)

    def symbolic_claims(self) -> list[Claim]:
        """The claims that list ``symbolic`` among their methods."""
        return [c for c in self.claims if c.symbolic]

    def claim(self, label: str) -> Claim:
        for c in self.claims:
            if c.label == label:
                return c
        raise KeyError(label)


def _need(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise PlanError(f"{where}: missing required key {key!r}")
    return d[key]


def _parse_claim(item: dict) -> Claim:
    label = item.get("label") or item.get("id") or item.get("quote", "?")
    where = f"claim {label!r}"
    return Claim(
        label=label,
        relation=_need(item, "relation", where),
        lhs=_need(item, "lhs", where),
        rhs=_need(item, "rhs", where),
        position=item.get("position"),
        section=item.get("section"),
        quote=item.get("quote"),
        for_=dict(item.get("for") or {}),
        scenarios=tuple(item.get("scenarios") or ()),
        in_force=tuple(item.get("in_force") or ()),
        rests_on=tuple(item.get("rests_on") or ()),
        methods=tuple(item.get("methods") or ()),
        tolerance=dict(item.get("tolerance") or {}),
        scope_as_of=item.get("scope_as_of"),
        claim_kind=item.get("claim_kind"),
        options=dict(item.get("options") or {}),
        raw=item,
    )


def _parse_scenario(name: str, v: dict) -> Scenario:
    kind = v.get("kind", "simulation")
    if kind not in SCENARIO_KINDS:
        raise PlanError(f"scenario {name!r}: kind {kind!r} is not one of {SCENARIO_KINDS}")
    spec = v.get("spec")
    if kind in EXACT_KINDS and not isinstance(spec, dict):
        raise PlanError(f"scenario {name!r} of kind {kind!r} needs a 'spec' object")
    return Scenario(
        name=name, kind=kind, spec=dict(spec) if isinstance(spec, dict) else None,
        profiles=dict(v.get("profiles") or {}), replicates=v.get("replicates"),
        description=v.get("description", ""), raw=v,
    )


def plan_from_dict(d: dict) -> Plan:
    if d.get("schema") != SCHEMA:
        raise PlanError(f"expected schema {SCHEMA!r}, got {d.get('schema')!r}")
    symbols = {}
    for s in d.get("symbols") or ():
        sym = PlanSymbol(
            id=_need(s, "id", "symbol"), tex=s.get("tex", ""),
            indices=dict(s.get("indices") or {}), bindings=dict(s.get("bindings") or {}),
            on=dict(s.get("on") or {}),
        )
        if sym.id in symbols:
            raise PlanError(f"duplicate symbol id {sym.id!r}")
        symbols[sym.id] = sym
    scenarios = {n: _parse_scenario(n, v) for n, v in (d.get("scenarios") or {}).items()}
    items = tuple(d.get("items") or ())
    claims = tuple(_parse_claim(i) for i in items if i.get("kind") == "claim")
    labels = [c.label for c in claims]
    if len(set(labels)) != len(labels):
        raise PlanError("duplicate claim labels")
    return Plan(
        document=dict(d.get("document") or {}), conventions=dict(d.get("conventions") or {}),
        symbols=symbols, scenarios=scenarios, items=items, claims=claims, raw=d,
    )


def load_plan(path: str | Path) -> Plan:
    """Read a compiled plan JSON file."""
    with open(path, encoding="utf-8") as fh:
        return plan_from_dict(json.load(fh))
