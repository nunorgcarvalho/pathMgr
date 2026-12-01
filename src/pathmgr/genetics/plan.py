"""Reader for the compiled plan (``psgs.plan/1``, integration design section 5.7).

The symbol table has one entry per id; an older plan has one entry per template, and entries of
one id are merged (a reader fails only when their bindings differ).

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
    tex: Any = ""     # a LaTeX template, or the list of the id's templates (design 5.7)
    indices: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)
    on: dict = field(default_factory=dict)

    @property
    def pathmgr(self) -> dict | None:
        """The ``pathmgr`` binding (e.g. ``{"symbol": "V_A", "generation": "t"}``), or None."""
        return self.bindings.get("pathmgr")


@dataclass(frozen=True)
class GenerationRef:
    """How a ``{"symbol": ..., "generation": ...}`` binding names a generation (design section 7).

    ``kind`` is ``"time"`` (a number: that generation in document time, ``value`` an int),
    ``"letter"`` (a string: one of the symbol's index letters, ``value`` the letter) or ``"eq"``
    (equilibrium).
    """

    kind: str
    value: Any = None


def generation_ref(binding: dict | None) -> GenerationRef | None:
    """The generation a ``symbol`` binding refers to, or None when it names none."""
    if not binding or binding.get("generation") is None:
        return None
    g = binding["generation"]
    if isinstance(g, bool):
        raise PlanError(f"binding {binding!r}: generation must be a number or a string")
    if isinstance(g, float) and g == int(g):
        g = int(g)
    if isinstance(g, int):
        return GenerationRef("time", g)
    if isinstance(g, str):
        return GenerationRef("eq") if g == "eq" else GenerationRef("letter", g)
    raise PlanError(f"binding {binding!r}: generation must be a number or a string")


def _as_list(tex: Any) -> list:
    if isinstance(tex, (list, tuple)):
        return list(tex)
    return [tex] if tex not in (None, "") else []


def _merge_symbol(a: "PlanSymbol", b: "PlanSymbol") -> "PlanSymbol":
    """Merge two entries of one id (an older plan has one entry per template).

    The id's templates are collected; the index types are united (a letter must keep its type);
    the bindings must be equal, else the plan is inconsistent about the symbol.
    """
    if a.bindings != b.bindings:
        raise PlanError(
            f"duplicate symbol id {a.id!r} with different bindings: {a.bindings!r} and {b.bindings!r}"
        )
    indices = dict(a.indices)
    for letter, kind in b.indices.items():
        if indices.setdefault(letter, kind) != kind:
            raise PlanError(
                f"symbol {a.id!r}: index letter {letter!r} is {indices[letter]!r} in one entry "
                f"and {kind!r} in another"
            )
    tex = list(dict.fromkeys([*_as_list(a.tex), *_as_list(b.tex)]))
    return PlanSymbol(id=a.id, tex=tex[0] if len(tex) == 1 else tex, indices=indices,
                      bindings=dict(a.bindings), on=dict(a.on or b.on))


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

    @property
    def status(self) -> str:
        """``active``, or ``todo`` / ``skip`` for a claim the translation has not made checkable."""
        return str(self.raw.get("status") or "active")

    @property
    def active(self) -> bool:
        return self.status not in ("todo", "skip")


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
        """The active claims that list ``symbolic`` among their methods (``todo`` and ``skip``
        claims are not evaluated by any tool)."""
        return [c for c in self.claims if c.symbolic and c.active]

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
        symbols[sym.id] = _merge_symbol(symbols[sym.id], sym) if sym.id in symbols else sym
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
