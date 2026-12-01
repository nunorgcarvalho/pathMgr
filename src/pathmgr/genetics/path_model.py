"""Build a pathMgr model from a ``path_model`` scenario spec (``pathmgr.path_model/1``).

The compiled plan (integration design sections 4.5, 5.7 and 7) carries scenarios of kind
``path_model``: a small, exact statement of *which* of pathMgr's existing models a claim is to be
checked on. This module reads such a spec and returns the right existing model: the g-level
pedigree model, unrolled from a random-mating base (:func:`~pathmgr.genetics.pedigree.g_level_model`)
or at equilibrium (:func:`~pathmgr.genetics.relatives.equilibrium_g_level_model`), the allele-level
motif (:func:`~pathmgr.genetics.alleles.allele_motif`), or a model written in pathMgr's text
format. It builds nothing new: the models are the ones the writeup's checks already use, and this
module only chooses and parameterizes them. Nothing here imports popstatgensim; the two tools meet
only through the JSON.

The spec
--------
``family``
    ``g_level`` (``y = g + e`` on every individual of a pedigree), ``allele_motif`` (two founders
    assorting on ``y``, their alleles, and children) or ``text``.
``stage``
    ``unrolled`` (from a random-mating base) or ``equilibrium``; required for ``g_level``. An
    ``allele_motif`` is always unrolled. Omitted for ``text``.
``pedigree``
    ``g_level`` only: ``{"relation": name}``, pathMgr's canonical pedigree for a psgs relation name
    (:mod:`.relation_pedigrees`), or ``{"scenario": name}``, a ``pedigree`` scenario of the plan
    (``psgs.pedigree/1``: ``individuals`` with ``id``, ``generation``, optional ``mother`` and
    ``father``, and optional ``matings``).
``individuals``
    The document's individual letters, mapped to pedigree keys or to another letter (an alias).
    With a relation, ``i`` and ``j`` default to the relation's two members in the registry's role
    order; an allele motif has fixed individuals ``m``, ``p`` (founders) and ``o`` (``o1``, ``o2``,
    ... with several children).
``generations_before``
    Unrolled ``g_level`` only: assortatively mated generations above the pedigree's founders.
    0 means the founders are the random-mating base, the document's ``t = 0`` mates.
``mating``
    ``{"copath": null}`` (or null) is random mating; otherwise the co-path
    ``{"on": "y", "correlation": "rho_y", "hold": "rho_y"}``.
``parameters``, ``basis``
    Numbers for ``V_A0`` (``V_A`` at equilibrium), ``V_E``, ``rho_y`` (and ``beta_1``, ``beta_2``,
    ... for a motif, whose sites count from 1), used for ``approx`` claims and for depths beyond
    what is tractable symbolically; and the symbols in which the difference of two sides is
    simplified.
``index_sets``, ``nodes``
    ``text`` only: what the model contains (``{"origin": ["m", "p"], "site": [1]}``) and, per node
    family, the name pattern of its nodes (``{"x_allele": "z{origin}_{individual}"}``).
``alleles``
    ``unstandardized`` (the default, the document's scale: centered alleles of variance
    ``p_k q_k``) or ``standardized``. A motif is built on the scale asked for; a text model says
    which scale its alleles are on.

What this module decides, and what it leaves
--------------------------------------------
A malformed spec raises :class:`PathModelError`. A well-formed spec pathMgr cannot build (a
sampled relation, an unsupported assortment variable, a pedigree with overlapping generations)
raises :class:`CannotBuild`, a subclass of :class:`~pathmgr.genetics.exprtree.Unsupported`, whose
message is the ``not_applicable`` reason a verdict record carries.

Choices worth knowing about:

- **Generations before.** Instead of building ancestral generations, the pedigree's generation
  numbers are shifted up by ``generations_before``. Founders carry ``V_A`` of their own
  generation (``V_A_t``), which is exactly what an ancestral generation would have given them:
  the pedigree's founders have no common ancestry in either construction, and their covariance
  comes from the one co-path of their mating.
- **Random mating** builds the unrolled model with no co-paths and ``rho_y = 0``: ``V_A`` is the
  base value at every generation, so a random-mating model at ``stage: equilibrium`` is the same
  model.
- **Marrying-in founders** belong to the generation they join, as in ``g_level_model``.
- **Depth.** With ``parameters`` given and more than :data:`SYMBOLIC_DEPTH_LIMIT` generations, an
  unrolled model is built with numeric coefficients (``AMParameters(values=...)``), because the
  symbolic engine does not scale past about six generations (``docs/scale_pedigree.md``). At or
  below the limit the model stays symbolic and :meth:`PathModel.numeric` substitutes the values.

Evaluating a claim
------------------
:meth:`PathModel.convert` converts an expression tree with this model's own symbols and nodes.
A symbol's ``pathmgr`` binding is ``{"node": family}``, ``{"symbol": name[, "generation": g]}``
(``g`` a number: document time; a string: one of the symbol's index letters; ``"eq"``) or
``{"define": {"tree": ..., "source": ...}}`` (a definition for this tool only, substituted into the
tree before it is read, as psgs's ``Plan.substitute_for`` does; see :func:`substitute_definitions`).
The adapter owns the map from a node family and the symbol's indices to node names
(:meth:`PathModel.node_expr`):

==================  =======================  ==========================  ========================
family              ``g_level`` model        ``allele_motif``            ``text`` model
==================  =======================  ==========================  ========================
``y``, ``g``, ``e`` ``y_<i>`` ...            ``y_<i>`` ...               ``nodes`` pattern
``g_perp``          ``s_<i>`` (not founders) ``sum_k beta_k x_perp_k``    ``nodes`` pattern
``x_allele``        none                     ``z_<mat|pat>_<i>_<k-1>``   ``nodes`` pattern
``x_perp_allele``   none                     ``s_<mat|pat>_<i>_<k-1>``   ``nodes`` pattern
``x``               none                     ``z_mat + z_pat``           sum of ``x_allele``
``x_perp``          none                     ``s_mat + s_pat``           sum of ``x_perp_allele``
``x_founder``       none                     none                        ``nodes`` pattern
``x_perp_founder``  none                     none                        ``nodes`` pattern
==================  =======================  ==========================  ========================

``<i>`` is the pedigree key (or motif individual) the symbol's individual index names through the
spec's ``individuals``, an alias, or an accessor ``m(i)``, ``p(i)`` resolved on the model's pedigree;
sites count from 1 as in the document; origins are ``m`` and ``p``. A node with no individual is
read at the individual the scenario maps ``i`` to (the second argument of a statistic over pairs at
``j``), and only a statistic whose ``pairs`` relation is the model's is read at all.
A node leaf is meaningful inside a moment statistic: ``cov``, ``var`` and ``corr`` of linear
combinations of nodes become ``engine.cov``; any other statistic is outside second moments and
raises ``Unsupported``. Outside a statistic it is a value, and a claim between values (an identity
such as ``eq:g-transmit``) is read with ``values=True`` and judged by :meth:`PathModel.value_variance`.
A node indexed by a generation (``x_perp^(t+1)``) must be an individual of that generation, or the
instance is outside the model. A statistic with ``by=site`` is read once per site of the model,
with the site filling every symbol whose site index the tree leaves out.

What the model contains
-----------------------
:meth:`PathModel.model_generations`, :meth:`~PathModel.model_sites` and
:meth:`~PathModel.model_origins` are the index values the model has. An unrolled ``g_level`` model
has its pedigree's founders at document time ``generations_before`` and each later generation one
more; an allele motif its founders at 0 and children at 1, sites ``1..n_variants`` and origins
``m``, ``p``; an equilibrium model only ``"eq"``; a text model what its spec declares in
``index_sets`` (``origin``, ``site``, ``generation``), with ``nodes`` giving, per family, a name
pattern in ``{individual}``, ``{origin}`` and ``{site}``. A value the model lacks raises
:class:`~pathmgr.genetics.exprtree.OutsideModel`, which the caller treats as a skipped instance.

Scale of alleles
----------------
The document's alleles are centered with variance ``p_k q_k`` (design section 7). A motif built
from a spec is on that scale unless the spec asks for ``"alleles": "standardized"``, and its
symbols include ``p_k``, ``q_k`` (sites from 1; ``q_k`` is ``1 - p_k`` when two sides are compared)
and, per generation, ``D_nongametic_k_l`` and ``D_gametic_k_l`` (the document's ``D_{k/l}`` and
``D_{kl}``), read off the model at that generation's individuals (:meth:`PathModel.symbol`). On a
standardized model (a motif that asks for it, or a text model whose spec says so) the variance
or covariance of alleles (the families in :data:`ALLELE_FAMILIES`) is ``not_applicable``, with
that reason, never evaluated with ``2 p_k q_k`` read as 1; a correlation of alleles is scale-free
and is read.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Any, Mapping

import sympy as sp

from ..core.model import Model
from ..core.ram import RAMEngine
from ..core.text import from_text
from .alleles import AlleleMotif, allele_motif
from .exprtree import ExprError, OutsideModel, Unsupported, substitute_index, to_sympy
from .plan import generation_ref
from .pedigree import AMParameters, Pedigree, UnrolledModel, g_level_model
from .relation_pedigrees import relation_pedigree
from .relatives import EquilibriumModel, EquilibriumParameters, equilibrium_g_level_model

__all__ = [
    "SCHEMA",
    "SYMBOLIC_DEPTH_LIMIT",
    "CannotBuild",
    "PathModel",
    "PathModelError",
    "build_path_model",
    "pedigree_from_spec",
]

SCHEMA = "pathmgr.path_model/1"
PEDIGREE_SCHEMA = "psgs.pedigree/1"
FAMILIES = ("g_level", "allele_motif", "text")
STAGES = ("unrolled", "equilibrium")
#: Generations (including ``generations_before``) up to which an unrolled model stays symbolic
#: when numeric ``parameters`` are also given. See ``docs/scale_pedigree.md``.
SYMBOLIC_DEPTH_LIMIT = 6

_NODE = "node::"

#: the families of nodes a ``{"node": family}`` binding names (design section 7), by the
#: document's symbols: ``y``, ``g``, ``e`` and ``g_perp`` (the segregation residual of the
#: genetic value) of an individual; ``x_allele`` and ``x_perp_allele`` (an allele and its
#: segregation residual) of an individual, site and origin; ``x`` and ``x_perp``, the genotype and
#: its residual, which are the sums of the two allele nodes; ``x_founder`` and ``x_perp_founder``
#: (the document's founder allele and its residual, whose correlations are IBD probabilities),
#: which only a text model that declares them has
NODE_FAMILIES = ("y", "g", "e", "g_perp", "x", "x_allele", "x_perp", "x_perp_allele",
                 "x_founder", "x_perp_founder")
#: the families that are values of alleles, and so depend on the scale of the model's alleles
ALLELE_FAMILIES = ("x", "x_allele", "x_perp", "x_perp_allele", "x_founder", "x_perp_founder")
#: allele families a text model may declare a pattern for, by origin: the genotype-level family
#: each sums into (``x``, ``x_perp``)
_ALLELE_PARTS = {"x": "x_allele", "x_perp": "x_perp_allele"}
_FAMILY_ALIASES = {"z": "x_allele"}   # the node prefix of an allele, accepted as a family name
_NO_FOUNDER_ALLELES = (
    "node family {fam!r} (the document's founder alleles, whose correlations are IBD "
    "probabilities) is not in {kind}; only a text model that declares a pattern for it has them"
)
#: the symbols whose value differs from one generation of an unrolled model to the next
_PER_GENERATION = ("V_A", "V_P", "V_Y", "rho_g", "mu", "h2")
_ACCESSOR = re.compile(r"^([A-Za-z]+)\((.+)\)$")
_PARENT_OF = {"m": "maternal", "mother": "maternal", "p": "paternal", "father": "paternal"}
#: relations that are one model: pathMgr has no sex, and half-siblings share one parent
_RELATION_GROUPS = (
    frozenset({"parent_offspring", "mother_offspring", "father_offspring"}),
    frozenset({"half_siblings", "maternal_half_siblings", "paternal_half_siblings"}),
)


class PathModelError(ValueError):
    """A path-model spec that does not follow ``pathmgr.path_model/1``."""


class CannotBuild(Unsupported):
    """A well-formed spec pathMgr cannot build; the message is the ``not_applicable`` reason."""


# ======================================================================================
# the pedigree of a psgs.pedigree/1 scenario
# ======================================================================================
def pedigree_from_spec(spec: Mapping) -> Pedigree:
    """A :class:`Pedigree` from a ``psgs.pedigree/1`` spec.

    Generations are shifted so the oldest is 0. Raises :class:`PathModelError` for a malformed
    spec and :class:`CannotBuild` for one pathMgr's model cannot represent: an individual with
    exactly one known parent, a parent not exactly one generation above its child, a mating
    between generations, or a mating loop.
    """
    if spec.get("schema") != PEDIGREE_SCHEMA:
        raise PathModelError(f"expected pedigree schema {PEDIGREE_SCHEMA!r}, got {spec.get('schema')!r}")
    rows = list(spec.get("individuals") or ())
    if not rows:
        raise PathModelError("a pedigree needs at least one individual")
    by_id: dict[str, dict] = {}
    for row in rows:
        if "id" not in row or "generation" not in row:
            raise PathModelError(f"pedigree individual needs 'id' and 'generation': {row!r}")
        key = str(row["id"])
        if key in by_id:
            raise PathModelError(f"duplicate individual id {key!r}")
        by_id[key] = row
    base = min(int(r["generation"]) for r in rows)
    pedigree = Pedigree()
    for key, row in by_id.items():
        mother, father = row.get("mother"), row.get("father")
        if (mother is None) != (father is None):
            raise CannotBuild(
                f"individual {key!r} has exactly one known parent; pathMgr's transmission model "
                "needs both parents or neither"
            )
        for parent in (mother, father):
            if parent is None:
                continue
            if str(parent) not in by_id:
                raise PathModelError(f"individual {key!r} names unknown parent {parent!r}")
            if int(by_id[str(parent)]["generation"]) != int(row["generation"]) - 1:
                raise CannotBuild(
                    f"individual {key!r} and its parent {parent!r} are not in adjacent generations; "
                    "pathMgr's unroll has discrete generations"
                )
        pedigree.add(key, int(row["generation"]) - base,
                     None if mother is None else str(mother), None if father is None else str(father))
    pairs: list[tuple[str, str]] = []
    for key, row in by_id.items():
        if row.get("mother") is not None:
            pair = (str(row["mother"]), str(row["father"]))
            if pair not in pairs:
                pairs.append(pair)
    for pair in spec.get("matings") or ():
        a, b = (str(x) for x in pair)
        for who in (a, b):
            if who not in by_id:
                raise PathModelError(f"mating names unknown individual {who!r}")
        if (a, b) not in pairs and (b, a) not in pairs:
            pairs.append((a, b))
    for a, b in pairs:
        try:
            pedigree.mate(a, b)
        except ValueError as err:
            raise CannotBuild(f"mating {a!r} x {b!r}: {err}") from err
    if pedigree.has_mating_loop():
        raise CannotBuild(
            "the pedigree's mating graph has a loop; the closed forms and the co-path engine "
            "assume No-mating-loops"
        )
    return pedigree


def _shifted(pedigree: Pedigree, by: int) -> Pedigree:
    """The same pedigree with every generation number raised by ``by``."""
    if by == 0:
        return pedigree
    out = Pedigree()
    for key, person in pedigree.individuals.items():
        out.add(key, person.generation + by, person.maternal, person.paternal, person.role)
    for couple in pedigree.couples:
        out.mate(couple.maternal, couple.paternal)
    return out


def _without_couples(pedigree: Pedigree) -> Pedigree:
    out = Pedigree()
    for key, person in pedigree.individuals.items():
        out.add(key, person.generation, person.maternal, person.paternal, person.role)
    return out


# ======================================================================================
# spec validation
# ======================================================================================
def _validate(spec: Mapping) -> dict:
    """Check the spec's shape and fill the defaults; returns a normalized copy."""
    if not isinstance(spec, Mapping):
        raise PathModelError("a path-model spec must be an object")
    if spec.get("schema") != SCHEMA:
        raise PathModelError(f"expected schema {SCHEMA!r}, got {spec.get('schema')!r}")
    family = spec.get("family")
    if family not in FAMILIES:
        raise PathModelError(f"family must be one of {FAMILIES}, got {family!r}")
    out: dict[str, Any] = dict(spec)
    stage = spec.get("stage")
    gb = spec.get("generations_before") or 0
    if not isinstance(gb, int) or isinstance(gb, bool) or gb < 0:
        raise PathModelError(f"generations_before must be a non-negative integer, got {gb!r}")
    out["generations_before"] = gb

    mating = spec.get("mating")
    copath = None if mating is None else mating.get("copath")
    if copath is not None:
        if not isinstance(copath, Mapping) or "on" not in copath:
            raise PathModelError("mating.copath needs 'on' (the variable matched on)")
        hold = copath.get("hold", "rho_y")
        if hold not in ("rho_y", "mu"):
            raise PathModelError(f"mating.copath.hold must be 'rho_y' or 'mu', got {hold!r}")
        copath = {"on": copath["on"], "correlation": copath.get("correlation") or "rho_y", "hold": hold}
    out["mating"] = {"copath": copath}

    if family == "g_level":
        if stage not in STAGES:
            raise PathModelError(f"a g_level spec needs stage in {STAGES}, got {stage!r}")
        ped = spec.get("pedigree")
        if not isinstance(ped, Mapping) or len(ped) != 1 or next(iter(ped)) not in ("relation", "scenario"):
            raise PathModelError("pedigree must be exactly one of {'relation': name} or {'scenario': name}")
        if stage == "equilibrium" and gb:
            raise PathModelError("generations_before applies to the unrolled stage only")
    elif family == "allele_motif":
        if spec.get("pedigree") is not None:
            raise PathModelError("pedigree applies to family g_level only")
        if stage not in (None, "unrolled", "equilibrium"):
            raise PathModelError(f"unknown stage {stage!r}")
        if gb:
            raise PathModelError("generations_before applies to unrolled g_level only")
        for key, default in (("n_variants", 2), ("n_children", 1)):
            n = spec.get(key, default)
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                raise PathModelError(f"{key} must be a positive integer, got {n!r}")
            out[key] = n
    else:
        if not isinstance(spec.get("text"), str) or not spec["text"].strip():
            raise PathModelError("family text needs the model source in 'text'")
        if gb:
            raise PathModelError("generations_before applies to unrolled g_level only")
    scale = spec.get("alleles")
    if scale not in (None, "standardized", "unstandardized"):
        raise PathModelError(f"alleles must be 'standardized' or 'unstandardized', got {scale!r}")
    if family == "text":
        out["index_sets"], out["nodes"] = _declarations(spec)
    elif spec.get("index_sets") is not None or spec.get("nodes") is not None:
        raise PathModelError("index_sets and nodes apply to family text only")
    params = spec.get("parameters")
    if params is not None:
        if not isinstance(params, Mapping):
            raise PathModelError("parameters must be null or an object of numbers")
        for k, v in params.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise PathModelError(f"parameter {k!r} must be a number, got {v!r}")
    return out


def _declarations(spec: Mapping) -> tuple[dict, dict]:
    """A text model's declared ``index_sets`` and node-name patterns, validated."""
    sets = spec.get("index_sets") or {}
    nodes = spec.get("nodes") or {}
    if not isinstance(sets, Mapping) or not isinstance(nodes, Mapping):
        raise PathModelError("index_sets and nodes must be objects")
    for kind, values in sets.items():
        if kind not in ("origin", "site", "generation") or not isinstance(values, (list, tuple)):
            raise PathModelError(
                f"index_sets.{kind}: expected a list under origin, site or generation"
            )
    for family, pattern in nodes.items():
        if _FAMILY_ALIASES.get(family, family) not in NODE_FAMILIES or not isinstance(pattern, str):
            raise PathModelError(f"nodes.{family}: a family of {NODE_FAMILIES} with a name pattern")
    return {k: list(v) for k, v in sets.items()}, {_FAMILY_ALIASES.get(k, k): v for k, v in nodes.items()}


def _rational(x: int | float) -> sp.Rational:
    return sp.Rational(repr(x)) if isinstance(x, float) else sp.Rational(x)


# ======================================================================================
# the built model
# ======================================================================================
@dataclass
class PathModel:
    """A built path model with the names and callbacks needed to evaluate claims on it."""

    spec: dict
    family: str
    stage: str | None
    model: Model
    #: ``UnrolledModel`` | ``EquilibriumModel`` | ``AlleleMotif`` | ``None`` (text)
    built: Any
    pedigree: Pedigree | None
    #: document letter -> pedigree key (or motif individual), as given and defaulted
    individuals: dict[str, str]
    parameters: dict[str, sp.Expr] = field(default_factory=dict)
    numeric_build: bool = False
    random_mating: bool = False
    relation: str | None = None
    #: ``"standardized"`` when the model's alleles have variance 1/2 (the motif's), else None
    allele_scale: str | None = None
    #: a text model's declared ``index_sets`` and node-name patterns per family
    declared_sets: dict[str, list] = field(default_factory=dict)
    node_patterns: dict[str, str] = field(default_factory=dict)
    #: the symbol name of the correlation between mates (``mating.copath.correlation``)
    correlation: str = "rho_y"
    basis: tuple[str, ...] = ()
    _engine: RAMEngine | None = field(default=None, repr=False, compare=False)
    _off_scale: set = field(default_factory=set, repr=False, compare=False)
    _dates: list = field(default_factory=list, repr=False, compare=False)
    last_date: int | None = field(default=None, repr=False, compare=False)

    @property
    def stationary(self) -> bool:
        """True when no quantity depends on the generation (equilibrium, or random mating)."""
        return isinstance(self.built, EquilibriumModel) or self.random_mating

    # -- engine -------------------------------------------------------------------------
    @property
    def engine(self) -> RAMEngine:
        if self._engine is None:
            self._engine = RAMEngine(self.model)
        return self._engine

    def cov(self, x: str, y: str, **kwargs) -> sp.Expr:
        return self.engine.cov(x, y, **kwargs)

    def var(self, x: str, **kwargs) -> sp.Expr:
        return self.engine.var(x, **kwargs)

    # -- individuals and nodes ------------------------------------------------------------
    def _keys(self) -> tuple[str, ...]:
        if self.pedigree is not None:
            return tuple(self.pedigree.individuals)
        if isinstance(self.built, AlleleMotif):
            return self.built.individuals
        return ()

    def resolve_individual(self, letter: Any) -> str:
        """The pedigree key (or motif individual) a document letter or accessor names.

        A letter is looked up in ``individuals`` (following aliases) and then among the model's
        own keys. An accessor ``m(i)`` or ``p(i)`` (also ``mother(i)``, ``father(i)``) is the
        parent of the individual its argument names, resolved on the model's pedigree.
        """
        text = str(letter).strip()
        hit = _ACCESSOR.match(text)
        # an accessor the scenario maps itself ("m(i)": "mom") is looked up like a letter, which is
        # how a model with no pedigree (a text model) can still name a parent
        if hit and hit.group(1) in _PARENT_OF and text not in self.individuals:
            return self.parent_of(self.resolve_individual(hit.group(2)), _PARENT_OF[hit.group(1)])
        seen: list[str] = []
        current = text
        while True:
            if current in self.individuals:
                if current in seen:
                    raise Unsupported(f"individuals: alias cycle through {current!r}")
                seen.append(current)
                target = self.individuals[current]
                if target in self._keys() or (self.family == "text" and target not in self.individuals):
                    return target  # a text model's individuals are the suffixes of its node names
                current = target
                continue
            if current in self._keys():
                return current
            raise Unsupported(f"the individual {text!r} is not defined in this path model")

    def parent_of(self, who: str, side: str) -> str:
        """The mother (``"maternal"``) or father (``"paternal"``) of ``who`` in this model."""
        if self.pedigree is not None:
            person = self.pedigree.individuals[who]
            parent = person.maternal if side == "maternal" else person.paternal
            if parent is None:
                raise Unsupported(f"{who!r} is a founder of the pedigree; it has no {side} parent in this model")
            return parent
        if isinstance(self.built, AlleleMotif):
            if who in self.built.children:
                return self.built.founders[0 if side == "maternal" else 1]
            raise Unsupported(f"{who!r} is a founder of the allele motif; it has no parents in the model")
        raise Unsupported("a parent accessor needs a pedigree; a text model has none")

    def document_time(self, who: str) -> int | None:
        """The generation of ``who`` in document time, or None when the model has no pedigree."""
        if self.pedigree is not None and who in self.pedigree.individuals:
            return self.pedigree.individuals[who].generation
        if isinstance(self.built, AlleleMotif):
            return 1 if who in self.built.children else 0
        return None

    def model_generations(self) -> list[Any] | str:
        """The generations the model contains, in document time; a string is why it has none.

        An unrolled ``g_level`` model has its pedigree's founders at ``generations_before`` and
        each later generation one more; an allele motif its founders at 0 and children at 1; an
        equilibrium model only ``"eq"``; a text model what it declares.
        """
        b = self.built
        if isinstance(b, EquilibriumModel):
            return ["eq"]
        if isinstance(b, UnrolledModel):
            return list(range(self.spec["generations_before"], self.pedigree.n_generations))
        if isinstance(b, AlleleMotif):
            return [0, 1]
        declared = self.declared_sets.get("generation")
        return list(declared) if declared else "a text model declares no generations"

    def model_sites(self) -> list[int] | str:
        """The document's sites the model contains (1-based: ``1..n_variants`` for a motif)."""
        if isinstance(self.built, AlleleMotif):
            return list(range(1, self.built.n_variants + 1))
        if self.family == "g_level":
            return ("sites exist only in family allele_motif; this scenario is a g_level "
                    "model, where a sum over sites is not evaluated unless the symbol "
                    "table binds the whole term to a pathMgr symbol")
        declared = self.declared_sets.get("site")
        return list(declared) if declared else "a text model declares no sites"

    def model_origins(self) -> list[str] | str:
        """The origins (``m``, ``p``) of the model's allele nodes."""
        if isinstance(self.built, AlleleMotif):
            return ["m", "p"]
        if self.family == "g_level":
            return "origins of alleles exist only in family allele_motif"
        declared = self.declared_sets.get("origin")
        return list(declared) if declared else "a text model declares no origins"

    # -- nodes: the adapter's map from a family and its indices to node names ----------------
    def _family(self, family: str) -> str:
        fam = _FAMILY_ALIASES.get(family, family)
        if fam == "s":  # the legacy name for a segregation residual
            fam = "x_perp_allele" if self.family != "g_level" else "g_perp"
        if fam not in NODE_FAMILIES:
            raise Unsupported(f"node family {family!r} is not one of {', '.join(NODE_FAMILIES)}")
        return fam

    def node_expr(self, family: str, individual: Any = None, site: Any = None,
                  origin: Any = None) -> sp.Expr:
        """The model's nodes for ``{"node": family}`` of an individual (and site, origin).

        A single node is a symbol named ``node::<name>``; a genotype (``x``) is the sum of its
        two allele nodes and a genotype's residual (``x_perp``) the sum of its two residuals. The
        individual defaults to the one the scenario maps ``i`` to.
        """
        fam = self._family(family)
        who = self.resolve_individual("i" if individual is None else individual)
        if self.family == "g_level":
            return self._g_level_expr(fam, who)
        if self.family == "allele_motif":
            return self._motif_expr(fam, who, site, origin)
        return self._text_expr(fam, who, site, origin)

    def _note(self, who: str) -> None:
        t = self.document_time(who)
        if t is not None:
            self._dates.append(t)

    def _g_level_expr(self, fam: str, who: str) -> sp.Expr:
        self._note(who)
        if fam in ("y", "g", "e"):
            name = f"{fam}_{who}"
        elif fam == "g_perp":
            if self.pedigree.individuals[who].is_founder:
                raise Unsupported(f"{who!r} is a founder of the pedigree; it has no segregation residual")
            name = f"s_{who}"
        elif fam in ("x_founder", "x_perp_founder"):
            raise Unsupported(_NO_FOUNDER_ALLELES.format(fam=fam, kind="a g_level model"))
        else:
            raise Unsupported(
                f"node family {fam!r} does not exist in a g_level model (y, g, e and g_perp do); "
                "alleles exist only in family allele_motif"
            )
        if not self.model.has_var(name):
            raise Unsupported(f"the model has no node {name!r}")
        return sp.Symbol(_NODE + name)

    def _origin(self, origin: Any) -> str:
        if origin is None:
            raise Unsupported("an allele node needs an origin (m or p)")
        o = {"m": "mat", "mat": "mat", "p": "pat", "pat": "pat"}.get(str(origin))
        if o is None:
            raise Unsupported(f"unknown origin {origin!r}; use m or p")
        return o

    def _variant(self, site: Any) -> int:
        """The motif's 0-based variant of a document site (sites are 1-based)."""
        if site is None:
            raise Unsupported("an allele node needs a site")
        k = _int(site, "site")
        n = self.built.n_variants
        if not 1 <= k <= n:
            raise OutsideModel(f"site {k} is outside the motif's sites 1..{n}")
        return k - 1

    def _motif_expr(self, fam: str, who: str, site: Any, origin: Any) -> sp.Expr:
        motif: AlleleMotif = self.built
        self._note(who)
        N = lambda name: sp.Symbol(_NODE + name)  # noqa: E731
        if fam in ("y", "g", "e"):
            return N(getattr(motif, fam)(who))
        if fam in ("x_founder", "x_perp_founder"):
            raise Unsupported(_NO_FOUNDER_ALLELES.format(fam=fam, kind="an allele motif"))
        if fam == "g_perp":
            if who not in motif.children:
                raise Unsupported(f"{who!r} is a founder of the allele motif; it has no segregation residuals")
            # the genetic value's segregation residual, sum_k beta_k (s_mat + s_pat)
            return sp.Add(*[beta * (N(motif.s(who, "mat", j)) + N(motif.s(who, "pat", j)))
                            for j, beta in enumerate(motif.betas)])
        k = self._variant(site)
        if fam == "x":
            return N(motif.z(who, "mat", k)) + N(motif.z(who, "pat", k))
        if fam == "x_allele":
            return N(motif.z(who, self._origin(origin), k))
        if who not in motif.children:
            raise Unsupported(f"{who!r} is a founder of the allele motif; it has no segregation residuals")
        if fam == "x_perp_allele":
            return N(motif.s(who, self._origin(origin), k))
        return N(motif.s(who, "mat", k)) + N(motif.s(who, "pat", k))  # x_perp

    def _text_expr(self, fam: str, who: str, site: Any, origin: Any) -> sp.Expr:
        patterns = self.node_patterns
        if fam in patterns:
            return sp.Symbol(_NODE + self._text_node(fam, who, site, origin))
        parts = {"x": "x_allele", "x_perp": "x_perp_allele"}
        if fam in parts and parts[fam] in patterns:
            origins = self.declared_sets.get("origin")
            if not origins:
                raise Unsupported(f"node family {fam!r}: the text model declares no origins to sum over")
            return sp.Add(*[sp.Symbol(_NODE + self._text_node(parts[fam], who, site, o)) for o in origins])
        if patterns:
            raise Unsupported(f"the text model declares no node pattern for family {fam!r}")
        # no patterns declared: the family name and the individual, as a plain model writes them
        name = f"{fam}_{who}"
        if fam not in ("y", "g", "e", "g_perp") or not self.model.has_var(name):
            raise Unsupported(f"the model has no node {name!r}")
        return sp.Symbol(_NODE + name)

    def _text_node(self, fam: str, who: str, site: Any, origin: Any) -> str:
        pattern = self.node_patterns[fam]
        fields = {f for _, f, _, _ in string.Formatter().parse(pattern) if f}
        values: dict[str, Any] = {"individual": who}
        for field_name, given, what in (("origin", origin, "an origin"), ("site", site, "a site")):
            if field_name not in fields:
                continue
            if given is None:
                raise Unsupported(f"node family {fam!r} of this text model needs {what}")
            declared = self.declared_sets.get(field_name)
            if declared is not None:
                value = _int(given, field_name) if field_name == "site" else _declared_origin(given, declared)
                if value not in declared:
                    raise OutsideModel(
                        f"the text model's {field_name}s are {declared}; {given!r} is not among them"
                    )
                given = value
            values[field_name] = given
        unknown = fields - {"individual", "origin", "site"}
        if unknown:
            raise PathModelError(f"node pattern {pattern!r} uses unknown fields {sorted(unknown)}")
        name = pattern.format(**values)
        if not self.model.has_var(name):
            raise Unsupported(f"the model has no node {name!r}")
        return name

    def node(self, node: str, individual: Any = None, site: Any = None, origin: Any = None) -> str:
        """The model's node name for ``{"node": node}`` of an individual (and site, origin)."""
        expr = self.node_expr(node, individual, site, origin)
        if not isinstance(expr, sp.Symbol):
            raise Unsupported(f"node family {node!r} is a sum of nodes, not one node: {expr}")
        return expr.name[len(_NODE):]

    # -- symbols --------------------------------------------------------------------------
    def _known(self, name: str) -> bool:
        return name in self.model.symbols._symbols

    def _generation_index(self, generation: Any) -> int:
        if generation is None:
            return 0
        t = _int(generation, "generation")
        if t < 0:
            raise Unsupported(f"generation {t} is before the base population")
        return t

    def symbol(self, name: str, generation: Any = None) -> sp.Expr:
        """The sympy expression of a pathMgr symbol, by the document's name for it.

        ``V_A``, ``V_Y`` (``V_P``), ``rho_g``, ``mu`` are per generation in an unrolled model
        (``generation`` is a document time; none means the base) and constant at equilibrium
        and under random mating. ``generation`` ``"eq"`` is equilibrium: only an equilibrium
        (or random-mating) model contains it. ``V_A0`` is the base-population additive variance,
        ``V_E`` the environmental variance, ``rho_y`` the correlation between mates (under the
        name the spec's ``mating.copath.correlation`` gives it). ``beta_k`` is the effect of the
        motif's site ``k`` (sites count from 1).
        """
        b = self.built
        eq = generation == "eq"
        if isinstance(b, UnrolledModel):
            n = len(b.V_A)
            if eq and not self.random_mating:
                raise OutsideModel("equilibrium is not in an unrolled model; its generations are numbered")
            t = 0 if (self.random_mating or eq) else self._generation_index(generation)
            if t >= n:
                raise OutsideModel(
                    f"generation {t} is beyond this model's {n} generations (generations_before "
                    "plus the pedigree's)"
                )
            table = {
                "V_A0": b.V_A0, "V_A": b.V_A[t], "V_E": b.V_E, "V_P": b.V_P[t], "V_Y": b.V_P[t],
                "rho_y": b.rho_y, "rho_g": b.rho_g[t], "mu": b.mu[t], "V_K": b.V_K,
                "h2": b.V_A[t] / b.V_P[t],
            }
        elif isinstance(b, EquilibriumModel):
            if generation is not None and not eq:
                raise OutsideModel(
                    f"generation {generation!r} is not in an equilibrium model; it contains only 'eq'"
                )
            table = {
                "V_A": b.V_A, "V_E": b.V_E, "V_P": b.V_Y, "V_Y": b.V_Y, "rho_y": b.rho_y,
                "rho_g": b.rho_g, "V_K": b.V_K, "h2": b.h2,
                # eq:VA-eq: V_A = V_A(0)/(1 - rho_g), and V_K = V_A(0)/2
                "V_A0": 2 * b.V_K,
            }
        elif isinstance(b, AlleleMotif):
            value = self._motif_symbol(b, name, generation)
            if value is not None:
                return value
            table = {}
        else:
            table = {}
        if name in table:
            return table[name]
        if self._known(name):
            return self.model.sym(name)
        raise Unsupported(f"the path model has no symbol {name!r}")

    def _motif_symbol(self, b: AlleleMotif, name: str, generation: Any) -> sp.Expr | None:
        """A symbol of the allele motif, or None when the motif has no object by that name.

        Constant: ``V_A0`` (``sum_k 2 p_k q_k beta_k^2``, or ``sum_k beta_k^2`` standardized),
        ``V_E``, ``rho_y``, and per site (counting from 1) ``beta_k``, ``p_k``, ``q_k``. Per
        generation, read off the model at the individuals of that generation (founders 0): ``V_A``,
        ``V_Y`` (``V_P``), ``h2``; ``rho_g`` and ``mu`` where that generation mates; and the
        disequilibrium coefficients ``D_nongametic_k_l`` (``Cov[x^(m)_k, x^(p)_l]``, the document's
        ``D_{k/l}``) and ``D_gametic_k_l`` (``Cov[x^(u)_k, x^(u)_l]``, ``D_{kl}``). A per-generation
        value must be the same for every individual of the generation, or it is not a property of
        the generation and is not read.
        """
        if generation == "eq":
            raise OutsideModel("equilibrium is not in an allele motif; it has a base generation and its descendants")
        t = self._generation_index(generation)
        last = b.n_generations
        if t > last:
            raise OutsideModel(f"generation {t} is beyond the allele motif's generations 0..{last}")
        static = {"V_A0": b.V_A, "V_E": b.V_E, "rho_y": b.rho_y}
        for k, beta in enumerate(b.betas):
            static[f"beta_{k + 1}"] = beta  # the document's sites count from 1
        for k, (pk, qk) in enumerate(zip(b.p, b.q)):
            static[f"p_{k + 1}"], static[f"q_{k + 1}"] = pk, qk
        if name in static:
            return static[name]
        if name in ("p_k", "q_k") or re.fullmatch(r"[pq]_\d+", name):
            if not b.p:
                raise Unsupported(
                    f"symbol {name!r}: this allele motif's alleles are standardized (variance 1/2), "
                    "so it has no allele frequencies"
                )
            raise OutsideModel(f"symbol {name!r} names a site outside the motif's sites 1..{b.n_variants}")
        eng = self.engine
        if name in ("V_A", "V_P", "V_Y", "h2", "rho_g", "mu"):
            if t == 0:
                return {"V_A": b.V_A, "V_P": b.V_P, "V_Y": b.V_P, "h2": b.V_A / b.V_P,
                        "rho_g": b.rho_g, "mu": b.mu}[name]
            V_A = self._per_generation(b, t, name, lambda w: eng.var(b.g(w)))
            V_Y = self._per_generation(b, t, name, lambda w: eng.var(b.y(w)))
            if name in ("rho_g", "mu"):
                couple = next((c for c in b.couples if b.generation[c[0]] == t), None)
                if couple is None:
                    raise OutsideModel(f"{name} at generation {t}: that generation of the motif does not mate")
                if name == "mu":
                    return b.rho_y / V_Y
                return sp.cancel(sp.together(eng.cov(b.g(couple[0]), b.g(couple[1])) / V_A))
            return {"V_A": V_A, "V_P": V_Y, "V_Y": V_Y, "h2": V_A / V_Y}[name]
        hit = re.fullmatch(r"D_(nongametic|gametic)_(\d+)_(\d+)", name)
        if hit:
            if generation is None:
                raise Unsupported(f"symbol {name!r} is per generation, and its binding names none")
            k, l = int(hit.group(2)), int(hit.group(3))
            for site in (k, l):
                if not 1 <= site <= b.n_variants:
                    raise OutsideModel(f"site {site} is outside the motif's sites 1..{b.n_variants}")
            k, l = k - 1, l - 1
            if hit.group(1) == "nongametic":   # across the gametes, both ways round
                pairs = (("mat", "pat"), ("pat", "mat"))
            else:                              # within either gamete
                pairs = (("mat", "mat"), ("pat", "pat"))
            values = [lambda w, u=u, v=v: eng.cov(b.z(w, u, k), b.z(w, v, l)) for u, v in pairs]
            return self._per_generation(b, t, name, *values)
        return None

    def _per_generation(self, b: AlleleMotif, t: int, name: str, *readings) -> sp.Expr:
        """One value per generation: every reading at every individual of generation ``t`` agrees."""
        found = [sp.cancel(sp.together(read(w))) for w in b.individuals_at(t) for read in readings]
        first = found[0]
        for other in found[1:]:
            if sp.simplify(other - first) != 0:
                raise Unsupported(
                    f"{name} at generation {t} differs between the motif's individuals of that "
                    "generation, so it is not a property of the generation"
                )
        return first

    # -- parameters, basis ---------------------------------------------------------------
    def numeric(self, expr: sp.Expr) -> sp.Expr:
        """``expr`` at the spec's ``parameters`` (a no-op for a numeric build or none given).

        An unrolled model's ``V_A_t`` are first resolved forward from ``V_A0``.
        """
        if not self.parameters or self.numeric_build:
            return expr
        values = {}
        for k, v in self.parameters.items():
            name = self.correlation if k == "rho_y" else k
            try:
                values[self.symbol(name)] = v
            except Unsupported:
                continue
        if isinstance(self.built, UnrolledModel):
            expr = expr.subs(self.built.recursion_substitutions())
        return expr.subs(values)

    def reduce(self, expr: sp.Expr, canonical: bool = False) -> sp.Expr:
        """``expr`` in the base symbols: an unrolled model's ``V_A_t`` resolved from ``V_A0``.

        ``canonical`` also writes a motif's ``q_k`` as ``1 - p_k``, for comparing two sides; the
        default keeps the document's ``p_k q_k`` for display.
        """
        if isinstance(self.built, UnrolledModel) and not self.numeric_build:
            expr = expr.subs(self.built.recursion_substitutions())
        if canonical and isinstance(self.built, AlleleMotif) and self.built.p:
            # biallelic: q_k is shorthand for 1 - p_k, so a side that writes either form compares
            expr = expr.subs({q: 1 - p for p, q in zip(self.built.p, self.built.q)})
        return sp.cancel(sp.together(expr))

    def difference_is_zero(self, lhs: sp.Expr, rhs: sp.Expr) -> bool:
        """Does ``lhs - rhs`` simplify to zero in this model's base symbols?"""
        return sp.simplify(self.reduce(lhs - rhs, canonical=True)) == 0

    # -- index sets for sums -------------------------------------------------------------
    def index_sets(self) -> dict[str, Any]:
        """Elements per index type for :func:`~pathmgr.genetics.exprtree.to_sympy`.

        A string value is the reason that set does not exist here (raised as ``Unsupported``).
        """
        sets: dict[str, Any] = {
            "relation": "a sum over relations is not a dimension of a path model",
            "site": self.model_sites(),
            "origin": self.model_origins(),
            "generation": self.model_generations(),
        }
        if self.family == "text":
            sets["individual"] = "a text model declares no individuals to sum over"
        else:
            sets["individual"] = list(self._keys())
        return sets

    # -- relations of pairs ---------------------------------------------------------------
    @property
    def pair_relations(self) -> frozenset[str]:
        """The psgs relation names the model's pair ``(i, j)`` stands for."""
        if self.relation is not None:
            return _same_relation(self.relation)
        if isinstance(self.built, AlleleMotif):
            return frozenset({"mates"})  # the founders ``m`` and ``p``, joined by the co-path
        return frozenset()

    def _check_pairs(self, pairs: Any, relation_sets: Mapping[str, Any] | None) -> None:
        name = str(pairs).strip().lower()
        wanted = {str(r).lower() for r in (relation_sets or {}).get(pairs, ())} or {name}
        if not (wanted & self.pair_relations):
            mine = ", ".join(sorted(self.pair_relations)) or "none (the scenario names no relation)"
            raise Unsupported(
                f"the statistic is over pairs of {pairs!r}; this path model's pair is of {mine}"
            )

    # -- evaluating trees ----------------------------------------------------------------
    def symbol_resolver(self, symbols: Mapping[str, Any] | None = None, *,
                        env: Mapping[str, Any] | None = None, on: Any = None,
                        by_site: Any = None, on_symbol: Mapping[str, Any] | None = None):
        """The ``symbol`` callback of :func:`to_sympy` for this model.

        ``symbols`` maps a symbol id to its plan entry (``PlanSymbol``): its ``pathmgr`` binding
        and the index types that say which index of a node is the individual, the site, the
        origin. A bound generation is a number (document time), an index letter or ``"eq"``; a
        symbol that is per generation and names none is measured where design 5.8 says, in order
        of precedence: the claim's ``on_symbol`` entry for the symbol, the symbol's own ``on`` in
        the symbol table, the claim's ``on`` (each a number, ``"eq"`` or an expression in
        ``env``'s letters). In an unrolled model of several generations where none of the three
        says, it is outside what pathMgr can read.

        ``by_site`` is the site a claim with a ``by=site`` statistic is being read at: a symbol
        whose site index the tree leaves out (``x``, ``p``, ``beta`` in ``var(x; by=site) =
        2 p q``) is read there.
        """
        env = dict(env or {})

        def resolve(name: str, indices: dict, role: str | None, trait: str | None) -> sp.Expr:
            if trait:
                raise Unsupported(f"symbol {name!r}: a path model has one trait, got {trait!r}")
            entry = symbols.get(name) if symbols is not None else None
            if symbols is not None and entry is None:
                raise Unsupported(f"symbol {name!r} is not in the symbol table")
            binding = getattr(entry, "pathmgr", None) if entry is not None else {"symbol": name}
            if not binding:
                raise Unsupported(f"symbol {name!r} has no pathmgr binding")
            if by_site is not None:
                types = getattr(entry, "indices", {}) or {}
                indices = {**{k: by_site for k, ty in types.items() if ty == "site" and k not in indices},
                           **indices}
            if "define" in binding:
                # the pre-pass substitutes every definition; one left here could not be read
                raise Unsupported(f"symbol {name!r}: its pathmgr definition is not an expression tree")
            if "symbol" in binding and binding["symbol"] in NODE_FAMILIES and "generation" not in binding:
                binding = {"node": binding["symbol"]}  # an older plan binds g and e as symbols
            if "node" in binding:
                return self._node_leaf(binding["node"], indices, role, getattr(entry, "indices", {}))
            if "symbol" in binding:
                target = _templated(binding["symbol"], indices)
                gen = self._bound_generation(name, binding, indices, entry, env, on, target, on_symbol)
                return self.symbol(target, gen)
            raise Unsupported(f"symbol {name!r}: unrecognized pathmgr binding {binding!r}")

        return resolve

    def _bound_generation(self, name, binding, indices, entry, env, on, target, on_symbol=None) -> Any:
        ref = generation_ref(binding)
        if ref is None:
            if target not in _PER_GENERATION or self.stationary:
                return None
            # design 5.8: the claim's on_symbol, then the symbol's own on, then the claim's on
            for source in (((on_symbol or {}).get(name) or {}).get("generation"),
                           (getattr(entry, "on", None) or {}).get("generation"),
                           on):
                if source is not None:
                    return _evaluated_generation(source, env)
            if isinstance(self.built, UnrolledModel) and len(self.built.V_A) > 1:
                raise Unsupported(
                    f"symbol {name!r} is per generation in this unrolled model, and neither its "
                    "binding, the claim's on_symbol, its `on` in the symbol table nor the "
                    "claim's `on` says which generation"
                )
            return None
        if ref.kind == "time":
            return ref.value
        if ref.kind == "eq":
            return "eq"
        if ref.value in indices:
            return indices[ref.value]
        if self.stationary:
            return None
        raise Unsupported(
            f"symbol {name!r}: generation letter {ref.value!r} has no index value, "
            "and an unrolled model has a different value in every generation"
        )

    def _node_leaf(self, node: str, indices: dict, role: str | None, types: Mapping[str, str]) -> sp.Expr:
        family = self._family(node)

        def pick(kind: str) -> Any:
            letters = [k for k, ty in types.items() if ty == kind and k in indices]
            if len(letters) > 1:
                raise Unsupported(f"node {node!r}: several {kind} indices")
            return indices[letters[0]] if letters else None

        individual = pick("individual")
        site = pick("site")
        origin = pick("origin")
        if not types:  # a symbol table without index types: infer from what the values resolve to
            for k, v in indices.items():
                try:
                    self.resolve_individual(v)
                    individual = individual if individual is not None else v
                except Unsupported:
                    if _is_int(v):
                        site = v
                    elif str(v) in ("m", "p", "mat", "pat"):
                        origin = v
        if individual is None and role is not None:
            if role in ("mother", "father"):
                raise Unsupported(
                    f"node {node!r} with role {role!r}: the parent of an individual is not a "
                    "document letter pathMgr can resolve"
                )
            individual = role  # the member of a pair, y[j]: the letter j resolves through individuals
        expr = self.node_expr(family, individual, site, origin)
        generation = pick("generation")
        if generation is not None:
            # a node indexed by its generation (x_perp^(t+1)) must be an individual of it
            when = self.document_time(self.resolve_individual("i" if individual is None else individual))
            if when is not None and _is_int(generation) and int(generation) != when:
                raise OutsideModel(
                    f"node {node!r} at generation {generation}: the model's individual is at "
                    f"generation {when}"
                )
        if family in ALLELE_FAMILIES and self.allele_scale == "standardized":
            self._off_scale.update(s.name for s in expr.free_symbols if s.name.startswith(_NODE))
        return expr

    def stat_resolver(self, relation_sets: Mapping[str, Any] | None = None, observe=None,
                      by_site: Any = None):
        """The ``stat`` callback of :func:`to_sympy`: ``cov``, ``var``, ``corr`` of nodes.

        A statistic over ``pairs=R`` is read at the pair ``(i, j)`` when ``R`` is the model's
        relation (or a relation set that contains it) and is otherwise outside what the model
        contains. ``observe(kind, nodes)`` is called with the single node of each argument (or
        None) before a statistic is evaluated. ``by=site`` is read at ``by_site`` (the caller loops
        over the model's sites). The variance or covariance of alleles of a model whose alleles
        are not on the document's scale is refused; their correlation is scale-free and is read.
        """

        def nodes_of(arg: sp.Expr) -> dict[str, sp.Expr]:
            gens = sorted((s for s in arg.free_symbols if s.name.startswith(_NODE)), key=str)
            if not gens:
                raise Unsupported("a moment statistic of something with no model node")
            poly = sp.Poly(sp.expand(arg), *gens)
            coeffs: dict[str, sp.Expr] = {}
            for monom, coeff in poly.terms():
                degree = sum(monom)
                if degree == 0:
                    continue  # a constant shifts the mean, not the second moments
                if degree > 1:
                    raise Unsupported("a moment statistic of an expression that is not linear in nodes")
                gen = gens[monom.index(1)]
                coeffs[gen.name[len(_NODE):]] = coeff
            return coeffs

        def covariance(a: sp.Expr, b: sp.Expr) -> sp.Expr:
            total = sp.Integer(0)
            for x, cx in nodes_of(a).items():
                for y, cy in nodes_of(b).items():
                    total += cx * cy * self.cov(x, y)
            return total

        def stat(kind: str, args: list, options: dict) -> sp.Expr:
            if options.get("given"):
                raise Unsupported("a conditional statistic is outside second moments")
            for key in options:
                if key == "by" and str(options["by"]).strip().lower() in ("site", "sites") \
                        and by_site is not None:
                    continue
                if key not in ("pairs", "symmetrize", "aggregate"):
                    raise Unsupported(f"statistic option {key!r}"
                                      + (f" = {options[key]!r}" if key == "by" else "")
                                      + " is not evaluated by pathMgr")
            if options.get("pairs") is not None:
                self._check_pairs(options["pairs"], relation_sets)
            if observe is not None:
                single = []
                for a in args:
                    gens = [s for s in a.free_symbols if s.name.startswith(_NODE)]
                    single.append(gens[0].name[len(_NODE):] if len(gens) == 1 and a == gens[0] else None)
                observe(kind, single)
            if kind in ("var", "cov"):
                scaled = sorted({s.name[len(_NODE):] for a in args for s in a.free_symbols} & {
                    n[len(_NODE):] for n in self._off_scale})
                if scaled:
                    raise Unsupported(
                        f"the claim is about the {kind} of alleles ({', '.join(scaled)}), and this "
                        f"path model's alleles are standardized ({self._scale_detail()}); the "
                        "document's alleles are centered with variance p_k q_k, so it is not "
                        "evaluated on it (a correlation of alleles is scale-free and would be)"
                    )
            if kind == "var" and len(args) == 1:
                return covariance(args[0], args[0])
            if kind == "cov" and len(args) == 2:
                return covariance(args[0], args[1])
            if kind == "corr" and len(args) == 2:
                a, b = args
                na, nb = nodes_of(a), nodes_of(b)
                if len(na) == len(nb) == 1 and all(c == 1 for c in (*na.values(), *nb.values())):
                    return self.engine.corr(next(iter(na)), next(iter(nb)))
                return covariance(a, b) / sp.sqrt(covariance(a, a) * covariance(b, b))
            raise Unsupported(f"statistic {kind!r} is outside second moments")

        return stat

    def convert(self, tree: dict, symbols: Mapping[str, Any] | None = None,
                env: Mapping[str, Any] | None = None, *, relation_sets: Mapping[str, Any] | None = None,
                on: Any = None, observe=None, by_site: Any = None, values: bool = False,
                on_symbol: Mapping[str, Any] | None = None) -> sp.Expr:
        """An expression tree as a sympy expression over this model's symbols.

        ``symbols`` is the plan's symbol table (``Plan.symbols``); ``env`` binds the claim's
        ``for`` letters to values; ``on`` is the claim's ``on`` generation. A node with no
        individual inside a moment statistic is read at the scenario's ``i`` (at ``j`` for the
        second argument of a statistic over pairs). After the call :attr:`last_date` is the
        document time of the individuals the tree used (a pair is dated by its younger member),
        or None.

        Symbols whose ``pathmgr`` binding is a definition (``{"define": {"tree": ...}}``) are
        first replaced by their trees (:func:`substitute_definitions`). ``by_site`` reads a
        ``by=site`` statistic at that site. With ``values`` a node may stand outside a moment
        statistic, as in an identity between the values of nodes (``g_i = g_m/2 + g_p/2 +
        g_perp_i``); the result is then linear in symbols named ``node::<name>``, which
        :meth:`value_variance` reads.
        """
        self._dates = []
        tree = substitute_definitions(tree, symbols)
        tree = _with_default_roles(tree, symbols)
        expr = to_sympy(
            tree, symbol=self.symbol_resolver(symbols, env=env, on=on, by_site=by_site,
                                              on_symbol=on_symbol),
            stat=self.stat_resolver(relation_sets, observe, by_site=by_site), env=env,
            index_sets=self.index_sets(),
        )
        if not values and any(s.name.startswith(_NODE) for s in expr.free_symbols):
            raise Unsupported("a model node used outside a moment statistic")
        self.last_date = max(self._dates) if self._dates else None
        return expr

    def value_variance(self, expr: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        """``(Var[expr], constant)`` of a linear combination of nodes from :meth:`convert`.

        An identity between node values holds when both are zero: the two sides differ by a
        variable of variance zero and mean zero. The constant is what is left once every node is
        set to zero (the nodes are centered).
        """
        nodes = sorted((s for s in expr.free_symbols if s.name.startswith(_NODE)), key=str)
        expanded = sp.expand(expr)
        constant = expanded.subs({n: 0 for n in nodes})
        coeffs: dict[str, sp.Expr] = {}
        for n in nodes:
            c = expanded.coeff(n)
            if any(s.name.startswith(_NODE) for s in c.free_symbols) or expanded.has(n**2):
                raise Unsupported("an identity between node values that is not linear in the nodes")
            coeffs[n.name[len(_NODE):]] = c
        variance = sp.Integer(0)
        for x, cx in coeffs.items():
            for y, cy in coeffs.items():
                variance += cx * cy * self.cov(x, y)
        return variance, constant

    def _scale_detail(self) -> str:
        if isinstance(self.built, AlleleMotif):
            return "variance 1/2 each"
        return "the spec says so"

    def to_sympy(self, tree: dict, symbols: Mapping[str, Any] | None = None,
                 env: Mapping[str, Any] | None = None) -> sp.Expr:
        """:meth:`convert` with the defaults: the plan's symbols and the claim's ``for`` letters."""
        return self.convert(tree, symbols, env)


_ROLE_ACCESSOR = {"mother": "m(i)", "father": "p(i)"}


def _definition_tree(name: str, entry: Any) -> dict | None:
    """The expression tree of a symbol whose ``pathmgr`` binding is a definition, else None.

    The compiled form is ``{"define": {"tree": <tree over symbol ids>, "source": <as written>}}``;
    a bare tree (``{"define": <tree>}``) is read too. A definition carried only as LaTeX or text
    cannot be read: pathMgr does not parse the document's notation.
    """
    binding = getattr(entry, "pathmgr", None)
    if not isinstance(binding, Mapping) or "define" not in binding:
        return None
    d = binding["define"]
    if isinstance(d, Mapping) and isinstance(d.get("tree"), Mapping):
        return d["tree"]
    if isinstance(d, Mapping) and "type" in d:
        return d
    raise Unsupported(
        f"symbol {name!r}: its pathmgr definition carries no expression tree ({d!r}); the "
        "compile step writes it as {'define': {'tree': ..., 'source': ...}}"
    )


def substitute_definitions(tree: Any, symbols: Mapping[str, Any] | None, _stack: tuple = ()) -> Any:
    """``tree`` with every symbol whose ``pathmgr`` binding is a definition replaced by its tree.

    As psgs's ``Plan.substitute_for`` does (design 5.2): the defined symbol's index letters are
    placeholders, and wherever the definition's tree uses one as an index value it becomes what
    the occurrence binds that letter to. Definitions may use other defined symbols; a cycle is an
    error. One addition: an occurrence that names its individual by a ``role`` instead of an index
    (``f_hat`` of the ``mother``) passes it to the definition's individual placeholders it leaves
    unbound (``mother`` as ``m(i)``, ``father`` as ``p(i)``, a pair member ``j`` as ``j``), where a
    plain substitution would silently read the definition at ``i``.
    """
    if symbols is None or not isinstance(tree, Mapping):
        return tree

    def instantiate(definition: Any, mapping: dict) -> Any:
        if isinstance(definition, list):
            return [instantiate(x, mapping) for x in definition]
        if not isinstance(definition, Mapping):
            return definition
        out = dict(definition)
        if definition.get("type") == "sym":
            out["indices"] = {k: mapping.get(v, v) if isinstance(v, str) else v
                              for k, v in (definition.get("indices") or {}).items()}
            return out
        for key, value in definition.items():
            if isinstance(value, (Mapping, list)):
                out[key] = instantiate(value, mapping)
        return out

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, Mapping):
            return node
        if node.get("type") == "sym":
            name = node.get("name")
            entry = symbols.get(name)
            definition = _definition_tree(name, entry)
            if definition is None:
                return node
            if name in _stack:
                raise ExprError(f"the pathmgr definitions are circular: {' -> '.join((*_stack, name))}")
            placeholders = getattr(entry, "indices", {}) or {}
            mapping = {k: v for k, v in (node.get("indices") or {}).items() if k in placeholders}
            role = node.get("role")
            if role:
                for letter, kind in placeholders.items():
                    if kind == "individual" and letter not in mapping:
                        mapping[letter] = _ROLE_ACCESSOR.get(role, role)
            body = instantiate(definition, mapping)
            return substitute_definitions(body, symbols, (*_stack, name))
        out = dict(node)
        for key, value in node.items():
            if isinstance(value, (Mapping, list)):
                out[key] = walk(value)
        return out

    return walk(tree)


def _same_relation(name: str) -> frozenset[str]:
    key = str(name).strip().lower()
    for group in _RELATION_GROUPS:
        if key in group:
            return group
    return frozenset({key})


def _evaluated_generation(where: Any, env: Mapping[str, Any]) -> Any:
    """A generation given as a number, ``"eq"`` or an expression in the claim's letters."""
    if isinstance(where, bool):
        return None
    if isinstance(where, (int, float)):
        return int(where)
    value = substitute_index(str(where), dict(env))
    return value if isinstance(value, int) or value == "eq" else value


def _with_default_roles(tree: Any, symbols: Mapping[str, Any] | None) -> Any:
    """The tree with each node symbol that names no individual given a role.

    A statistic written with no individual (``var(g)``) is read at the individual the scenario
    maps ``i`` to; the second argument of a statistic over ``pairs`` is read at ``j``.
    """
    if symbols is None or not isinstance(tree, dict):
        return tree

    def names_individual(node: dict, entry: Any) -> bool:
        if node.get("role"):
            return True
        types = getattr(entry, "indices", {}) or {}
        return any(types.get(letter) == "individual" for letter in (node.get("indices") or {}))

    def is_node(entry: Any) -> bool:
        binding = getattr(entry, "pathmgr", None) or {}
        return "node" in binding or (binding.get("symbol") in NODE_FAMILIES and "generation" not in binding)

    def walk(node: Any, role: str | None) -> Any:
        if not isinstance(node, dict):
            return node
        kind = node.get("type")
        if kind == "sym":
            entry = symbols.get(node.get("name"))
            if role and entry is not None and is_node(entry) and not names_individual(node, entry):
                return {**node, "role": role}
            return node
        if kind == "stat":
            pair = (node.get("options") or {}).get("pairs") is not None
            args = [walk(a, "i" if (not pair or n == 0) else "j") for n, a in enumerate(node.get("args") or ())]
            out = {**node, "args": args}
            if node.get("given"):
                out["given"] = [walk(g, role) for g in node["given"]]
            return out
        out = dict(node)
        for key in ("args",):
            if key in node:
                out[key] = [walk(a, role) for a in node[key]]
        if "body" in node:
            out["body"] = walk(node["body"], role)
        return out

    return walk(tree, None)


def _templated(name: str, indices: dict) -> str:
    """``beta_k`` with ``{"k": 2}`` is ``beta_2``; ``beta_{k}`` likewise.

    Every ``_``-delimited segment that is an index letter is filled, so a symbol of two sites
    reads ``D_nongametic_k_l`` as ``D_nongametic_1_2`` (and the diagonal ``D_nongametic_k_k``).
    """
    for letter, value in indices.items():
        name = re.sub(rf"(?<=_)\{{?{re.escape(str(letter))}\}}?(?=$|_)", str(value), name)
    return name


_ORIGIN_SPELLINGS = ({"m", "mat"}, {"p", "pat"})


def _declared_origin(given: Any, declared: list) -> str:
    """``given`` as a text model spells it: ``m`` and ``mat`` (``p`` and ``pat``) are one origin."""
    value = str(given)
    if value in declared:
        return value
    for spellings in _ORIGIN_SPELLINGS:
        if value in spellings:
            hit = [d for d in declared if str(d) in spellings]
            if len(hit) == 1:
                return str(hit[0])
    return value


def _is_int(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()) is not None


def _int(v: Any, what: str) -> int:
    if not _is_int(v):
        raise Unsupported(f"the {what} index {v!r} is not resolved to an integer")
    return int(v)


# ======================================================================================
# the builder
# ======================================================================================
def build_path_model(spec: Mapping, scenarios: Mapping[str, Any] | None = None) -> PathModel:
    """Build the pathMgr model a ``path_model`` scenario spec asks for.

    ``scenarios`` maps scenario names to ``Scenario`` objects (or their ``{"kind", "spec"}``
    dicts); only needed when the spec's pedigree is ``{"scenario": name}``.
    """
    s = _validate(spec)
    family = s["family"]
    if family == "g_level":
        return _build_g_level(s, scenarios or {})
    if family == "allele_motif":
        return _build_motif(s)
    return _build_text(s)


def _parameters(s: dict, allowed: tuple[str, ...]) -> dict[str, sp.Rational]:
    params = s.get("parameters") or {}
    out = {}
    for k, v in params.items():
        if allowed and k not in allowed:
            raise PathModelError(f"parameter {k!r} does not belong to this model; use {list(allowed)}")
        out[k] = _rational(v)
    return out


def _individual_map(s: dict, defaults: dict[str, str]) -> dict[str, str]:
    given = s.get("individuals") or {}
    if not isinstance(given, Mapping):
        raise PathModelError("individuals must map letters to pedigree keys or aliases")
    return {**defaults, **{str(k): str(v) for k, v in given.items()}}


def _scenario_spec(scenarios: Mapping[str, Any], name: str) -> dict:
    if name not in scenarios:
        raise PathModelError(f"pedigree names scenario {name!r}, which the plan does not have")
    sc = scenarios[name]
    kind = getattr(sc, "kind", None) or (sc.get("kind") if isinstance(sc, Mapping) else None)
    spec = getattr(sc, "spec", None) if not isinstance(sc, Mapping) else sc.get("spec")
    if kind != "pedigree":
        raise PathModelError(f"scenario {name!r} is of kind {kind!r}, not a pedigree")
    return spec


def _build_g_level(s: dict, scenarios: Mapping[str, Any]) -> PathModel:
    stage = s["stage"]
    ped_ref = s["pedigree"]
    relation = None
    if "relation" in ped_ref:
        entry = relation_pedigree(ped_ref["relation"])
        pedigree = entry.pedigree()
        relation = entry.name
        defaults = {"i": entry.i, "j": entry.j}
    else:
        pedigree = pedigree_from_spec(_scenario_spec(scenarios, ped_ref["scenario"]))
        defaults = {}
    individuals = _individual_map(s, defaults)
    copath = s["mating"]["copath"]
    if copath is not None and copath["on"] != "y":
        raise CannotBuild(
            f"assortment on {copath['on']!r}: pathMgr's g_level model matches on the phenotype y only"
        )
    random_mating = copath is None
    correlation = "rho_y" if random_mating else copath["correlation"]
    hold = "rho_y" if random_mating else copath["hold"]

    unrolled = stage == "unrolled" or random_mating
    if not unrolled and hold == "mu":
        raise CannotBuild("the equilibrium model holds rho_y; a model holding mu is not stationary")
    depth_shift = s["generations_before"]
    pedigree = _shifted(pedigree, depth_shift)
    allowed = ("V_A0", "V_E", "rho_y", "mu") if unrolled else ("V_A", "V_E", "rho_y")
    parameters = _parameters(s, allowed)
    if random_mating:
        parameters.pop("rho_y", None)
    label = relation or ped_ref.get("scenario")

    if unrolled:
        numeric = False
        if random_mating:
            # no co-paths and rho_y = 0, so V_A(t) = V_A0 at every generation; V_A0 and V_E stay symbols
            ped = _without_couples(pedigree)
            am = AMParameters(hold="rho_y", values={"rho_y": sp.Integer(0)},
                              phenotypic_correlation=correlation)
        else:
            ped = pedigree
            numeric = bool(parameters) and pedigree.n_generations > SYMBOLIC_DEPTH_LIMIT
            am = AMParameters(hold=hold, values=dict(parameters) if numeric else None,
                              phenotypic_correlation=correlation)
        built = g_level_model(ped, am, name=f"path model: {label}")
        return PathModel(
            spec=s, family="g_level", stage=stage, model=built.model, built=built, pedigree=ped,
            individuals=individuals, parameters=parameters, numeric_build=numeric,
            random_mating=random_mating, relation=relation, correlation=correlation,
            basis=tuple(s.get("basis") or ("V_A0", "V_E", correlation)),
        )

    eq = EquilibriumParameters(phenotypic_correlation=correlation)
    built = equilibrium_g_level_model(pedigree, eq, name=f"path model at equilibrium: {label}")
    return PathModel(
        spec=s, family="g_level", stage=stage, model=built.model, built=built, pedigree=pedigree,
        individuals=individuals, parameters=parameters, relation=relation, correlation=correlation,
        basis=tuple(s.get("basis") or ("V_A", "V_E", correlation)),
    )


def _build_motif(s: dict) -> PathModel:
    if s.get("stage") == "equilibrium":
        raise CannotBuild("an allele motif is always unrolled: it has one base generation and its children")
    copath = s["mating"]["copath"]
    if copath is not None and copath["on"] != "y":
        raise CannotBuild(
            f"assortment on {copath['on']!r}: pathMgr's allele motif matches on the phenotype y only"
        )
    scale = s.get("alleles") or "unstandardized"
    sites = range(1, s["n_variants"] + 1)
    frequencies = (*(f"p_{k}" for k in sites), *(f"q_{k}" for k in sites)) if scale == "unstandardized" else ()
    params = _parameters(s, ("V_E", "rho_y", *(f"beta_{k}" for k in sites), *frequencies))
    if "V_A0" in (s.get("parameters") or {}):
        raise PathModelError(
            "V_A0 is not a parameter of an allele motif (it is the sum of the squared effects); "
            "give beta_1, beta_2, ... instead (sites count from 1)"
        )
    random_mating = copath is None
    correlation = "rho_y" if random_mating else copath["correlation"]
    motif = allele_motif(
        n_variants=s["n_variants"], n_children=s["n_children"],
        rho_y=0 if random_mating else correlation, name="path model: allele motif",
        alleles=scale,
    )
    letters = {w: w for w in motif.individuals}
    individuals = _individual_map(s, letters)
    return PathModel(
        spec=s, family="allele_motif", stage="unrolled", model=motif.model, built=motif,
        pedigree=None, individuals=individuals, parameters=params, random_mating=random_mating,
        allele_scale="standardized" if scale == "standardized" else None, correlation=correlation,
        basis=tuple(s.get("basis") or ("beta_k", *(("p_k", "q_k") if frequencies else ()), "V_E", correlation)),
    )


def _build_text(s: dict) -> PathModel:
    try:
        model = from_text(s["text"], name="path model: text")
    except Exception as err:  # the text front end's own errors carry the line
        raise PathModelError(f"the model text does not parse: {err}") from err
    return PathModel(
        spec=s, family="text", stage=None, model=model, built=None, pedigree=None,
        individuals=_individual_map(s, {}), parameters=_parameters(s, ()),
        basis=tuple(s.get("basis") or ()),
        allele_scale="standardized" if s.get("alleles") == "standardized" else None,
        declared_sets={k: list(v) for k, v in (s.get("index_sets") or {}).items()},
        node_patterns=dict(s.get("nodes") or {}),
    )
