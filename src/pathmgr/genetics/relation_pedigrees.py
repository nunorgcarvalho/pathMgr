"""A canonical small pedigree for each relation of psgs's registry.

popstatgensim's registry (``population/relations.py``) names kinds of pairs of individuals
(``mates``, ``parent_offspring``, ``full_siblings``, ...). A path-model scenario names one of them
(``pedigree: {"relation": "full_siblings"}``) and pathMgr answers with **the smallest pedigree
that contains the relation**: this module is that map. It extends
:data:`~pathmgr.genetics.relatives.RELATIONSHIP_CLASSES`, which carries the writeup's
section 2.3 classes on pedigrees chosen for drawing, with the relations the registry names that
the table does not (``half_avuncular``, ``half_first_cousins``, ``first_cousins_once_removed``,
``second_cousins``) and with the registry's role order for the pair.

The role order is the registry's: ``i`` is the female for ``mates`` (the maternal parent here),
the ancestor for lineal relations, the aunt or uncle for avuncular ones, the older member for
``first_cousins_once_removed``. For a symmetric relation either order gives the same covariance.

pathMgr has no sex: the two parents are transmission channels (``maternal`` and ``paternal``), and
both transmit with the same weight. So ``mother_offspring`` and ``father_offspring`` are the same
model as ``parent_offspring`` with the other parent as ``i``, and the three half-sibling relations
are one structure with the shared parent a mother or a father. They are built as separate names
because the registry has them, and a test pins that they agree.

Three relations psgs registers are not here, with the reason in :data:`UNSUPPORTED_RELATIONS`: the
sampled ones (``unrelated`` and ``random``) are not pairs on a pedigree at all, and ``all_pairs``
is an enumeration of every pair of distinct members of a cohort, which names no one relationship
for a path model to express. A
``PathSignature`` used as a relation has no name, so it cannot be named in a spec.

Individuals marrying in (the partner of a person in a later generation) are founders of that
generation, which is how :func:`~pathmgr.genetics.pedigree.g_level_model` treats them: they come
from the population as it is at that generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .pedigree import Pedigree
from .relatives import sib_chain_pedigree

__all__ = [
    "RELATION_PEDIGREES",
    "SUPPORTED_RELATIONS",
    "UNSUPPORTED_RELATIONS",
    "RelationPedigree",
    "relation_pedigree",
]


@dataclass(frozen=True)
class RelationPedigree:
    """A relation's canonical pedigree and its two members, in the registry's role order."""

    name: str
    build: Callable[[], Pedigree]
    i: str
    j: str
    note: str = ""

    def pedigree(self) -> Pedigree:
        return self.build()


def _couple(ped: Pedigree, maternal: str, paternal: str, generation: int) -> None:
    for key in (maternal, paternal):
        if key not in ped.individuals:
            ped.add(key, generation, role="founder")
    ped.mate(maternal, paternal)


def _child(ped: Pedigree, key: str, maternal: str, paternal: str, generation: int) -> str:
    return ped.add(key, generation, maternal, paternal, role="child")


def _founders_pair() -> Pedigree:
    ped = Pedigree()
    _couple(ped, "mother", "father", 0)
    return ped


def _self() -> Pedigree:
    ped = Pedigree()
    ped.add("person", 0, role="founder")
    return ped


def _parent_offspring() -> Pedigree:
    ped = _founders_pair()
    _child(ped, "child", "mother", "father", 1)
    return ped


def _grandparent_grandchild() -> Pedigree:
    ped = _parent_offspring()
    _couple(ped, "child", "child_mate", 1)
    _child(ped, "grandchild", "child", "child_mate", 2)
    return ped


def _full_siblings() -> Pedigree:
    ped = _founders_pair()
    _child(ped, "sib1", "mother", "father", 1)
    _child(ped, "sib2", "mother", "father", 1)
    return ped


def _maternal_half_siblings() -> Pedigree:
    """One mother, two fathers."""
    ped = Pedigree()
    _couple(ped, "mother", "father1", 0)
    _couple(ped, "mother", "father2", 0)
    _child(ped, "sib1", "mother", "father1", 1)
    _child(ped, "sib2", "mother", "father2", 1)
    return ped


def _paternal_half_siblings() -> Pedigree:
    """One father, two mothers."""
    ped = Pedigree()
    _couple(ped, "mother1", "father", 0)
    _couple(ped, "mother2", "father", 0)
    _child(ped, "sib1", "mother1", "father", 1)
    _child(ped, "sib2", "mother2", "father", 1)
    return ped


def _step_siblings() -> Pedigree:
    return sib_chain_pedigree(3)


def _avuncular() -> Pedigree:
    ped = _full_siblings()  # sib1 is the aunt or uncle, sib2 the parent
    _couple(ped, "sib2", "sib2_mate", 1)
    _child(ped, "nephew", "sib2", "sib2_mate", 2)
    return ped


def _half_avuncular() -> Pedigree:
    ped = _maternal_half_siblings()
    _couple(ped, "sib2", "sib2_mate", 1)
    _child(ped, "nephew", "sib2", "sib2_mate", 2)
    return ped


def _cousins_from(ped: Pedigree) -> Pedigree:
    _couple(ped, "sib1", "sib1_mate", 1)
    _couple(ped, "sib2", "sib2_mate", 1)
    _child(ped, "cousin1", "sib1", "sib1_mate", 2)
    _child(ped, "cousin2", "sib2", "sib2_mate", 2)
    return ped


def _first_cousins() -> Pedigree:
    return _cousins_from(_full_siblings())


def _half_first_cousins() -> Pedigree:
    return _cousins_from(_maternal_half_siblings())


def _first_cousins_once_removed() -> Pedigree:
    """``cousin1`` is a child of one sibling and ``cousin2_child`` a grandchild of the other."""
    ped = _first_cousins()
    _couple(ped, "cousin2", "cousin2_mate", 2)
    _child(ped, "cousin2_child", "cousin2", "cousin2_mate", 3)
    return ped


def _second_cousins() -> Pedigree:
    ped = _first_cousins()
    _couple(ped, "cousin1", "cousin1_mate", 2)
    _couple(ped, "cousin2", "cousin2_mate", 2)
    _child(ped, "second1", "cousin1", "cousin1_mate", 3)
    _child(ped, "second2", "cousin2", "cousin2_mate", 3)
    return ped


def _parents_of_mates() -> Pedigree:
    """Two couples whose children mated; the pair is one parent of each of those children."""
    ped = Pedigree()
    _couple(ped, "mother_a", "father_a", 0)
    _couple(ped, "mother_b", "father_b", 0)
    _child(ped, "child_a", "mother_a", "father_a", 1)
    _child(ped, "child_b", "mother_b", "father_b", 1)
    ped.mate("child_a", "child_b")
    return ped


_R = RelationPedigree
RELATION_PEDIGREES: dict[str, RelationPedigree] = {r.name: r for r in (
    _R("self", _self, "person", "person", "one person, paired with themself"),
    _R("mates", _founders_pair, "mother", "father", "the registry's i is the female, j the male"),
    _R("parent_offspring", _parent_offspring, "mother", "child"),
    _R("mother_offspring", _parent_offspring, "mother", "child",
       "the maternal parent; the same model as parent_offspring, pathMgr has no sex"),
    _R("father_offspring", _parent_offspring, "father", "child",
       "the paternal parent; the same model as parent_offspring, pathMgr has no sex"),
    _R("grandparent_grandchild", _grandparent_grandchild, "mother", "grandchild"),
    _R("full_siblings", _full_siblings, "sib1", "sib2"),
    _R("maternal_half_siblings", _maternal_half_siblings, "sib1", "sib2",
       "one mother, two fathers"),
    _R("paternal_half_siblings", _paternal_half_siblings, "sib1", "sib2",
       "one father, two mothers"),
    _R("half_siblings", _maternal_half_siblings, "sib1", "sib2",
       "exactly one parent in common; the same model as maternal_half_siblings"),
    _R("step_siblings", _step_siblings, "c0", "c2",
       "children of two couples joined by a third mating (mating chain N_mu = 3)"),
    _R("avuncular", _avuncular, "sib1", "nephew", "i is the aunt or uncle, j the niece or nephew"),
    _R("half_avuncular", _half_avuncular, "sib1", "nephew"),
    _R("first_cousins", _first_cousins, "cousin1", "cousin2"),
    _R("half_first_cousins", _half_first_cousins, "cousin1", "cousin2"),
    _R("first_cousins_once_removed", _first_cousins_once_removed, "cousin1", "cousin2_child",
       "i is the older member: a parent of i and a grandparent of j are full siblings"),
    _R("second_cousins", _second_cousins, "second1", "second2"),
    _R("parents_of_mates", _parents_of_mates, "mother_a", "mother_b",
       "one parent of each of two people who mated"),
)}

#: Relations psgs registers that pathMgr cannot build, each with the reason a plan reports.
UNSUPPORTED_RELATIONS: dict[str, str] = {
    "unrelated": "a sampled relation (random pairs of one generation with no pedigree kinship), "
                 "not a pair on a pedigree",
    "random": "a sampled relation (random distinct pairs), not a pair on a pedigree",
    "all_pairs": "every pair of distinct members of a cohort, which mixes all relationships; "
                 "a path model expresses one relationship at a time",
}

#: Names that build, in registry order.
SUPPORTED_RELATIONS: tuple[str, ...] = tuple(RELATION_PEDIGREES)


def relation_pedigree(name: str) -> RelationPedigree:
    """The canonical pedigree entry for a psgs relation name (case-insensitive).

    Raises ``KeyError`` for a name psgs does not register, and
    :class:`~pathmgr.genetics.exprtree.Unsupported` (the ``not_applicable`` reason) for a
    registered one pathMgr cannot build.
    """
    from .exprtree import Unsupported  # local: keep this module a plain data table

    key = str(name).strip().lower()
    if key in UNSUPPORTED_RELATIONS:
        raise Unsupported(f"relation {name!r}: {UNSUPPORTED_RELATIONS[key]}")
    if key not in RELATION_PEDIGREES:
        raise KeyError(f"unknown relation {name!r}; pathMgr builds {sorted(RELATION_PEDIGREES)}")
    return RELATION_PEDIGREES[key]
