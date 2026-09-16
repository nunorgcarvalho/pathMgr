"""Covariance between relatives at assortative-mating equilibrium -- section 2.3 of the writeup.

The exact symbolic oracle for the relationship classes of ``relative_covariance.tex`` section 2.3.
Its job is to be a **third, independent leg** beside the writeup's closed forms
(:mod:`pathmgr.genetics.closed_forms`) and Monte-Carlo simulation in ``popstatgensim``, so that a
disagreement localizes instead of being ambiguous:

=========================================  ==================================================
disagreement                               diagnosis
=========================================  ==================================================
closed form vs this module                 algebra error in the writeup
this module vs simulation                  simulator bug, or a violated assumption
all three agree                            done
=========================================  ==================================================

Why this is not :func:`~pathmgr.genetics.pedigree.g_level_model`
---------------------------------------------------------------
Section 2.3 works **at equilibrium** and says so: it drops the ``(eq)`` superscript and lets
``V_A``, ``V_Y``, ``h^2``, ``rho_g`` and ``mu`` denote the equilibrium values. That makes the model
*stationary* -- every generation has the same ``V_A``, so the generation index disappears -- and a
stationary model is a different object from the one :mod:`~pathmgr.genetics.pedigree` builds, which
unrolls forward from a randomly-mating base and watches ``V_A`` grow.

The distinction is not cosmetic, and the module docstring of :mod:`~pathmgr.genetics.pedigree`
already flags the trap from the other side: ``((1 + rho_g)/2)^d`` is an **equilibrium-only** form,
false on a finite unroll, where the answer is a chained product of each generation's own
``rho_g``. So section 2.3's formulas cannot be checked against an unrolled model at all. They need
this one, where:

- every founder's genetic value carries ``V_A`` -- the equilibrium value, the same at every
  generation, including for a partner marrying in at generation 3;
- the segregation variance is ``V_K = V_A (1 - rho_g) / 2``, which is ``eq:g-seg-var``. On the
  unrolled model ``V_K`` is instead held at ``V_A(0)/2``; the two agree exactly at equilibrium,
  because ``V_A = V_A(0)/(1 - rho_g)`` is ``eq:VA-eq``, and that agreement is the sense in which
  this model *is* the other one's fixed point;
- assortment is one co-path per couple declared by the **correlation** ``rho_y``, so the engine
  derives each ``mu`` from the model's own variances and ``rho_g`` is never written down.

Why the co-paths are declared by correlation, and not to "fix" this into a raw mu
--------------------------------------------------------------------------------
The writeup's own verification script, ``figures/make_figures.py``, declares each co-path with a
hand-written raw coefficient ``mu = rho_y / (V_A + V_E)``. This module declares
``correlation=rho_y`` and lets the engine resolve ``mu`` from the model's own variances instead.
**Both are correct here, and the divergence is deliberate -- do not reconcile it.**

They agree only because this is an equilibrium model, where every individual's ``V_Y`` is the same
expression, so one hand-written ratio is right for every couple at once. That is a property of
equilibrium, not of the builder. :func:`equilibrium_g_level_model` walks an arbitrary
:class:`~pathmgr.genetics.pedigree.Pedigree`, and the moment anyone reuses it where the variances
differ between couples -- off equilibrium, or with a founder joining on a different scale -- a
hand-written ``mu`` is wrong by a power of ``V_Y`` while a declared correlation is still right.
pathMgr's own guidance prefers the bracketed correlation form for exactly this reason: a ``mu``
typed in by hand is right for precisely the variances it was computed against.

Nothing asserts that this is an equilibrium. It is one, and the engine shows it: ``Var[g] = V_A``
comes out for every individual in the pedigree, founders and descendants alike, without being
imposed. That self-consistency is the first thing
``tests/test_relative_covariance_section23.py`` checks, because it is what earns the name.

What is exact here and what is not
----------------------------------
This module computes the **exact** covariance implied by the path model -- the sum over every
Wright chain, not one path's contribution. The writeup's closed form is an approximation in one
specific way: ``Dominant-path`` keeps only the largest of the several paths joining two
individuals, which is a guaranteed lower bound for ``rho_y >= 0``. On the pedigrees of section 2.3
the dominant path turns out to be the *only* path and the two agree exactly, which is why the
comparison is a symbolic identity rather than a bound. On a pedigree with more routes it would not
be, and the difference would be the approximation's error -- a quantity worth looking at rather
than a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp

from ..core.model import Model
from ..core.ram import RAMEngine
from ..core.tracing import Decomposition, WrightTracer
from ..core.units import Units
from ..render.layout import Layout
from .closed_forms import MatingChain, PathProperties
from .pedigree import Pedigree, am_pedigree, block_layout

__all__ = [
    "RELATIONSHIP_CLASSES",
    "SCRIPT",
    "SCRIPT_CLASSES",
    "TABLE",
    "WRITEUP_TABLE_CLASSES",
    "EquilibriumModel",
    "EquilibriumParameters",
    "RelationshipClass",
    "RelativeOracle",
    "collateral_pedigree",
    "equilibrium_g_level_model",
    "in_law_pedigree",
    "path_example_pedigree",
    "SIBLING_LADDER",
    "class_caption",
    "class_figure",
    "relationship_class",
    "relationship_class_pedigree",
    "remated_individuals",
    "render_class",
    "render_sibling_ladder",
    "sib_chain_pedigree",
    "spouses_of_sibs_pedigree",
    "step_sib_pedigree",
]


# ======================================================================================
# the stationary (equilibrium) g-level model
# ======================================================================================
@dataclass
class EquilibriumParameters:
    """Symbol names for the equilibrium model. All four quantities are equilibrium values.

    Only names: the relations between them are not parameters, they are the content of the model.
    ``V_Y = V_A + V_E``, ``rho_g = rho_y h^2`` and ``V_K = V_A (1 - rho_g)/2`` are all derived from
    these three symbols, so there is no way to state a mutually inconsistent set.
    """

    additive_variance: str = "V_A"
    environmental_variance: str = "V_E"
    phenotypic_correlation: str = "rho_y"


@dataclass
class EquilibriumModel:
    """A pedigree with ``y = g + e`` on every individual, at assortative-mating equilibrium.

    The stationary counterpart of :class:`~pathmgr.genetics.pedigree.UnrolledModel`. Because
    nothing varies by generation there are no per-generation tuples here: ``V_A``, ``V_Y`` and
    ``rho_g`` are single expressions, which is the whole simplification equilibrium buys.
    """

    model: Model
    pedigree: Pedigree
    parameters: EquilibriumParameters
    #: equilibrium additive genetic variance
    V_A: sp.Symbol
    #: environmental variance, held fixed by the writeup's model
    V_E: sp.Symbol
    #: the phenotypic correlation between mates -- the one exogenous assortment parameter
    rho_y: sp.Symbol
    #: ``V_A + V_E``
    V_Y: sp.Expr
    #: ``rho_y V_A / V_Y`` -- **derived**, and also derivable from the engine
    rho_g: sp.Expr
    #: ``V_A (1 - rho_g) / 2``, i.e. ``eq:g-seg-var``
    V_K: sp.Expr
    #: ``V_A / V_Y``
    h2: sp.Expr

    # -- variable names ----------------------------------------------------------------
    def g(self, who: str) -> str:
        return f"g_{who}"

    def e(self, who: str) -> str:
        return f"e_{who}"

    def y(self, who: str) -> str:
        return f"y_{who}"

    def s(self, who: str) -> str:
        return f"s_{who}"

    # -- drawing -----------------------------------------------------------------------
    #: Block geometry, shared with :class:`~pathmgr.genetics.pedigree.UnrolledModel` through
    #: :func:`~pathmgr.genetics.pedigree.block_layout`. Read those numbers' docstring before
    #: changing them: they were found by counting edge crossings, not chosen by eye.
    BLOCK_HALF_WIDTH = 1.35
    BLOCK_HEIGHT = 1.7
    FLANK_HEIGHT = 1.7

    def layout(self, x_gap: float = 4.6, y_gap: float = 5.5) -> Layout:
        """Diagram coordinates: generations as rows, each individual a self-contained block.

        Delegates to :func:`~pathmgr.genetics.pedigree.block_layout`, so a section-2.3 figure has
        the identical measured, crossing-free geometry as an unrolled one rather than a second
        copy of the numbers.
        """
        return block_layout(self, x_gap=x_gap, y_gap=y_gap)

    # -- display bases -----------------------------------------------------------------
    @property
    def rho_g_symbol(self) -> sp.Symbol:
        """A display symbol ``rho_g``, for :meth:`compact`.

        Obtained through :meth:`Model.declare` rather than ``sp.Symbol`` for the same reason
        :attr:`UnrolledModel.V_P_symbols` is: a symbol rebuilt with different sympy assumptions
        does not compare equal to the model's, and ``subs`` against it silently does nothing.
        ``declare`` does not bump ``model.revision``, so asking for it never invalidates a cached
        ``Sigma``.
        """
        return self.model.declare("rho_g", real=True)

    @property
    def V_Y_symbol(self) -> sp.Symbol:
        """A display symbol ``V_Y``, for :meth:`compact`."""
        return self.model.declare("V_Y", positive=True)

    def definitions(self) -> dict[sp.Symbol, sp.Expr]:
        """What each display symbol stands for -- the inverse of :meth:`compact`.

        Substituting these into a compacted expression returns the original. That is how
        :meth:`compact` checks itself, and it is also what a caller needs in order to evaluate a
        compacted expression at numbers.
        """
        return {self.rho_g_symbol: self.rho_g, self.V_Y_symbol: self.V_Y}

    def compact(self, expression: sp.Expr, basis: str = "rho_g") -> sp.Expr:
        """Rewrite a result in the notation section 2.3 states its answers in.

        The engine works in the model's own symbols, ``(V_A, V_E, rho_y)``, so a covariance comes
        back with ``rho_g`` spelled out as ``rho_y V_A / (V_A + V_E)`` everywhere it appears --
        correct, and unreadable next to a table written in ``rho_g``. Two target bases:

        - ``"rho_g"`` (the default, and the table's notation): ``(V_A, rho_g, rho_y)``.
        - ``"V_Y"``: ``(V_A, V_Y, rho_y)``. The one place this is the better answer is the self
          pair, where ``Cov[y_X, y_X] = V_Y`` and the ``rho_g`` basis can only write that as
          ``rho_y V_A / rho_g``.

        **It verifies itself and cannot alter a value**, following
        :meth:`UnrolledModel.compact`: whatever comes out is substituted back through
        :meth:`definitions` and compared to the input, and a mismatch raises rather than returning
        a prettier wrong answer. Substituting *out* ``V_E`` is an exact change of variables, not a
        simplification, so unlike the unrolled case there is nothing here that can decline to
        shorten -- but the check costs little and this is the module whose output gets read off
        against a table by eye.
        """
        if basis not in ("rho_g", "V_Y"):
            raise ValueError(f"basis must be 'rho_g' or 'V_Y', got {basis!r}")
        expression = sp.sympify(expression)
        if basis == "rho_g":
            rho_g = self.rho_g_symbol
            # rho_g = rho_y V_A / (V_A + V_E)  <=>  V_E = V_A (rho_y - rho_g) / rho_g
            candidate = sp.simplify(
                expression.subs(self.V_E, self.V_A * (self.rho_y - rho_g) / rho_g)
            )
        else:
            V_Y = self.V_Y_symbol
            candidate = sp.simplify(expression.subs(self.V_E, V_Y - self.V_A))
        restored = sp.simplify(candidate.subs(self.definitions()) - expression)
        if restored != 0:
            raise ValueError(
                f"compaction to the {basis!r} basis changed the value; residual {restored}"
            )
        return sp.factor(candidate)


def equilibrium_g_level_model(
    pedigree: Pedigree,
    parameters: EquilibriumParameters | None = None,
    name: str | None = None,
) -> EquilibriumModel:
    """Build the ``fig:g-only`` construction over ``pedigree``, at equilibrium.

    Per individual: latent ``g`` and ``e``, observed ``y = g + e``, and ``V_E`` on ``e``'s own
    self-loop -- the environment appears only there, so ``Var[y] = V_A + V_E``, which is what
    ``fig:g-only`` draws. Founders take ``Var[g] = V_A`` whatever generation they join at.
    Everyone else takes ``eq:g-transmit``: two directed edges of ``1/2`` from the parents' genetic
    values, plus a disturbance ``s`` carrying ``eq:g-seg-var``.

    Assortment is **one co-path per couple**, declared by the correlation ``rho_y`` it induces.
    Declaring the correlation rather than a raw ``mu`` is what keeps this honest: the engine
    resolves ``mu = rho_y / V_Y`` from the model's own variances, so a ``V_Y`` typed in by hand
    cannot be wrong, and ``rho_g`` is derived rather than asserted anywhere.
    """
    parameters = parameters or EquilibriumParameters()
    model = Model(
        name or f"AM equilibrium, {len(pedigree.individuals)} individuals",
        units=Units.unstandardized(),
    )
    V_A = model.declare(parameters.additive_variance, positive=True)
    V_E = model.declare(parameters.environmental_variance, positive=True)
    rho_y = model.declare(parameters.phenotypic_correlation, real=True)

    V_Y = V_A + V_E
    rho_g = rho_y * V_A / V_Y
    # eq:g-seg-var. Equivalently V_A(0)/2 via eq:VA-eq -- see the module docstring on why the
    # unrolled model's constant V_K and this one are the same statement at the fixed point.
    V_K = V_A * (1 - rho_g) / 2

    for key, person in pedigree.individuals.items():
        model.add_var(f"g_{key}", latent=True, label=f"$g_{{{key}}}$")
        model.add_var(f"e_{key}", latent=True, label=f"$e_{{{key}}}$")
        model.add_var(f"y_{key}", label=f"$y_{{{key}}}$")
        model.add_path(f"g_{key}", f"y_{key}", 1)
        model.add_path(f"e_{key}", f"y_{key}", 1)
        model.add_variance(f"e_{key}", V_E)
        if person.is_founder:
            model.add_variance(f"g_{key}", V_A)
        else:
            model.add_var(f"s_{key}", latent=True, label=f"$g^{{\\perp}}_{{{key}}}$")
            model.add_variance(f"s_{key}", V_K)
            model.add_path(f"g_{person.maternal}", f"g_{key}", sp.Rational(1, 2))
            model.add_path(f"g_{person.paternal}", f"g_{key}", sp.Rational(1, 2))
            model.add_path(f"s_{key}", f"g_{key}", 1)

    for couple in pedigree.couples:
        model.add_copath(
            f"y_{couple.maternal}",
            f"y_{couple.paternal}",
            correlation=rho_y,
            process=couple.key,
        )

    return EquilibriumModel(
        model=model,
        pedigree=pedigree,
        parameters=parameters,
        V_A=V_A,
        V_E=V_E,
        rho_y=rho_y,
        V_Y=V_Y,
        rho_g=rho_g,
        V_K=V_K,
        h2=V_A / V_Y,
    )


# ======================================================================================
# the section 2.3 pedigrees
# ======================================================================================
def sib_chain_pedigree(n_matings: int) -> Pedigree:
    """``n_matings`` matings in a chain, with a child hanging off each. Keys ``p0..pN``, ``c0..``.

    The sibling rows of ``tab:relationship-classes`` are all this one pedigree. As its caption
    says, full, half, step and step-step siblings are *the same path with one further mating
    crossed each time*: the mating chain joining the two probands' outer parents runs at
    ``N_mu = 1, 2, 3, 4`` respectively, and the probands are ``c0`` and the last child.

    Parents ``p0 -- p1 -- ... -- pN`` are all founders in generation 0; couple ``i`` is
    ``(p_i, p_{i+1})`` and its child is ``c_i`` in generation 1.

    ``n_matings = 1`` is the one case that needs a word: full siblings are two children of *one*
    couple, and there is only one mating to hang them on, so that couple gets ``c0`` and ``c1``
    rather than one child each across two couples.

    >>> sib_chain_pedigree(3).describe().splitlines()[0]
    'Pedigree: 7 individuals, 3 couples'
    >>> sib_chain_pedigree(3).mating_distance("p0", "p3")
    3
    """
    if n_matings < 1:
        raise ValueError(f"need at least one mating, got {n_matings}")
    pedigree = Pedigree()
    parents = [pedigree.add(f"p{i}", 0, role="parent") for i in range(n_matings + 1)]
    couples = [pedigree.mate(parents[i], parents[i + 1]) for i in range(n_matings)]
    for i, couple in enumerate(couples):
        pedigree.add(f"c{i}", 1, couple.maternal, couple.paternal, role="child")
    if n_matings == 1:
        pedigree.add("c1", 1, couples[0].maternal, couples[0].paternal, role="child")
    return pedigree


def step_sib_pedigree() -> Pedigree:
    """``fig:step-sib``: four parents, three matings, one child each. Keys ``p0..p3``, ``c0..c2``.

    The figure exists to display the whole range of mating distances at once: each parent is
    ``N_mu = 0`` to themselves, ``1`` to their own mate, ``2`` to their mate's other mate, and
    ``3`` across the chain ``(p0, p3)`` -- while in the offspring generation every pair is
    ``N_mu = infinity``, since none of the children has mated and no chain of matings reaches from
    one to another. That last case is the one worth having a name for: it is a mating distance of
    infinity, and the covariance along that route is exactly zero rather than merely small.

    This is :func:`sib_chain_pedigree` at ``n_matings=3``; the figure's ``A, B, C, D / E, F, G``
    are ``p0, p1, p2, p3 / c0, c1, c2``.
    """
    return sib_chain_pedigree(3)


def collateral_pedigree() -> Pedigree:
    """Three generations of a monogamous AM lineage: the lineal and collateral rows.

    Parent--offspring, grandparent--grandchild, full siblings, avuncular and first cousins all come
    off this one pedigree, and so does parent--parent. It is
    :func:`~pathmgr.genetics.pedigree.am_pedigree` rather than a new builder, because that function
    already makes exactly this shape and a second copy of the logic would be one more thing to
    keep in step.

    Generation 0 is a founding couple; both of their children take an outside partner and have two
    children of their own. Keys are positional -- ``i0_0``, ``i1_2``, ``i2_3`` -- and the mapping
    from key pair to relationship class is what :data:`RELATIONSHIP_CLASSES` records.
    ``tests/test_relative_covariance_section23.py`` pins the structure this module relies on, so
    a change to ``am_pedigree``'s numbering cannot quietly re-label a row of the table.
    """
    return am_pedigree(2, children_per_couple=2, breeding_children=2)


def in_law_pedigree() -> Pedigree:
    """Two unrelated couples whose children marry: the *parents of a married couple* row.

    ``(p0, p1)`` have child ``x``; ``(p2, p3)`` have child ``z``; ``x`` and ``z`` mate. The
    probands are ``p0`` and ``p2`` -- two people with no common ancestor and no mating between
    them, whose genetic values nonetheless covary, because assortment on their children's
    phenotypes reaches back up to the causes. A bidirected edge in place of the co-path gives zero
    here, which makes this row a small, readable instance of the co-path's whole reason for
    existing.

    Note the chain digraph: the mating chain ``M(x, z)`` is a **sink** -- both lineal chains point
    down into it -- so ``N_o = 0`` and no transmission factor is removed from the exponent.
    """
    pedigree = Pedigree()
    for key in ("p0", "p1", "p2", "p3"):
        pedigree.add(key, 0, role="parent")
    first = pedigree.mate("p0", "p1")
    second = pedigree.mate("p2", "p3")
    pedigree.add("x", 1, first.maternal, first.paternal, role="married child")
    pedigree.add("z", 1, second.maternal, second.paternal, role="married child")
    pedigree.mate("x", "z")
    return pedigree


def spouses_of_sibs_pedigree() -> Pedigree:
    """Two people who each married one of a pair of full siblings. Keys ``m, p, a, b, ax, bx``.

    The minimal pedigree for the three-mating-chain class, and it exists to be **drawable**.
    :func:`relationship_class_pedigree` also carries this class, but at 21 individuals it is far
    too dense to render legibly, and a figure nobody can read is not a figure. Six individuals and
    three matings show the whole path:

        ``ax --- a <- m --- p -> b --- bx``

    read as ``M(ax,a), Lin(m,a), M(m,p), Lin(p,b), M(b,bx)``: mating, lineal, mating, lineal,
    mating. The middle chain is a source (``N_o = 2``, pointing down into both lineal chains) and
    the two outer ones are sinks (``N_o = 0``), so no cap on the number of mating chains can be
    assumed anywhere -- which is the point the class is kept for.

    The probands ``ax`` and ``bx`` are related by nothing at all in the IBD sense: no common
    ancestor, no mating between them, and three matings of separation. Their genetic values still
    covary, at ``V_A rho_g^2 (1 + rho_g)/2``, because assortment propagates back to the causes at
    each of the three matings. ``tests/test_relative_covariance_section23.py`` checks this pedigree
    against the comprehensive one, so the two cannot drift.
    """
    pedigree = Pedigree()
    for key in ("m", "p"):
        pedigree.add(key, 0, role="grandparent")
    for child in ("a", "b"):
        pedigree.add(child, 1, "m", "p", role="full sibling")
    for key in ("ax", "bx"):
        pedigree.add(key, 1, role="proband: married in")
    pedigree.mate("m", "p")
    pedigree.mate("a", "ax")
    pedigree.mate("b", "bx")
    return pedigree


def relationship_class_pedigree() -> Pedigree:
    """One pedigree exhibiting every relationship class at once -- the oracle's main workhorse.

    Five founders ``m -- p -- q -- r -- u`` in a mating chain of four matings, each mating with a
    child: ``a`` and ``b`` from ``(m,p)``, then ``h``, ``s``, ``t``. That single chain is what makes
    the whole generalized-sibling family visible in one picture, at ``N_mu = 1, 2, 3, 4``:
    ``(a,b)`` full, ``(a,h)`` half, ``(a,s)`` step, ``(a,t)`` step-step.

    Each of ``a, b, h, s`` then mates an unrelated outside partner (``ax, bx, hx, sx``) and has one
    child (``a_c, b_c, h_c, s_c``), which lifts the same family one generation into the cousin
    classes and supplies the avuncular and grandparent pairs. Separately ``(cx,cy)`` have a child
    ``cw`` who mates ``a``, giving the in-law classes.

    Modelled on ``PATH_CLS_FOUNDERS``/``PATH_CLS_KIDS``/``PATH_CLS_MATINGS`` in the writeup's own
    ``figures/make_figures.py``, generalized rather than copied, and extended in one direction: the
    fourth mating ``(r,u)`` and its child ``t`` are not in the script, and they are what give
    ``N_mu = 4``. That matters because step-step siblings will get no simulation leg at all -- too
    rare to sample at feasible ``N`` -- so this oracle is the only check that class will ever have.

    Note ``a`` has two partners (``ax`` and ``cw``), which is deliberate and is what puts the
    in-law classes on the same pedigree. The mating graph is still a forest, so
    ``No-mating-loops`` holds; :meth:`Pedigree.has_mating_loop` is asserted on it in the tests.
    """
    pedigree = Pedigree()
    for key in ("m", "p", "q", "r", "u"):
        pedigree.add(key, 0, role="mating chain")
    for key in ("cx", "cy"):
        pedigree.add(key, 0, role="in-law founder")
    # the generalized-sibling family: one child per mating along the chain
    for child, maternal, paternal in (
        ("a", "m", "p"),
        ("b", "m", "p"),
        ("h", "p", "q"),
        ("s", "q", "r"),
        ("t", "r", "u"),
    ):
        pedigree.add(child, 1, maternal, paternal, role="generalized sibling")
    for key in ("ax", "bx", "hx", "sx"):
        pedigree.add(key, 1, role="outside partner")
    pedigree.add("cw", 1, "cx", "cy", role="married-in child")
    for child, maternal, paternal in (
        ("a_c", "a", "ax"),
        ("b_c", "b", "bx"),
        ("h_c", "h", "hx"),
        ("s_c", "s", "sx"),
    ):
        pedigree.add(child, 2, maternal, paternal, role="cousin generation")
    for maternal, paternal in (
        ("m", "p"),
        ("p", "q"),
        ("q", "r"),
        ("r", "u"),
        ("a", "ax"),
        ("b", "bx"),
        ("h", "hx"),
        ("s", "sx"),
        ("cx", "cy"),
        ("a", "cw"),
    ):
        pedigree.mate(maternal, paternal)
    return pedigree


def path_example_pedigree() -> Pedigree:
    """``fig:path-example``: the worked example, whose path spans 3 lineal and 2 mating chains.

    Keys are the figure's own letters. Four generations, ``I J K L`` oldest; the traced path is

        ``P(A, B) = ( Lin(A,D), M(D,F), Lin(F,I), M(I,L), Lin(L,B) )``

    with ``N_lin = 2, 3, 1`` and the two mating chains at ``N_mu = 2`` (a sink, ``N_o = 0``) and
    ``N_mu = 3`` (a source, ``N_o = 2``). The greyed individuals of the figure -- ``M, N, O, P``
    and ``E`` -- are in the pedigree and matter: they are the other parent at each meiosis, and
    dropping them would turn their children into founders and change every variance downstream.

    This is the pedigree the acceptance criterion names, so the two values it must reproduce are
    worth writing down here::

        Cov[g_A, g_B] = V_A rho_g^2 rho_y ((1+rho_g)/2)^4 ((1+rho_y)/2)^2
        Cov[y_A, y_B] = V_A rho_g^2 rho_y ((1+rho_g)/2)^3 ((1+rho_y)/2)^3

    ``A`` is the oldest individual on its lineal chain, so it is a *source* and takes
    ``C_A = (1+rho_y)/(1+rho_g)``; ``B`` is the youngest on its own, a *sink*, and takes
    ``C_B = 1``. That single correction is the whole difference between the two lines.
    """
    pedigree = Pedigree()
    for key in ("I", "J", "K", "L"):
        pedigree.add(key, 0, role="founder")
    for key in ("A", "M", "N"):
        pedigree.add(key, 1, role="founder")
    pedigree.add("H", 1, "I", "J", role="child")
    pedigree.add("B", 1, "K", "L", role="proband")
    for key in ("O", "P"):
        pedigree.add(key, 2, role="founder")
    pedigree.add("C", 2, "A", "M", role="child")
    pedigree.add("G", 2, "H", "N", role="child")
    pedigree.add("E", 3, role="founder")
    pedigree.add("D", 3, "C", "O", role="child")
    pedigree.add("F", 3, "G", "P", role="child")
    for maternal, paternal in (
        ("I", "J"),
        ("J", "K"),
        ("K", "L"),
        ("A", "M"),
        ("H", "N"),
        ("C", "O"),
        ("G", "P"),
        ("D", "E"),
        ("E", "F"),
    ):
        pedigree.mate(maternal, paternal)
    return pedigree


# ======================================================================================
# the notebook-facing entry point
# ======================================================================================
class RelativeOracle:
    """Exact symbolic covariances between any two individuals of a pedigree, at AM equilibrium.

    The thin, stable surface a notebook imports. Build it from a pedigree and ask for a pair::

        oracle = RelativeOracle(step_sib_pedigree())
        oracle.cov_g("c0", "c2")            # step siblings, genetic
        oracle.cov_y("c0", "c2")            # ... and phenotypic
        print(oracle.decompose("c0", "c2")) # WHICH routes contribute, itemized

    Results come back in the ``(V_A, rho_g, rho_y)`` notation section 2.3 writes its answers in,
    which is also the basis a comparison against measured simulation values needs -- ``rho_g`` is
    a quantity ``popstatgensim`` reports, not one a notebook should have to reconstruct from
    ``V_A`` and ``V_E``. Pass ``compact=False`` for the model's own ``(V_A, V_E, rho_y)`` form.

    The engine is built lazily and the model is built once, because the symbolic ``Sigma`` is the
    expensive step and it is cached against ``model.revision``. Do not mutate
    :attr:`pedigree` after construction: the model is already built from it, and the two would
    silently disagree.
    """

    def __init__(
        self,
        pedigree: Pedigree,
        parameters: EquilibriumParameters | None = None,
        name: str | None = None,
    ) -> None:
        self.equilibrium = equilibrium_g_level_model(pedigree, parameters, name)
        self.pedigree = pedigree
        self._engine: RAMEngine | None = None
        self._tracer: WrightTracer | None = None

    # -- the pieces, for callers that want them ----------------------------------------
    @property
    def model(self) -> Model:
        return self.equilibrium.model

    @property
    def engine(self) -> RAMEngine:
        if self._engine is None:
            self._engine = RAMEngine(self.model)
        return self._engine

    @property
    def tracer(self) -> WrightTracer:
        if self._tracer is None:
            self._tracer = WrightTracer(self.model)
        return self._tracer

    @property
    def symbols(self) -> dict[str, sp.Expr]:
        """The symbols results are expressed in, by name -- for substituting measured values.

        Handing these out rather than letting a caller rebuild them is not a convenience. A
        ``sp.Symbol("V_A")`` built fresh carries different sympy assumptions from the model's
        declared ``V_A``, the two do not compare equal, and ``subs`` against the wrong one
        silently does nothing at all -- returning the unsubstituted expression, which looks like
        a result. :meth:`at` exists so a caller never has to touch this.
        """
        eq = self.equilibrium
        return {
            "V_A": eq.V_A,
            "V_E": eq.V_E,
            "rho_y": eq.rho_y,
            "rho_g": eq.rho_g_symbol,
            "V_Y": eq.V_Y_symbol,
        }

    # -- covariances -------------------------------------------------------------------
    def cov_g(self, a: str, b: str, compact: bool = True) -> sp.Expr:
        """``Cov[g_a, g_b]``, exactly. ``a == b`` gives ``Var[g_a]``, which is ``V_A``."""
        return self._finish(self.engine.cov(self._g(a), self._g(b)), compact)

    def cov_y(self, a: str, b: str, compact: bool = True) -> sp.Expr:
        """``Cov[y_a, y_b]``, exactly. ``a == b`` gives ``Var[y_a]``, which is ``V_Y``.

        The self pair is the one place the ``rho_g`` basis reads worse than the alternative:
        ``V_Y`` has to be written ``rho_y V_A / rho_g``. Ask
        ``oracle.equilibrium.compact(expr, basis="V_Y")`` for that one.
        """
        return self._finish(self.engine.cov(self._y(a), self._y(b)), compact)

    def cov_gy(self, a: str, b: str, compact: bool = True) -> sp.Expr:
        """``Cov[g_a, y_b]`` -- the mixed reading, which is not symmetric in ``a`` and ``b``.

        ``tab:g-only-cov`` tabulates both mixed cases for the mate pair and the parent--offspring
        pair, and they differ: a parent's *phenotype* predicts the genetic value their child got
        from the **other** parent, because assortment matched the two parents on phenotype, while a
        parent's genetic value does not predict the child's environment. So
        ``cov_gy(m, o) != cov_gy(o, m)``, and the argument order is load-bearing.
        """
        return self._finish(self.engine.cov(self._g(a), self._y(b)), compact)

    def decompose(self, a: str, b: str, level: str = "g") -> Decomposition:
        """The Wright chain decomposition of the pair's covariance: *which routes* contribute.

        The genuinely useful part for diagnosing a mismatch. A total that disagrees with a closed
        form says only that something is wrong; the itemized chains say where, and on these models
        they line up with the closed form's own structure -- the four chains of an in-law pair are
        exactly the four entry points that ``eq:chain-weight``'s binomial average is an average
        over.

        Left in the model's own symbols, uncompacted. A chain's value is a product of edge
        coefficients, and rewriting those into a different basis would misrepresent what the
        individual edges carry.
        """
        if level not in ("g", "y"):
            raise ValueError(f"level must be 'g' or 'y', got {level!r}")
        name = self._g if level == "g" else self._y
        return self.tracer.trace(name(a), name(b))

    def at(
        self,
        expression: sp.Expr,
        tolerance: float | None = 1e-9,
        **values: float,
    ) -> sp.Expr:
        """Evaluate a result at named values, e.g. ``oracle.at(expr, V_A=0.4, rho_y=0.3)``.

        Keys are the names of :attr:`symbols`. Substitution goes through the model's own symbol
        objects, which is the point -- see :attr:`symbols` for what goes wrong otherwise. An
        unknown name raises instead of being ignored, since a silently-dropped substitution
        returns something that still looks like an answer.

        **Over-determining is allowed and is the intended use.** ``rho_g`` and ``V_Y`` are derived
        from the others in the model, but a comparison against simulation wants the *measured*
        values fed in rather than recomputed: realized ``rho_g`` is not exactly ``rho_y h^2``,
        because the pairing mechanism is a rank-matching copula rather than a bivariate normal, and
        that deviation is a quantity worth reporting rather than hiding.

        **But an inconsistent over-determination raises**, which is what ``tolerance`` is for.
        Supplying ``V_Y`` alongside ``V_A`` and ``V_E`` states a relation the model holds as an
        identity -- ``V_Y = V_A + V_E``, with no covariance term, because ``GE-indep`` says
        ``Cov[g,e] = 0``. An empirically measured ``V_Y`` does *not* satisfy it: it picks up the
        realized ``Cov[g,e]``, which at ordinary sample sizes is small but not zero, and the
        resulting drift has been seen at ~1% in ``popstatgensim``'s own validation numbers -- large
        enough to swamp the effects being chased. Silently using whichever value happened to be
        passed would make the answer depend on an invisible choice, so instead:

        - ``tolerance`` (default ``1e-9``, i.e. essentially exact): the maximum *relative*
          disagreement tolerated in ``V_Y = V_A + V_E`` before this raises.
        - ``tolerance=None``: skip the check entirely -- "I know these are measured and mutually
          inconsistent, use exactly what I passed".

        ``rho_g`` is deliberately **not** checked against ``rho_y V_A / V_Y``. That relation is the
        one whose realized departure the comparison exists to measure, so enforcing it would defeat
        the purpose; ``V_Y = V_A + V_E`` is a different kind of statement, an identity of the model
        rather than a prediction about a sample.

        Worth knowing before worrying about any of this: in the default compact basis the only
        symbols that ever survive are ``V_A``, ``rho_g`` and ``rho_y`` -- ``V_Y`` and ``V_E`` never
        appear in a covariance at either level, for any class. (The one exception is the self pair
        read at the phenotypic level, which is ``V_Y`` and which you get by asking
        ``equilibrium.compact(..., basis="V_Y")``.) So passing ``V_Y`` usually cannot change an
        answer at all; the check is there for the case where you have gathered a set of measured
        numbers that do not hang together, which is worth learning about at the point of use.
        """
        known = self.symbols
        unknown = set(values) - set(known)
        if unknown:
            raise KeyError(f"unknown symbol name(s) {sorted(unknown)}; expected {sorted(known)}")
        if tolerance is not None:
            self._check_consistency(expression, values, tolerance)
        return sp.sympify(expression).subs({known[k]: sp.nsimplify(v) for k, v in values.items()})

    def _check_consistency(
        self, expression: sp.Expr, values: dict[str, float], tolerance: float
    ) -> None:
        """Raise if over-determined values contradict an identity of the model."""
        if not {"V_Y", "V_A", "V_E"} <= set(values):
            return
        stated, implied = float(values["V_Y"]), float(values["V_A"]) + float(values["V_E"])
        scale = max(abs(stated), abs(implied))
        if scale == 0 or abs(stated - implied) <= tolerance * scale:
            return
        appearing = sorted(str(s) for s in sp.sympify(expression).free_symbols)
        raise ValueError(
            f"inconsistent values: V_Y={stated!r} but V_A + V_E = {implied!r}, a relative "
            f"difference of {abs(stated - implied) / scale:.3%} against a tolerance of "
            f"{tolerance:.3%}. The model holds V_Y = V_A + V_E as an identity (GE-indep makes "
            f"Cov[g,e] zero), so a measured V_Y that misses it is carrying a realized Cov[g,e]. "
            f"This expression actually depends on {appearing}. Pass a looser tolerance= to allow "
            f"it, or tolerance=None to skip the check."
        )

    # -- structure ---------------------------------------------------------------------
    def relationship(self, a: str, b: str) -> str:
        """The pedigree's own name for the pair's relationship, by position.

        Beware what ``"unrelated"`` means here: no common ancestor and no mating between the two,
        which is a statement about **IBD sharing**, not about covariance. Under assortment a pair
        this calls unrelated can covary perfectly well -- generalized step-siblings are the
        standard case, related only by a mating chain joining their parents -- so never read this
        as "expect zero". :meth:`explain` says so where it comes up.
        """
        return self.pedigree.relationship(a, b)

    def mating_distance(self, a: str, b: str) -> float:
        """``N_mu(a, b)``, from the mating graph."""
        return self.pedigree.mating_distance(a, b)

    def lineal_distance(self, a: str, b: str) -> float:
        """``N_lin(a, b)``, from the meiosis graph."""
        return self.pedigree.lineal_distance(a, b)

    def explain(self, a: str, b: str) -> str:
        """One readable block: the relationship, both distances, both covariances, and the units.

        The self pair is reported in the ``V_Y`` basis, since ``Cov[y_X, y_X] = V_Y`` is the
        answer a reader wants there and ``rho_y V_A / rho_g`` is the same thing said badly.
        """
        name = self.relationship(a, b)
        cov_g = self.cov_g(a, b)
        cov_y = self.cov_y(a, b) if a != b else self.equilibrium.compact(
            self.engine.var(self._y(a)), basis="V_Y"
        )
        lines = [
            f"{a} -- {b}: {name}",
            f"  N_mu  = {self.mating_distance(a, b)}",
            f"  N_lin = {self.lineal_distance(a, b)}",
            f"  Cov[g_{a}, g_{b}] = {cov_g}",
            f"  Cov[y_{a}, y_{b}] = {cov_y}",
        ]
        if name == "unrelated" and sp.simplify(cov_g) != 0:
            lines.append(
                "  note: 'unrelated' is a statement about IBD -- no common ancestor and no "
                "mating between\n        these two -- and their covariance above is NOT zero. "
                "Assortment relates them\n        through a mating chain joining their ancestors."
            )
        lines.append(f"  units: {self.model.units}  (rho_g = {self.equilibrium.rho_g})")
        return "\n".join(lines)

    # -- internals ---------------------------------------------------------------------
    def _finish(self, expression: sp.Expr, compact: bool) -> sp.Expr:
        return self.equilibrium.compact(expression) if compact else sp.factor(expression)

    def _g(self, who: str) -> str:
        self._check(who)
        return self.equilibrium.g(who)

    def _y(self, who: str) -> str:
        self._check(who)
        return self.equilibrium.y(who)

    def _check(self, who: str) -> None:
        if who not in self.pedigree.individuals:
            raise KeyError(
                f"unknown individual {who!r}; pedigree has "
                f"{sorted(self.pedigree.individuals)}"
            )


# ======================================================================================
# tab:relationship-classes, as data
# ======================================================================================
#: Provenance tags for :attr:`RelationshipClass.sources`. Two authorities list relationship
#: classes and they do not list the same ones, so each row records which it came from -- that is
#: what makes :data:`RELATIONSHIP_CLASSES` demonstrably a **superset** of both rather than a third
#: list nobody can reconcile.
TABLE = "tab:relationship-classes"
SCRIPT = "make_figures.py"


@dataclass(frozen=True)
class RelationshipClass:
    """One row of ``tab:relationship-classes``: a pedigree, a pair, and the path's properties.

    The two halves are independent on purpose. ``pedigree``/``a``/``b`` are what the **engine**
    needs; ``path`` is what the writeup's **closed form** needs. Neither is derived from the
    other, so comparing them is a real test. The structural parts of ``path`` that a pedigree does
    determine -- each mating chain's ``N_mu`` -- are checked against it in the tests, which is what
    stops a typo in a record from turning into a matching pair of wrong answers.
    """

    name: str
    #: builds the pedigree this class is read off
    pedigree: object
    a: str
    b: str
    path: PathProperties
    #: why this pair, in the words of the table or the figure it comes from
    note: str = ""
    #: which of the two authorities lists this class -- see :data:`WRITEUP_TABLE_CLASSES`
    sources: tuple[str, ...] = (TABLE, SCRIPT)
    #: the name ``make_figures.py`` uses, where it differs from the writeup's
    script_name: str = ""
    #: a SMALLER pedigree carrying the same class, for drawing. ``None`` means
    #: :attr:`pedigree` is already drawable.
    #:
    #: Only ``spouses of sibs`` needs one: its class pedigree is the 21-individual
    #: :func:`relationship_class_pedigree`, which computes fine and cannot be rendered legibly.
    #: Recording the substitution here rather than inside a figure script makes it explicit and
    #: testable -- the two pedigrees are checked against each other, so a figure cannot quietly
    #: show a different model from the one the oracle queried.
    drawable: object | None = None

    def build(self) -> Pedigree:
        return self.pedigree()  # type: ignore[operator]

    def build_drawable(self) -> Pedigree:
        """The pedigree to DRAW for this class -- :attr:`drawable` if set, else :attr:`pedigree`."""
        builder = self.drawable or self.pedigree
        return builder()  # type: ignore[operator]

    def oracle(self) -> RelativeOracle:
        return RelativeOracle(self.build(), name=self.name)

    @property
    def in_writeup_table(self) -> bool:
        """Is this one of ``tab:relationship-classes``' eleven rows?"""
        return TABLE in self.sources


#: The eleven rows of ``tab:relationship-classes``, in the table's order.
#:
#: ``self`` is the degenerate row -- there is no path, so no proband correction applies and
#: ``Cov[y_X, y_X]`` is simply ``V_Y``; it carries ``position_* = "none"`` to say so, and
#: :func:`~pathmgr.genetics.closed_forms.cov_phenotypic` refuses it rather than returning a wrong
#: ``C^2 V_A``.
#:
#: Two rows coincide with two others and it is worth knowing they do not arrive the same way: full
#: siblings match parent--offspring, and avuncular matches grandparent--grandchild, but each pair
#: comes from a different branch of ``eq:chain-weight-cases`` -- so a bug that collapsed the
#: branches would still reproduce both numbers.
RELATIONSHIP_CLASSES: tuple[RelationshipClass, ...] = (
    RelationshipClass(
        "self",
        collateral_pedigree,
        "i0_0",
        "i0_0",
        PathProperties(n_lineal=0, position_a="none", position_b="none"),
        "no path at all; Cov[g] = V_A and Cov[y] = V_Y",
        sources=(TABLE,),
    ),
    RelationshipClass(
        "parent-parent",
        collateral_pedigree,
        "i0_0",
        "i0_1",
        PathProperties(
            n_lineal=0,
            mating_chains=(MatingChain(N_mu=1, N_o=0),),
            position_a="terminal-mating",
            position_b="terminal-mating",
        ),
        "a mated pair: one mating chain and no lineal chain, so both probands are terminal",
        script_name="mates",
    ),
    RelationshipClass(
        "parent-offspring",
        collateral_pedigree,
        "i0_0",
        "i1_0",
        PathProperties(n_lineal=1, position_a="source", position_b="sink"),
        "one lineal chain, no mating chain",
    ),
    RelationshipClass(
        "grandparent-grandchild",
        collateral_pedigree,
        "i0_0",
        "i2_0",
        PathProperties(n_lineal=2, position_a="source", position_b="sink"),
        "the same path, one meiosis longer",
        script_name="grandparent",
    ),
    RelationshipClass(
        "full siblings",
        lambda: sib_chain_pedigree(1),
        "c0",
        "c1",
        PathProperties(
            n_lineal=2,
            mating_chains=(MatingChain(N_mu=1, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "N_mu = 1: two children of one couple",
        script_name="full sibs",
    ),
    RelationshipClass(
        "avuncular",
        collateral_pedigree,
        "i1_1",
        "i2_0",
        PathProperties(
            n_lineal=3,
            mating_chains=(MatingChain(N_mu=1, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "full siblings plus one meiosis down one side",
        script_name="uncle-nephew",
    ),
    RelationshipClass(
        "first cousins",
        collateral_pedigree,
        "i2_0",
        "i2_2",
        PathProperties(
            n_lineal=4,
            mating_chains=(MatingChain(N_mu=1, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "full siblings plus one meiosis down each side",
    ),
    RelationshipClass(
        "half siblings",
        lambda: sib_chain_pedigree(2),
        "c0",
        "c1",
        PathProperties(
            n_lineal=2,
            mating_chains=(MatingChain(N_mu=2, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "N_mu = 2: Nagylaki's half-sibling multiplier",
        script_name="half sibs",
    ),
    RelationshipClass(
        "step siblings",
        lambda: sib_chain_pedigree(3),
        "c0",
        "c2",
        PathProperties(
            n_lineal=2,
            mating_chains=(MatingChain(N_mu=3, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "N_mu = 3: fig:step-sib, the two outer children",
        script_name="step sibs",
    ),
    RelationshipClass(
        "step-step siblings",
        lambda: sib_chain_pedigree(4),
        "c0",
        "c3",
        PathProperties(
            n_lineal=2,
            mating_chains=(MatingChain(N_mu=4, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "N_mu = 4: one further mating again; NO simulation leg will exist for this class",
        sources=(TABLE,),
    ),
    RelationshipClass(
        "parents of a married couple",
        in_law_pedigree,
        "p0",
        "p2",
        PathProperties(
            n_lineal=2,
            mating_chains=(MatingChain(N_mu=1, N_o=0),),
            position_a="source",
            position_b="source",
        ),
        "the mating chain is a sink here, so N_o = 0 and no transmission factor is removed",
        script_name="co-parents-in-law",
    ),
    # ---- classes make_figures.py checks that tab:relationship-classes does not list ----------
    RelationshipClass(
        "half cousins",
        relationship_class_pedigree,
        "a_c",
        "h_c",
        PathProperties(
            n_lineal=4,
            mating_chains=(MatingChain(N_mu=2, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "half siblings lifted one generation: the N_mu = 2 chain with two more meioses",
        sources=(SCRIPT,),
    ),
    RelationshipClass(
        "step cousins",
        relationship_class_pedigree,
        "a_c",
        "s_c",
        PathProperties(
            n_lineal=4,
            mating_chains=(MatingChain(N_mu=3, N_o=2),),
            position_a="sink",
            position_b="sink",
        ),
        "step siblings lifted one generation",
        sources=(SCRIPT,),
    ),
    RelationshipClass(
        "step-child",
        relationship_class_pedigree,
        "m",
        "h",
        PathProperties(
            n_lineal=1,
            mating_chains=(MatingChain(N_mu=2, N_o=1),),
            position_a="terminal-mating",
            position_b="sink",
        ),
        "the only class here with N_o = 1 -- a mating chain entered from a pair on one side "
        "and a single descendant on the other",
        sources=(SCRIPT,),
    ),
    RelationshipClass(
        "mother-in-law",
        relationship_class_pedigree,
        "ax",
        "m",
        PathProperties(
            n_lineal=1,
            mating_chains=(MatingChain(N_mu=1, N_o=0),),
            position_a="terminal-mating",
            position_b="source",
        ),
        "a proband on a terminal mating chain paired with one at the old end of a lineal chain: "
        "the two non-trivial proband corrections at once",
        sources=(SCRIPT,),
    ),
    RelationshipClass(
        "spouses of sibs",
        relationship_class_pedigree,
        "ax",
        "bx",
        PathProperties(
            n_lineal=2,
            mating_chains=(
                MatingChain(N_mu=1, N_o=0),
                MatingChain(N_mu=1, N_o=2),
                MatingChain(N_mu=1, N_o=0),
            ),
            position_a="terminal-mating",
            position_b="terminal-mating",
        ),
        drawable=spouses_of_sibs_pedigree,
        note="THREE mating chains. The concrete evidence that nothing caps the chain count (D-0010): "
        "two people who married a pair of full siblings, connected by mating-lineal-mating-"
        "lineal-mating. Any cap belongs in a simulator's path search, never in the symbolic "
        "oracle -- so this row exists to fail loudly if one is ever introduced.",
        sources=(SCRIPT,),
    ),
)


#: The eleven rows of ``tab:relationship-classes`` -- the writeup's own set.
WRITEUP_TABLE_CLASSES: tuple[RelationshipClass, ...] = tuple(
    c for c in RELATIONSHIP_CLASSES if TABLE in c.sources
)

#: The fourteen classes ``make_figures.py`` asserts, under this module's names. Nine of them are
#: also rows of ``tab:relationship-classes`` (``script_name`` records where the two differ); the
#: other five are the script's own extras. The script does **not** cover ``self`` or ``step-step
#: siblings``, which is why :data:`RELATIONSHIP_CLASSES` is a strict superset of both sets rather
#: than either one of them.
SCRIPT_CLASSES: tuple[RelationshipClass, ...] = tuple(
    c for c in RELATIONSHIP_CLASSES if SCRIPT in c.sources
)


#: The four classes that are ONE pedigree gaining a mating each time, in that order.
#:
#: ``tab:relationship-classes``' caption is explicit that these are the same path with one further
#: mating crossed each time, and drawn as a ladder that is visible: consecutive panels differ by
#: exactly one mating while the probands stay put. Drawn as four separate figures it is not.
SIBLING_LADDER: tuple[str, ...] = (
    "full siblings",
    "half siblings",
    "step siblings",
    "step-step siblings",
)


def _latex_prose(text: str) -> str:
    r"""Prose, made safe for a caption -- which is rendered ENTIRELY as math.

    Both back ends wrap the whole caption in ``$...$``: matplotlib's mathtext needs it, and the
    TikZ caption is a math node. So a caption is not a place for plain text. Math mode discards
    ordinary spaces and reads ``**`` as a double superscript, which is how a first attempt at these
    captions rendered "spouses of sibs" as ``spousesofsibs`` and ``rho_g**2`` as ``rho_g * *2``.
    Wrapping the words in ``\mathrm`` and spacing them with ``\;`` survives both back ends.
    """
    return r"\;".join(rf"\mathrm{{{word}}}" for word in text.split())


def remated_individuals(pedigree: Pedigree) -> tuple[str, ...]:
    """Individuals with more than one partner, sorted. **Why a class is rare.**

    Each re-mated individual is a person who formed a second union, so a class needing ``k`` of
    them has a population frequency scaling like the ``k``-th power of the re-mating rate. Across
    the sibling ladder the count runs 0, 1, 2, 3 -- which is the whole explanation of why the
    classes get progressively harder to observe, and why step-step siblings are too rare to sample
    at feasible ``N`` and will never have a simulation leg.

    Put in the captions because it turns "this class is rare" from an assertion into something the
    reader can count off the diagram.
    """
    return tuple(sorted(k for k in pedigree.individuals if len(pedigree.partners_of(k)) > 1))


def _probands_for(entry: RelationshipClass, pedigree: Pedigree) -> tuple[str, str]:
    """The pair to name in a caption, mapped onto the DRAWN pedigree.

    For every class but one the drawn pedigree is the class pedigree and the probands carry over
    unchanged. ``spouses of sibs`` is drawn on its own minimal pedigree, which happens to use the
    same proband keys -- checked here rather than assumed, because a key that silently did not
    exist would caption the figure with the wrong pair.
    """
    for who in (entry.a, entry.b):
        if who not in pedigree.individuals:
            raise KeyError(
                f"class {entry.name!r} names proband {who!r}, which is not in the pedigree it is "
                f"drawn on ({sorted(pedigree.individuals)})"
            )
    return entry.a, entry.b


def class_caption(name: str) -> str:
    r"""A caption for one relationship class: what it is, its path, and its covariance.

    Two LaTeX lines. The first names the class, the mating chains' ``(N_mu, N_o)``, and how many
    re-mated individuals the topology needs -- see :func:`remated_individuals`, which is the
    frequency argument made countable. The second gives ``Cov[g_A, g_B]``.

    Everything is **read rather than written**. The covariance comes from the oracle, so a caption
    cannot disagree with what the model implies. ``N_mu`` is measured on the drawn pedigree. The
    re-mating count is measured too. If a figure's topology ever stopped matching its declared
    class, the caption would say so instead of repeating the claim.

    Returned as two lines separated by ``\n``; both back ends split on it, since mathtext has no
    ``\\`` line break.
    """
    entry = relationship_class(name)
    pedigree = entry.build_drawable()
    oracle = RelativeOracle(pedigree, name=name)
    a, b = _probands_for(entry, pedigree)

    chains = r",\;".join(rf"({c.N_mu},\,{c.N_o})" for c in entry.path.mating_chains) or r"\mathrm{none}"
    remated = len(remated_individuals(pedigree))
    head = (
        rf"{_latex_prose(name)}\quad (N_\mu,\,N_o) = {chains}"
        rf"\quad {remated}\;{_latex_prose('re-mated')}"
    )
    tail = rf"\mathrm{{Cov}}[g_{{{a}}},\, g_{{{b}}}] = {sp.latex(oracle.cov_g(a, b))}"
    return f"{head}\n{tail}"


def class_figure(name: str):
    """``(model, layout, caption)`` for one class -- the single source both outputs use.

    :func:`render_class` draws it and ``examples/make_figures.py`` writes it to files, and both go
    through here so a committed ``.png`` cannot depict something different from what a live call
    renders.
    """
    entry = relationship_class(name)
    oracle = RelativeOracle(entry.build_drawable(), name=name)
    return oracle.model, oracle.equilibrium.layout(), class_caption(name)


def render_class(name: str, ax=None, style=None, caption: bool = True, legend: bool = False):
    """Draw one relationship class, onto ``ax`` if given. Returns the Axes.

    The entry point a notebook should use in preference to a committed image::

        import matplotlib.pyplot as plt
        from pathmgr.genetics import render_class
        figure, axes = plt.subplots(figsize=(9, 7))
        render_class("half siblings", ax=axes)

    Keyed by the **writeup's own class name**, the same string
    :data:`RELATIONSHIP_CLASSES` and the oracle use -- there is deliberately no separate
    vocabulary for figures.

    Why a call rather than a file: a static image of a pedigree is the same class of artefact as a
    hand-typed table. It agrees with the model until it quietly does not. Generated at execution
    time from the same object the oracle queried, it cannot drift. (``examples/make_figures.py``
    still writes files, for pathMgr's own documentation and for a LaTeX ``\\input``; those go
    through :func:`class_figure` too, so the two cannot disagree.)

    ``ax.figure`` is the Figure, if a standalone one is wanted. Variances are hidden by default:
    the classes differ by *topology*, which is what a reader compares between panels, and the
    surrounding variances are context. matplotlib is imported here rather than at module scope, so
    ``import pathmgr`` still needs no drawing dependency.
    """
    from ..render import DiagramStyle, draw_on_axes

    model, layout, text = class_figure(name)
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(10, 8))
    draw_on_axes(
        model,
        ax,
        layout=layout,
        style=style or DiagramStyle(show_variances=False),
        caption=text if caption else None,
        legend=legend,
    )
    return ax


def render_sibling_ladder(axes=None, style=None, caption: bool = True, legend: bool = False):
    """Draw the four sibling classes as a ladder, on shared limits. Returns the four Axes.

    The point of the ladder is that the four rows are one pedigree gaining a mating each time, and
    that only reads if the panels are comparable -- so the axis limits are **unified across all
    four** after drawing. Without that, matplotlib scales each panel to its own contents and the
    growing chain looks like four unrelated diagrams at four different zoom levels, which loses
    exactly what ``tab:relationship-classes``' caption is pointing at.

    Pass four Axes to place them yourself, or let it build a row::

        axes = render_sibling_ladder()
        axes[0].figure.savefig("ladder.png")

    Only ``legend=True`` on the first panel would be usual; it is applied to every panel given, so
    pass ``legend=False`` and draw one key yourself for a tidy row.
    """
    if axes is None:
        import matplotlib.pyplot as plt

        _, axes = plt.subplots(1, len(SIBLING_LADDER), figsize=(7 * len(SIBLING_LADDER), 8))
    axes = list(axes)
    if len(axes) != len(SIBLING_LADDER):
        raise ValueError(f"need {len(SIBLING_LADDER)} axes for the ladder, got {len(axes)}")

    for ax, name in zip(axes, SIBLING_LADDER):
        render_class(name, ax=ax, style=style, caption=caption, legend=legend)

    # one set of limits for all four, so the ladder is comparable panel to panel
    x_lo = min(ax.get_xlim()[0] for ax in axes)
    x_hi = max(ax.get_xlim()[1] for ax in axes)
    y_lo = min(ax.get_ylim()[0] for ax in axes)
    y_hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
    return axes


def relationship_class(name: str) -> RelationshipClass:
    """Look a row of :data:`RELATIONSHIP_CLASSES` up by name."""
    for entry in RELATIONSHIP_CLASSES:
        if entry.name == name:
            return entry
    raise KeyError(f"unknown class {name!r}; have {[c.name for c in RELATIONSHIP_CLASSES]}")
