"""The writeup's closed-form covariance formulas, restated as code.

This module is a **transcription of an external claim**, not a pathMgr computation. Everything
here comes from section 2.3 of ``relative_covariance.tex``
(``popstatgenwriteups/writeups/statistical_genetics/relative_covariance/``), which derives the
covariance between two relatives at assortative-mating equilibrium as a product of properties of
the *path* joining them.

Why it is a separate module
---------------------------
The point of having these formulas in the package at all is to compare them against what the
engine derives from a path model, in :mod:`pathmgr.genetics.relatives`. That comparison is only
worth anything while the two sides are **independent**: nothing here may import the engine, read a
:class:`~pathmgr.core.model.Model`, or consult :mod:`~pathmgr.genetics.relatives`. These are
hand-transcribed algebraic expressions in free symbols, and they must stay that way. If a future
change makes one side call the other, the test suite will still pass and will no longer be
checking anything.

Equally: when the two sides disagree, **this module is the suspect and the engine is the oracle**
-- the whole reason the comparison exists is that a hand-derived formula can carry an algebra slip.
Do not "fix" a disagreement by editing the engine's answer into the formula here.

The framework in brief
----------------------
A path :math:`\\mathcal{P}(A,B)` alternates **lineal chains** (runs of parent-to-offspring
meioses) with **mating chains** (runs of matings). Writing :math:`i` over the lineal chains and
:math:`j` over the mating chains, ``eq:path-product`` is

.. math::
    \\Cov[g_A, g_B] = V_A \\left(\\frac{1+\\rho_g}{2}\\right)^{\\sum_i N_{L_i} - \\sum_j N_{o_j}}
    \\prod_j w_j

where :math:`N_{L_i}` is a lineal chain's length in meioses, :math:`N_{o_j}` is a mating chain's
out-degree in the *chain digraph* (how many lineal chains it points down into, 0, 1 or 2), and
:math:`w_j` is the mating chain's weight, ``eq:chain-weight``.

The two subtractions in that exponent are the part worth stating out loud. Each lineal chain
contributes one transmission factor per meiosis, but where a lineal chain *descends out of* a
mating chain, the mating chain's own weight already accounts for that first step -- so each
out-edge removes one factor. Getting this wrong is invisible at :math:`N_o = 0` and off by a
factor of :math:`(1+\\rho_g)/2` per out-edge everywhere else.

Phenotypes come from ``eq:path-product-pheno``: a per-proband correction
``eq:proband-correction`` that depends only on where that proband sits in the path.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

__all__ = [
    "CORRECTIONS",
    "MatingChain",
    "PathProperties",
    "chain_correlation",
    "chain_weight",
    "chain_weight_cases",
    "cov_genetic",
    "cov_phenotypic",
    "proband_correction",
    "shared_entry_points",
]


# ======================================================================================
# a single chain
# ======================================================================================
def chain_correlation(N_mu: int, rho_g: sp.Expr, rho_y: sp.Expr) -> sp.Expr:
    """``c(N_mu)``: the genetic correlation across a mating chain of ``N_mu`` matings.

    From ``eq:chain-g``, divided through by ``V_A``. The ``N_mu = 0`` case is **not** the
    ``N_mu >= 1`` formula evaluated at zero: an individual's genetic value correlates with itself
    at 1, not at ``rho_g / rho_y``. The writeup flags this as the one place the general mating-chain
    formula does not extend to ``X = Y``, and ``eq:chain-weight`` relies on the distinction --
    ``c(0)`` is what puts the ``1`` in the full-sibling and half-sibling weights.
    """
    if N_mu < 0:
        raise ValueError(f"N_mu must be non-negative, got {N_mu}")
    if N_mu == 0:
        return sp.Integer(1)
    return rho_g * rho_y ** (N_mu - 1)


def chain_weight(N_mu: int, N_o: int, rho_g: sp.Expr, rho_y: sp.Expr) -> sp.Expr:
    """``eq:chain-weight``: a mating chain's weight ``w_j``, as the binomial sum, verbatim.

    The weight averages ``c`` over the path's possible **entry points** into the chain. An
    in-edge reaches the chain at a single individual; an out-edge reaches a *mate pair*, because
    the framework requires a mating chain with an out-edge to contain both parents of the
    second-oldest individual of the lineal chain it points to. So each out-edge doubles the number
    of entry points, and ``n`` counts how many of the ``N_o`` out-edges are entered at the end
    nearer the far side of the chain -- which shortens the effective mating distance to
    ``|N_mu - n|``.

    The absolute value is load-bearing: when ``n`` exceeds ``N_mu`` the two entry points have
    crossed past each other on the chain, and the distance between them is counted the other way
    round.

    This is the definition; :func:`chain_weight_cases` is the expanded form the writeup tabulates,
    and ``tests/test_relative_covariance_section23.py`` holds the two together.
    """
    if N_o not in (0, 1, 2):
        raise ValueError(f"a chain digraph gives N_o in {{0, 1, 2}}, got {N_o}")
    total = sum(
        sp.binomial(N_o, n) * chain_correlation(abs(N_mu - n), rho_g, rho_y)
        for n in range(N_o + 1)
    )
    return sp.together(total / sp.Integer(2) ** N_o)


def shared_entry_points(N_mu: int, N_o: int) -> int:
    """``N_S``: how many entry points the two adjacent lineal chains share.

    The writeup's second parameterization of :func:`chain_weight`, which is what names the
    relationship classes. With both edges out-edges (``N_o = 2``, a source mating chain) the two
    second-oldest individuals are *generalized siblings*: ``N_S = 2`` full, ``N_S = 1`` half,
    ``N_S = 0`` generalized step. A chain of ``N_mu`` matings entered from both ends shares
    ``max(0, N_o + 1 - N_mu)`` of its ``N_o + 1`` entry points.
    """
    if N_o not in (0, 1, 2):
        raise ValueError(f"a chain digraph gives N_o in {{0, 1, 2}}, got {N_o}")
    return max(0, N_o + 1 - N_mu)


def chain_weight_cases(N_mu: int, N_o: int, rho_g: sp.Expr, rho_y: sp.Expr) -> sp.Expr:
    """``eq:chain-weight-cases``: the same weight, written by ``N_S`` instead of as a sum.

    Three cases. ``N_S = 2`` (full siblings) is ``(1+rho_g)/2``; ``N_S = 1`` (half siblings) is
    Nagylaki's half-sibling multiplier; ``N_S = 0`` is the sum expanded under
    ``N_mu >= N_o + 1``, which is exactly the condition that no term of the sum reaches ``c(0)``.

    Only the ``N_S = 0`` branch is a genuine closed form -- the other two are the two ways the
    sum can pick up a ``c(0)`` term, and they are tabulated because they are the two that name a
    familiar relationship.

    **The first two branches hold only for a source mating chain (``N_o = 2``), and this
    function refuses to extrapolate them.** The writeup introduces ``N_S`` by way of the source
    case -- "in the case where the mating chain is a source, so that both of its edges are
    out-edges, the two second-oldest individuals are generalized siblings" -- and then prints the
    three cases as though they were a general reparameterization of :func:`chain_weight`. For
    ``N_S = 0`` they are, at every ``N_o``. For ``N_S >= 1`` they are not: the single
    configuration ``N_mu = 1, N_o = 1`` has ``N_S = 1`` by the entry-point count, and the
    half-sibling branch gives ``(1 + 2 rho_g + rho_g rho_y)/4`` where the defining sum gives
    ``(1 + rho_g)/2`` -- a difference of ``(1 - rho_g rho_y)/4``, which is not small.

    That corner is **known on the writeup's side**, not a defect found here: the accompanying
    ``figures/make_figures.py`` excludes the same cell from its own equivalence check, on the
    grounds that ``N_mu = N_o = 1`` is a meiosis absorbed into a lineal chain and so does not arise
    as a distinct path. What remains is only that the ``.tex`` does not state the restriction where
    it prints the cases. No row of ``tab:relationship-classes`` is affected -- every row has
    ``N_o`` of 0 or 2.

    Either way :func:`chain_weight` is the definition and the form to trust, and the two readings
    agree on the value: ``tests/test_relative_covariance_section23.py`` shows that a path which
    *does* cross an ``N_o = 1`` chain reproduces the engine's grandparent--grandchild covariance
    with the sum's weight and not with the branch's.

    Raising here rather than returning the branch's value is the point: a silent wrong answer in
    this corner would look like a finding about the engine.
    """
    N_S = shared_entry_points(N_mu, N_o)
    if N_S >= 1 and N_o != 2:
        raise ValueError(
            f"eq:chain-weight-cases states its N_S >= 1 branches for a source mating chain "
            f"(N_o = 2); at N_mu={N_mu}, N_o={N_o} (N_S={N_S}) they disagree with the defining "
            f"sum of eq:chain-weight by (1 - rho_g rho_y)/4. Use chain_weight() -- it is the "
            f"definition, and the engine agrees with it."
        )
    if N_S == 2:
        return (1 + rho_g) / 2
    if N_S == 1:
        return (1 + 2 * rho_g + rho_g * rho_y) / 4
    return rho_g * rho_y ** (N_mu - 1 - N_o) * ((1 + rho_y) / 2) ** N_o


# ======================================================================================
# a whole path
# ======================================================================================
@dataclass(frozen=True)
class MatingChain:
    """One mating chain of a path: its length in matings, and its out-degree in the chain digraph.

    ``N_o`` is a property of the chain's position in the *path*, not of the pedigree: it counts the
    lineal chains this mating chain points down into. A source mating chain (the oldest chain in
    the path) has ``N_o = 2``, a sink has ``N_o = 0``.
    """

    N_mu: int
    N_o: int

    def __post_init__(self) -> None:
        if self.N_mu < 1:
            raise ValueError(f"a mating chain crosses at least one mating, got N_mu={self.N_mu}")
        if self.N_o not in (0, 1, 2):
            raise ValueError(f"a chain digraph gives N_o in {{0, 1, 2}}, got {self.N_o}")

    def weight(self, rho_g: sp.Expr, rho_y: sp.Expr) -> sp.Expr:
        return chain_weight(self.N_mu, self.N_o, rho_g, rho_y)


#: The three positions a proband can occupy in a path, per ``eq:proband-correction``. ``"none"``
#: is the degenerate self-pair, which has no path at all.
CORRECTIONS = ("sink", "source", "terminal-mating", "none")


def proband_correction(position: str, rho_g: sp.Expr, rho_y: sp.Expr) -> sp.Expr:
    """``eq:proband-correction``: ``C_X``, for reading proband ``X`` at its phenotype.

    The rule behind all three cases is one rule: switching a proband from its genetic to its
    phenotypic value replaces ``rho_g`` by ``rho_y`` in *that proband's own* mating and meiosis
    edges, and each case is what that comes to given where the proband sits.

    - ``"sink"`` -- youngest on its lineal chain, so it has no edge of its own to rewrite: ``1``.
    - ``"source"`` -- oldest on its lineal chain, so its one transmission factor changes.
    - ``"terminal-mating"`` -- no lineal chain at all, only a mating edge, so ``rho_g -> rho_y``
      outright, which is a factor of ``1 / h^2``.
    """
    if position not in CORRECTIONS:
        raise ValueError(f"position must be one of {CORRECTIONS}, got {position!r}")
    if position in ("sink", "none"):
        return sp.Integer(1)
    if position == "source":
        return (1 + rho_y) / (1 + rho_g)
    return rho_y / rho_g


@dataclass(frozen=True)
class PathProperties:
    """Everything ``eq:path-product`` needs about a path, and nothing about the pedigree.

    Deliberately not derived from a :class:`~pathmgr.genetics.pedigree.Pedigree`. Finding the path
    between two individuals needs the ``Dominant-path`` approximation -- there is never a unique
    path once the pedigree is read far enough back, and the formulas apply to the largest one --
    so which path to use is a modelling choice, stated here rather than guessed. The structural
    parts that *are* unambiguous (a mating chain's ``N_mu``, a lineal chain's ``N_lin``) are
    checked against the pedigree in the tests, so a mis-stated record cannot pass quietly.
    """

    #: ``sum_i N_Lin_i`` -- total meioses across the path's lineal chains
    n_lineal: int
    #: the path's mating chains, in any order
    mating_chains: tuple[MatingChain, ...] = ()
    #: where each proband sits, for ``eq:proband-correction``
    position_a: str = "sink"
    position_b: str = "sink"

    def __post_init__(self) -> None:
        if self.n_lineal < 0:
            raise ValueError(f"n_lineal must be non-negative, got {self.n_lineal}")
        for position in (self.position_a, self.position_b):
            if position not in CORRECTIONS:
                raise ValueError(f"position must be one of {CORRECTIONS}, got {position!r}")

    @property
    def transmission_exponent(self) -> int:
        """``sum_i N_Lin_i - sum_j N_o_j``, the exponent on ``(1+rho_g)/2``."""
        return self.n_lineal - sum(chain.N_o for chain in self.mating_chains)


def cov_genetic(properties: PathProperties, V_A, rho_g, rho_y) -> sp.Expr:
    """``eq:path-product``: ``Cov[g_A, g_B]`` from the path's properties alone."""
    weight = sp.Integer(1)
    for chain in properties.mating_chains:
        weight *= chain.weight(rho_g, rho_y)
    transmission = ((1 + rho_g) / 2) ** properties.transmission_exponent
    return V_A * transmission * weight


def cov_phenotypic(properties: PathProperties, V_A, rho_g, rho_y) -> sp.Expr:
    """``eq:path-product-pheno``: ``Cov[y_A, y_B] = C_A C_B Cov[g_A, g_B]``.

    The self-pair is excluded rather than special-cased. ``Cov[y_X, y_X]`` is ``V_Y``, not
    ``C^2 V_A`` for any ``C`` -- an individual's phenotype carries its environment, and no
    proband correction can conjure a ``V_E`` that the genetic covariance never had. The writeup
    says as much in the caption of ``tab:relationship-classes``, and a caller that wants it
    should ask the model for ``Var[y]``.
    """
    if "none" in (properties.position_a, properties.position_b):
        raise ValueError(
            "the self-pair has no path, so eq:proband-correction does not apply; "
            "Cov[y_X, y_X] is V_Y -- ask the model for Var[y] instead"
        )
    correction = proband_correction(properties.position_a, rho_g, rho_y) * proband_correction(
        properties.position_b, rho_g, rho_y
    )
    return correction * cov_genetic(properties, V_A, rho_g, rho_y)
