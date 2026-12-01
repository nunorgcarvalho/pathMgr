"""The allele-level transmission motif: per-variant alleles, Mendelian transmission, segregation.

A base generation of founders (offspring of random mating) that mate assortatively, and their
descendants: by default one offspring generation, or ``n_generations`` of assortatively mated
couples. No equilibrium -- this is the level at which the interesting facts about assortative mating become
visible, and it is the sharpest available test of the co-path, because here the co-path's whole
job is to reach the *causes* of the matched phenotypes and every allele covariance must come out
**without being specified by hand**.

Alleles are indexed by PARENTAL ORIGIN, not by transmission
------------------------------------------------------------
``z_mat[i, k]`` is the allele individual ``i`` inherited from their maternal at variant ``k``;
``z_pat[i, k]`` the paternal one. This is the design decision that took the longest to settle, and
the reason for it is that "transmitted" is defined relative to a *chosen descendant*, so it is not
a property of an individual and cannot be carried up a pedigree. Maternal/paternal origin is
intrinsic, which makes this motif reusable at every parent-child pair rather than only at the last
meiosis. (A transmitted/non-transmitted split works for exactly one child per couple, because the
"which allele" coin flip is absorbed into which node you *name* transmitted, and a second child
needs a second flip. The two schemes are the same model with the segregation randomness placed
differently and they agree on all second moments. The transmitted/non-transmitted split remains
the right tool for *within-family* questions -- direct vs indirect effects, non-transmitted-allele
designs -- which are out of scope here.)

Both of the maternal's alleles feed the child's maternal allele with coefficient **1/2**, not
``sqrt(1/2)``: these are regression coefficients and ``E[child's allele | maternal] = (A + B)/2``.
Because every allele of one variant carries the same variance the standardized coefficient is
also 1/2, so there is no ambiguity.

The scale of the alleles
------------------------
``alleles="unstandardized"`` is the document's scale (``relative_covariance.tex``): centered
alleles of variance ``p_k q_k``, effects per allele, ``V_A0 = sum_k 2 p_k q_k beta_k^2``. The
symbols are ``p_0, q_0, ...`` (0-based like ``beta_0``; the path-model adapter maps the document's
1-based sites onto them), with ``q_k = 1 - p_k`` recorded as a side relation and not substituted,
so results read as the document writes them. ``alleles="standardized"`` gives every founder allele
variance 1/2 (a genotype variance 1), which is the unstandardized motif at ``p_k q_k = 1/2`` and is
what the figures and the older validation tests use; it is the Python default, while a
``path_model`` spec defaults to the document's scale and builds the standardized form only when it
asks for it. Nothing else differs: one co-path per couple, coefficients 1/2, and the segregation
variance below.

Why the segregation residual exists
-----------------------------------
It looks like it appears from nowhere, so: the child's genotype is **not determined** by the
parents' genotypes -- only its conditional distribution is. Meiosis is genuine new randomness.
With the transmitting parent's alleles ``A`` and ``B`` of variance ``a_k`` (``p_k q_k``, or 1/2
standardized), ``Var(A/2 + B/2) = (a_k + D)/2`` with ``D = Cov[A, B]``, but the child's allele must
keep variance ``a_k``, and the gap is ``E[(T - 1/2)^2] E[(A - B)^2] = (a_k - D)/2`` -- the
document's eq:seg-var-allele, ``(p_k q_k - D_k/k)/2``. Omit it and you have written down *blending
inheritance*, which halves the genetic variance every generation. Weighted by effects, the
founders' children's residuals are exactly the recombination variance ``V_K = V_A(0) / 2``.

**The residual's variance is read off the model, never written as a constant.** The builder
computes ``(Var A + Var B - 2 Cov[A, B]) / 4`` for each transmitting parent with the engine, with
every earlier mating in place. Founders have ``D = 0``, giving ``a_k / 2``; their children acquire
``D^(1)_k/k = Cov[x_mk, x_pk] / 4 = a_k^2 beta_k^2 rho_y / V_Y0`` (``beta_k^2 rho_y / (4 V_P)``
standardized), so a grandchild's residual has the smaller variance ``(a_k - D^(1)_k/k) / 2``, and
the grandchild's allele still has variance ``a_k`` -- Constant-freq comes back out of the model
rather than going in. Weighted by effects the shortfall is ``sum_k beta_k^4 a_k^2 rho_y / V_Y0``,
of order ``1/M`` of ``V_A``: exactly what the g-level unroller drops by holding ``V_K`` constant
(``tests/test_alleles_unstandardized.py`` pins it at generation 2).

**The segregation residual is uncorrelated with, but not independent of, the parental alleles**:
``Var(s | A, B) = (A - B)^2 / 4``. Uncorrelatedness is all a linear path model needs, so every
covariance here is exact -- but it is not a homoscedastic Gaussian residual, which matters to
anyone later simulating from this model rather than reading covariances off it.

Size
----
Node count grows as ``2M + 1`` per individual per variant plus segregation residuals, so keep
``M`` small: ``M = 2`` shows everything including the cross-variant results, and ``M = 3``
matches the coordinator's oracle. See ``docs/scale_alleles.md`` for the measured limit. With
``n_generations = 2`` there are seven individuals and three co-paths and the expressions run to
thousands of operations: compare them with ``sp.cancel``, since ``simplify`` and
``RAMEngine.corr`` do not finish in reasonable time. The aggregate results come from the
``g``-level model; this motif is not meant to scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp

from ..core.model import Model
from ..core.ram import RAMEngine
from ..core.units import Units

__all__ = ["ALLELE_SCALES", "AlleleMotif", "allele_motif"]

#: ``standardized``: every founder allele has variance 1/2 (a founder genotype has variance 1);
#: ``unstandardized``: centered alleles of variance ``p_k q_k``, the document's scale
ALLELE_SCALES = ("standardized", "unstandardized")


@dataclass
class AlleleMotif:
    """An allele-level model plus the names and symbols needed to ask questions of it.

    The naming helpers exist so a test or a writeup reads as the algebra does:
    ``motif.z("m", "mat", 0)`` rather than a hand-built ``"z_mat_m_0"``.
    """

    model: Model
    #: per-variant effect symbols, in variant order
    betas: tuple[sp.Expr, ...]
    rho_y: sp.Expr
    V_E: sp.Expr
    founders: tuple[str, ...] = ("m", "p")
    children: tuple[str, ...] = ("o",)
    #: ``"standardized"`` or ``"unstandardized"`` (see :data:`ALLELE_SCALES`)
    alleles: str = "standardized"
    #: per-variant allele frequencies ``p_k`` and ``q_k = 1 - p_k``; empty when standardized
    p: tuple[sp.Expr, ...] = ()
    q: tuple[sp.Expr, ...] = ()
    #: per-variant variance of one allele: ``p_k q_k``, or 1/2 when standardized
    allele_variances: tuple[sp.Expr, ...] = ()
    #: every non-founder's ``(maternal, paternal)`` parents
    parents: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: every individual's generation: founders 0, their children 1, ...
    generation: dict[str, int] = field(default_factory=dict)
    #: the matings, ``(maternal, paternal)``, in generation order
    couples: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.allele_variances:
            self.allele_variances = tuple(sp.Rational(1, 2) for _ in self.betas)
        if not self.generation:
            self.generation = {**{w: 0 for w in self.founders}, **{c: 1 for c in self.children}}
        if not self.parents:
            self.parents = {c: (self.founders[0], self.founders[1]) for c in self.children}
        if not self.couples:
            self.couples = ((self.founders[0], self.founders[1]),)

    @property
    def n_variants(self) -> int:
        return len(self.betas)

    @property
    def n_generations(self) -> int:
        """Generations of offspring below the founders (1: founders and their children)."""
        return max(self.generation.values())

    @property
    def V_A(self) -> sp.Expr:
        """Base-population additive variance, ``sum_k 2 a_k beta_k^2`` with ``a_k`` one allele's variance.

        ``sum_k 2 p_k q_k beta_k^2`` on the document's scale, ``sum_k beta_k^2`` standardized.
        Exact, not an approximation: a founder's two alleles are uncorrelated and the founders
        are in linkage equilibrium.
        """
        return sp.Add(*[2 * a * b**2 for a, b in zip(self.allele_variances, self.betas)])

    @property
    def V_P(self) -> sp.Expr:
        """Base-population phenotypic variance. The co-path coefficient is ``rho_y / V_P``."""
        return self.V_A + self.V_E

    @property
    def rho_g(self) -> sp.Expr:
        """``rho_y V_A / V_P`` -- the induced genetic correlation between founding partners."""
        return self.rho_y * self.V_A / self.V_P

    @property
    def mu(self) -> sp.Expr:
        """The founding co-path's coefficient. NOT the correlation -- see :class:`pathmgr.CoPath`."""
        return self.rho_y / self.V_P

    # -- node names --------------------------------------------------------------------
    def z(self, who: str, origin: str, k: int) -> str:
        """An allele node: ``origin`` is ``"mat"`` or ``"pat"``, by PARENTAL ORIGIN."""
        if origin not in ("mat", "pat"):
            raise ValueError(f"origin must be 'mat' or 'pat', got {origin!r}")
        return f"z_{origin}_{who}_{k}"

    def s(self, who: str, origin: str, k: int) -> str:
        """A segregation residual on the ``origin`` allele of ``who`` at variant ``k``."""
        return f"s_{origin}_{who}_{k}"

    def x(self, who: str, k: int) -> str:
        """The diploid genotype at variant ``k``: ``z_mat + z_pat``."""
        return f"x_{who}_{k}"

    def g(self, who: str) -> str:
        return f"g_{who}"

    def e(self, who: str) -> str:
        return f"e_{who}"

    def y(self, who: str) -> str:
        return f"y_{who}"

    @property
    def individuals(self) -> tuple[str, ...]:
        """Every individual, founders first, in generation order."""
        return tuple(sorted(self.generation, key=lambda w: self.generation[w]))

    def individuals_at(self, t: int) -> tuple[str, ...]:
        """The individuals of generation ``t``."""
        return tuple(w for w in self.individuals if self.generation[w] == t)

    def segregation_variance(self, who: str, origin: str, k: int) -> sp.Expr:
        """The variance the model gives ``who``'s segregation residual at ``origin``, variant ``k``."""
        return self.model.cov_value(self.s(who, origin, k), self.s(who, origin, k))

    def describe(self) -> str:
        gens = f", {self.n_generations} generations of offspring" if self.n_generations > 1 else ""
        return (
            f"AlleleMotif: {self.n_variants} variant(s), {self.alleles} alleles, founders "
            f"{self.founders}, children {self.children}{gens}, {len(self.model.names)} nodes, "
            f"{len(self.model.copaths)} co-path(s)"
        )


def _pedigree(n_generations: int, n_children: int):
    """The motif's pedigree: a binary tree of couples ending in one couple and its children.

    The last couple is ``m`` and ``p``. Above it every parent is named by appending ``m`` or
    ``p`` to the child's name (``mm`` is ``m``'s mother, ``mp`` her father), so with one
    generation the founders are ``m`` and ``p`` themselves.
    """
    generation: dict[str, int] = {}
    parents: dict[str, tuple[str, str]] = {}

    def place(who: str, t: int) -> None:
        if t > 0:
            mother, father = who + "m", who + "p"
            parents[who] = (mother, father)
            place(mother, t - 1)
            place(father, t - 1)
        generation[who] = t

    place("m", n_generations - 1)
    place("p", n_generations - 1)
    children = tuple(f"o{i + 1}" for i in range(n_children)) if n_children > 1 else ("o",)
    for child in children:
        generation[child] = n_generations
        parents[child] = ("m", "p")
    order = sorted(generation, key=lambda w: (generation[w], len(w), w))
    generation = {w: generation[w] for w in order}
    couples = tuple(dict.fromkeys(parents[w] for w in order if w in parents))
    founders = tuple(w for w in order if generation[w] == 0)
    return generation, parents, couples, founders, children


def allele_motif(
    n_variants: int = 2,
    n_children: int = 1,
    effects=None,
    rho_y="rho_y",
    V_E="V_E",
    name: str | None = None,
    *,
    alleles: str = "standardized",
    n_generations: int = 1,
) -> AlleleMotif:
    """Build the allele-level motif: founders assorting on ``y``, and their descendants.

    ``effects`` may be a sequence of symbols/expressions/numbers, one per variant; by default
    they are the symbols ``beta_0 ... beta_{M-1}``. ``alleles`` is the scale of the alleles:
    ``"standardized"`` (each founder allele has variance 1/2) or ``"unstandardized"`` (centered
    alleles of variance ``p_k q_k``, the symbols ``p_0, q_0, ...``, with ``q_k = 1 - p_k``
    recorded as a side relation). ``n_generations`` is how many generations of offspring follow
    the founders: with 1, two founders ``m`` and ``p`` and their ``n_children`` children; with
    more, a binary tree of assortatively mated couples (see :func:`_pedigree`) ending in the
    couple ``m``, ``p`` and their children.

    Everything about the assortment beyond one co-path between each couple's phenotypes is
    **derived, not specified**: no allele covariance, no genetic correlation between the
    partners, and no linkage disequilibrium is written into the model. All exogenous covariances
    are zero. Each segregation residual's variance is read off the model as
    ``E[(z_mat - z_pat)^2] / 4`` of the transmitting parent (see the module docstring).

    >>> motif = allele_motif(n_variants=1)
    >>> len(motif.model.copaths)
    1
    >>> motif.model.copath_value("y_m", "y_p") == motif.mu
    True
    """
    if n_variants < 1:
        raise ValueError(f"need at least one variant, got {n_variants}")
    if n_children < 1:
        raise ValueError(f"need at least one child, got {n_children}")
    if n_generations < 1:
        raise ValueError(f"need at least one generation of offspring, got {n_generations}")
    if alleles not in ALLELE_SCALES:
        raise ValueError(f"alleles must be one of {ALLELE_SCALES}, got {alleles!r}")

    label = f"allele motif ({n_variants} variant(s), {n_children} child(ren)"
    if n_generations > 1:
        label += f", {n_generations} generations"
    model = Model(name or label + ")", units=Units.unstandardized())
    model.declare("V_E", positive=True)
    if effects is None:
        effects = [model.declare(f"beta_{k}", real=True) for k in range(n_variants)]
    else:
        effects = [model.expr(b) for b in effects]
        if len(effects) != n_variants:
            raise ValueError(
                f"got {len(effects)} effects for {n_variants} variants; they must match"
            )
    if alleles == "unstandardized":
        p = tuple(model.declare(f"p_{k}", positive=True) for k in range(n_variants))
        q = tuple(model.declare(f"q_{k}", positive=True) for k in range(n_variants))
        variances = tuple(pk * qk for pk, qk in zip(p, q))
    else:
        p = q = ()
        variances = tuple(sp.Rational(1, 2) for _ in range(n_variants))

    generation, parents, couples, founders, children = _pedigree(n_generations, n_children)
    motif = AlleleMotif(
        model=model,
        betas=tuple(effects),
        rho_y=model.expr(rho_y),
        V_E=model.expr(V_E),
        founders=founders,
        children=children,
        alleles=alleles,
        p=p,
        q=q,
        allele_variances=variances,
        parents=parents,
        generation=generation,
        couples=couples,
    )

    half = sp.Rational(1, 2)

    def add_individual(who: str) -> None:
        """Phenotype layer: y = g + e, g = sum_k beta_k x_k, x_k = z_mat_k + z_pat_k."""
        model.add_var(motif.g(who), latent=True, label=f"$g_{{{who}}}$")
        model.add_var(motif.e(who), latent=True, label=f"$e_{{{who}}}$")
        model.add_var(motif.y(who), label=f"$y_{{{who}}}$")
        model.add_path(motif.g(who), motif.y(who), 1)
        model.add_path(motif.e(who), motif.y(who), 1)
        model.add_variance(motif.e(who), motif.V_E)
        for k, beta in enumerate(motif.betas):
            # the genotype is observed; the phased alleles behind it are not
            model.add_var(motif.x(who, k), label=f"$x_{{{who},{k}}}$")
            model.add_path(motif.x(who, k), motif.g(who), beta)
            for origin in ("mat", "pat"):
                model.add_var(
                    motif.z(who, origin, k),
                    latent=True,
                    label=f"$z^{{({origin[0]})}}_{{{who},{k}}}$",
                )
                model.add_path(motif.z(who, origin, k), motif.x(who, k), 1)

    def mate(t: int) -> None:
        """The co-path of every couple of generation ``t``: the only cross-couple statements."""
        for mother, father in couples:
            if generation[mother] != t:
                continue
            process = "founding couple" if n_generations == 1 else f"couple {mother} x {father}"
            if t == 0:
                # founders' variances are the base population's, so mu is exact as written
                model.add_copath(motif.y(mother), motif.y(father), motif.mu, process=process)
            else:
                # a later couple's variances have grown; the engines derive mu from them
                model.add_copath(motif.y(mother), motif.y(father), process=process,
                                 correlation=motif.rho_y)

    for who in founders:
        add_individual(who)
        for k, a in enumerate(variances):
            for origin in ("mat", "pat"):
                # uncorrelated alleles of one variance each (Hardy-Weinberg, linkage equilibrium):
                # a founder's genotype has variance 2 p_k q_k, or 1 standardized
                model.add_variance(motif.z(who, origin, k), a)
    mate(0)

    for t in range(1, n_generations + 1):
        # the transmitting parents' allele (co)variances, with every earlier mating in place
        engine = RAMEngine(model)
        seg: dict[tuple[str, int], sp.Expr] = {}
        for who in (w for w in generation if generation[w] == t - 1):
            for k in range(n_variants):
                zm, zp = motif.z(who, "mat", k), motif.z(who, "pat", k)
                # Var(s) = E[(T - 1/2)^2] E[(z_mat - z_pat)^2] = (Var z_mat + Var z_pat - 2 Cov) / 4
                spread = engine.var(zm) + engine.var(zp) - 2 * engine.cov(zm, zp)
                seg[who, k] = sp.factor(sp.cancel(spread / 4))
        for child in (w for w in generation if generation[w] == t):
            add_individual(child)
            for k in range(n_variants):
                # the child's maternal allele comes from BOTH of the mother's alleles at 1/2 each,
                # plus genuine meiotic randomness; likewise the paternal one from the father
                for origin, parent in zip(("mat", "pat"), parents[child]):
                    model.add_var(
                        motif.s(child, origin, k),
                        latent=True,
                        label=f"$s^{{({origin[0]})}}_{{{child},{k}}}$",
                    )
                    model.add_variance(motif.s(child, origin, k), seg[parent, k])
                    model.add_path(motif.s(child, origin, k), motif.z(child, origin, k), 1)
                    for parent_origin in ("mat", "pat"):
                        model.add_path(
                            motif.z(parent, parent_origin, k),
                            motif.z(child, origin, k),
                            half,
                        )
        if t < n_generations:
            mate(t)

    for pk, qk in zip(p, q):
        model.assume(qk, 1 - pk)   # biallelic: q_k is shorthand, kept for the document's notation
    model.assume("V_A", motif.V_A)
    model.assume("V_P", motif.V_P)
    model.assume("rho_g", motif.rho_g)
    return motif
