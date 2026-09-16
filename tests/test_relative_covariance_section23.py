"""Section 2.3 of ``relative_covariance.tex``: covariance between relatives, derived by the engine.

Task-20260915-224202. The writeup derives the covariance between two relatives at
assortative-mating equilibrium as a closed-form product of path properties, and tabulates eleven
relationship classes. This module checks every row of that table, plus the worked example of
``fig:path-example``, against what the engine derives from the ``fig:g-only`` path model.

It checks **sixteen** classes, not eleven. The writeup's own verification script,
``figures/make_figures.py``, asserts fourteen, nine of which are the table's rows under different
names; :data:`RELATIONSHIP_CLASSES` is the union, and
:func:`test_the_packaged_table_is_a_strict_superset_of_both_authorities` pins the arithmetic so a
class cannot be added without recording where it came from. Two rows of the table have no other
leg at all -- ``self`` and ``step-step siblings``, the latter being too rare to ever sample in
simulation -- so for those the assertions here are the only check that will ever exist.

Four separate things are being tested, and it is worth keeping them apart:

1. **The model really is an equilibrium.** ``Var[g] = V_A`` for every individual, founders and
   descendants alike, without being imposed. If that fails, nothing else here means anything.
2. **The writeup's two forms of the chain weight agree with each other** -- ``eq:chain-weight``
   as a binomial sum against ``eq:chain-weight-cases`` as three tabulated cases. This is internal
   to the writeup and involves no engine at all.
3. **The engine agrees with the closed form**, symbolically, row by row.
4. **The answer does not depend on the surrounding pedigree.** A relationship class is a property
   of the path, so the sibling family computed on a bare chain of founders and again inside a
   21-individual pedigree must agree -- otherwise the surroundings are leaking into the result.

The comparison in (3) is only worth something because the two sides are independent:
:mod:`pathmgr.genetics.closed_forms` is a hand transcription of the writeup's algebra and never
touches a model, while the oracle never consults it. Should they ever disagree, the engine is the
oracle and the transcription is the suspect -- the whole point of the exercise is that a
hand-derived formula can carry an algebra slip. The same logic is why this module's table was
written before ``make_figures.py`` was read: two independent transcriptions agreeing is a real
cross-check, where a second reading of one transcription would not be.

Where ``eq:chain-weight`` and ``eq:chain-weight-cases`` diverge, **the binomial sum is
authoritative** -- see
:func:`test_the_engine_arbitrates_the_gap_in_favour_of_the_defining_sum`, which settles it against
the engine rather than by algebra.

Every comparison is **symbolic**: the difference is simplified to zero, not evaluated at sample
parameter values. Sample values would pass for a formula that is wrong in a term that happens to
vanish there, which is precisely the failure mode this project keeps hitting -- see the standing
rule in ``genetics/am.py`` about never choosing parameters that sum to one.
"""

from __future__ import annotations

import ast
import math
import pathlib

import pytest
import sympy as sp

from pathmgr.genetics import closed_forms as cf
from pathmgr.genetics.relatives import (
    RELATIONSHIP_CLASSES,
    SCRIPT,
    SCRIPT_CLASSES,
    TABLE,
    WRITEUP_TABLE_CLASSES,
    RelativeOracle,
    collateral_pedigree,
    in_law_pedigree,
    path_example_pedigree,
    relationship_class_pedigree,
    sib_chain_pedigree,
    spouses_of_sibs_pedigree,
    step_sib_pedigree,
)

# free symbols for the pure-algebra tests, which have no model to take them from
RHO_G, RHO_Y = sp.Symbol("rho_g", real=True), sp.Symbol("rho_y", real=True)


def zero(expression: sp.Expr) -> bool:
    """Does this expression simplify to exactly zero?"""
    return sp.simplify(sp.expand(expression)) == 0


@pytest.fixture(scope="module")
def oracles() -> dict[str, RelativeOracle]:
    """One oracle per distinct pedigree, built once -- the symbolic ``Sigma`` is the cost."""
    return {
        name: RelativeOracle(builder(), name=name)
        for name, builder in (
            ("collateral", collateral_pedigree),
            ("in-law", in_law_pedigree),
            ("path-example", path_example_pedigree),
            ("sibs-1", lambda: sib_chain_pedigree(1)),
            ("sibs-2", lambda: sib_chain_pedigree(2)),
            ("sibs-3", lambda: sib_chain_pedigree(3)),
            ("sibs-4", lambda: sib_chain_pedigree(4)),
            ("all-classes", relationship_class_pedigree),
            ("spouses", spouses_of_sibs_pedigree),
        )
    }


# ======================================================================================
# 1. the model is an equilibrium, and the structure is what the table assumes
# ======================================================================================
@pytest.mark.parametrize(
    "name", ["collateral", "in-law", "path-example", "sibs-3", "all-classes"]
)
def test_the_model_validates(name, oracles):
    """No errors -- in particular no bidirected edge on an endogenous genetic value."""
    errors = [i for i in oracles[name].model.validate() if i.severity == "error"]
    assert not errors, f"{name}: {errors}"


@pytest.mark.parametrize(
    "name", ["collateral", "in-law", "path-example", "sibs-3", "all-classes"]
)
def test_it_is_an_equilibrium_without_being_told_to_be(name, oracles):
    """``Var[g] = V_A`` for EVERY individual, which is what earns the name "equilibrium".

    Nothing in the model asserts stationarity. Each founder is given ``V_A`` and each child is
    given two ``1/2`` edges plus ``V_K = V_A(1 - rho_g)/2``; that the child's variance comes back
    as ``V_A`` again is the engine confirming ``eq:VA-eq``, since it needs
    ``Cov[g_m, g_p] = rho_g V_A`` to hold at the co-path, which is itself derived rather than
    written down. Get ``V_K`` wrong -- the unrolled model's ``V_A(0)/2``, say, without the
    ``(1 - rho_g)`` -- and the variance drifts by generation and this fails.
    """
    oracle = oracles[name]
    V_A, V_Y = oracle.equilibrium.V_A, oracle.equilibrium.V_Y
    for who in oracle.pedigree.individuals:
        assert zero(oracle.engine.var(f"g_{who}") - V_A), f"{name}: Var[g_{who}] drifted"
        assert zero(oracle.engine.var(f"y_{who}") - V_Y), f"{name}: Var[y_{who}] drifted"


@pytest.mark.parametrize(
    "name", ["collateral", "in-law", "path-example", "sibs-3", "all-classes"]
)
def test_the_mating_graph_is_a_forest(name, oracles):
    """``No-mating-loops``. Without it the mating chain between two people is not unique.

    Also the condition under which the engine's co-path enumeration is order-independent, so a
    cycle here would make two separate parts of the framework ambiguous at once.
    """
    assert not oracles[name].pedigree.has_mating_loop()


def test_the_collateral_pedigree_has_the_structure_the_table_indexes_into():
    """Pin ``am_pedigree``'s positional keys, since :data:`RELATIONSHIP_CLASSES` hardcodes them.

    The class table says "``i2_0`` and ``i2_2`` are first cousins". That is only true for a
    particular numbering, and the numbering belongs to ``am_pedigree``, which this module does
    not own. Without this test a change there would silently re-label rows of the table and every
    comparison would still pass, against the wrong pair.
    """
    pedigree = collateral_pedigree()
    assert len(pedigree.individuals) == 10
    assert pedigree.generation(0) == ("i0_0", "i0_1")
    assert pedigree.relationship("i0_0", "i0_1") == "partners"
    assert pedigree.relationship("i1_0", "i1_1") == "full siblings"  # the founders' two children
    assert pedigree.relationship("i0_0", "i1_0") == "lineal"
    assert pedigree.relationship("i0_0", "i2_0") == "lineal"  # grandchild
    assert pedigree.relationship("i1_1", "i2_0") == "collateral"  # avuncular
    assert pedigree.relationship("i2_0", "i2_2") == "collateral"  # first cousins
    assert pedigree.lineal_distance("i0_0", "i2_0") == 2
    assert pedigree.lineal_distance("i1_1", "i2_0") == math.inf  # aunt/uncle, not an ancestor


def test_the_step_sib_figure_shows_every_mating_distance():
    """``fig:step-sib``'s caption claims ``N_mu = 0, 1, 2, 3, infinity`` are all visible."""
    pedigree = step_sib_pedigree()
    assert pedigree.mating_distance("p0", "p0") == 0  # to themselves
    assert pedigree.mating_distance("p0", "p1") == 1  # to their own mate
    assert pedigree.mating_distance("p0", "p2") == 2  # to their mate's other mate
    assert pedigree.mating_distance("p1", "p3") == 2  # the same, from the other side
    assert pedigree.mating_distance("p0", "p3") == 3  # across the whole chain
    # in the offspring generation nobody has mated, so no chain of matings reaches at all
    for a, b in (("c0", "c1"), ("c1", "c2"), ("c0", "c2")):
        assert pedigree.mating_distance(a, b) == math.inf
    assert pedigree.mating_chain("p0", "p3") == ("p0", "p1", "p2", "p3")
    assert pedigree.mating_chain("c0", "c2") == ()


def test_the_sibling_rows_are_one_pedigree_with_one_more_mating_each_time():
    """``tab:relationship-classes``' caption: the same path, one further mating crossed.

    The mating chain joining the two probands' outer parents runs at ``N_mu = 1, 2, 3, 4``, which
    is the single structural fact that makes full/half/step/step-step one family of results
    rather than four separate derivations.
    """
    expected = {1: ("c0", "c1"), 2: ("c0", "c1"), 3: ("c0", "c2"), 4: ("c0", "c3")}
    for n_matings, (a, b) in expected.items():
        pedigree = sib_chain_pedigree(n_matings)
        outer_a = pedigree.individuals[a].parents
        outer_b = pedigree.individuals[b].parents
        # N_mu between the two outer parents -- the ends of the chain
        assert pedigree.mating_distance("p0", f"p{n_matings}") == n_matings
        assert "p0" in outer_a and f"p{n_matings}" in outer_b


def test_the_path_example_pedigree_matches_the_figure():
    """``fig:path-example``: the chain lengths the writeup reads off its own diagram.

    ``P(A,B) = (Lin(A,D), M(D,F), Lin(F,I), M(I,L), Lin(L,B))``, so these six numbers are what
    ``sum_i N_Lin_i = 6`` and the two ``N_mu`` are built from. Asserting them structurally means
    the closed-form record for this example is checked against the pedigree, not just against
    itself.
    """
    pedigree = path_example_pedigree()
    assert pedigree.lineal_distance("A", "D") == 2  # A -> C -> D
    assert pedigree.lineal_distance("I", "F") == 3  # I -> H -> G -> F
    assert pedigree.lineal_distance("L", "B") == 1  # L -> B
    assert pedigree.mating_distance("D", "F") == 2  # D -- E -- F
    assert pedigree.mating_distance("I", "L") == 3  # I -- J -- K -- L
    # and the parents are as the figure draws them
    assert set(pedigree.individuals["C"].parents) == {"A", "M"}
    assert set(pedigree.individuals["H"].parents) == {"I", "J"}
    assert set(pedigree.individuals["B"].parents) == {"K", "L"}
    assert set(pedigree.individuals["F"].parents) == {"G", "P"}


# ======================================================================================
# 2. the writeup's two forms of the chain weight agree -- no engine involved
# ======================================================================================
@pytest.mark.parametrize("N_o", [0, 1, 2])
@pytest.mark.parametrize("N_mu", [1, 2, 3, 4, 5, 6])
def test_the_chain_weight_sum_matches_the_tabulated_cases(N_mu, N_o):
    """``eq:chain-weight`` (binomial sum) == ``eq:chain-weight-cases`` (three cases).

    Across the whole grid, not just the three familiar relationships. The ``N_S = 0`` branch is
    the sum expanded under ``N_mu >= N_o + 1``; the other two branches are what happens when the
    sum reaches ``c(0)``, and the boundary between them is where a transcription slip would show.

    One cell of the grid is excluded because the printed cases genuinely do not cover it -- see
    :func:`test_the_tabulated_half_sibling_branch_does_not_generalize_off_a_source_chain`, which
    is where that is pinned rather than skipped.
    """
    if cf.shared_entry_points(N_mu, N_o) >= 1 and N_o != 2:
        pytest.skip("outside eq:chain-weight-cases' stated domain; pinned in its own test")
    assert zero(
        cf.chain_weight(N_mu, N_o, RHO_G, RHO_Y)
        - cf.chain_weight_cases(N_mu, N_o, RHO_G, RHO_Y)
    )


def test_the_tabulated_half_sibling_branch_does_not_generalize_off_a_source_chain():
    """``eq:chain-weight-cases`` is narrower than the printed equation lets on. Pinned, not a bug.

    ``eq:chain-weight-cases`` appears as a reparameterization of ``eq:chain-weight`` by ``N_S``,
    with no restriction stated on ``N_o``. Its ``N_S = 0`` branch really is general, at every
    ``N_o``. Its ``N_S >= 1`` branches are not: they were derived for a **source** mating chain,
    where both edges are out-edges and both ends are mate pairs.

    Exactly one configuration falls in the gap. ``N_mu = 1, N_o = 1`` -- a single mating entered
    from a mate pair on one side and a single descendant on the other -- counts ``N_S = 1`` by the
    entry-point definition, so the printed cases route it to Nagylaki's half-sibling multiplier,
    while the defining sum gives ``(1 + rho_g)/2``. They differ by ``(1 - rho_g rho_y)/4``.

    **This is already known on the writeup's side and is not a finding against it.** The
    verification script that accompanies the writeup, ``figures/make_figures.py``, excludes this
    same cell from its own equivalence check with the reason "N_mu = N_U = 1 is a meiosis, absorbed
    into a lineal chain" -- i.e. the configuration is held not to arise as a distinct path at all.
    What is left is narrow and documentary: the restriction is applied in the script but is not
    written down in the ``.tex`` beside the equation, where a reader applying the three cases to a
    new pedigree would meet it. One clause -- "for a source mating chain", matching the prose that
    introduces ``N_S`` -- would close it.

    No row of ``tab:relationship-classes`` is affected either way: every row has ``N_o`` of 0 or 2.
    And the two readings agree on the value, which
    :func:`test_the_engine_arbitrates_the_gap_in_favour_of_the_defining_sum` shows.
    """
    definition = cf.chain_weight(1, 1, RHO_G, RHO_Y)
    branch = (1 + 2 * RHO_G + RHO_G * RHO_Y) / 4  # the N_S = 1 branch, as printed
    assert cf.shared_entry_points(1, 1) == 1, "the entry-point count really does route it here"
    assert zero(definition - (1 + RHO_G) / 2)
    assert zero(definition - branch - (1 - RHO_G * RHO_Y) / 4), "the size of the gap"
    assert not zero(definition - branch), "and it is not zero"
    # the transcription refuses to extrapolate rather than returning the branch's value
    with pytest.raises(ValueError, match="source mating chain"):
        cf.chain_weight_cases(1, 1, RHO_G, RHO_Y)


def test_the_engine_arbitrates_the_gap_in_favour_of_the_defining_sum(oracles):
    """Which of the two forms to trust, settled by the engine on a path that does cross ``N_o = 1``.

    A grandparent--grandchild pair can be read two ways. Directly, as one lineal chain
    ``Lin(A,C)`` with ``N_lin = 2`` and no mating chain, giving ``V_A ((1+rho_g)/2)^2`` -- which is
    the reading ``make_figures.py`` takes when it calls this configuration "a meiosis, absorbed
    into a lineal chain". Or as a path through the parents' couple,
    ``Lin(A,p0), M(p0,p1), Lin(p1,C)``, whose mating chain has one in-edge and one out-edge and so
    sits at ``N_mu = 1, N_o = 1``.

    The engine settles it, and the useful result is that **the two readings agree**: assembling the
    second reading with :func:`chain_weight` reproduces the engine's covariance exactly, while
    assembling it with the ``N_S = 1`` branch does not. So absorbing the configuration into a
    lineal chain is harmless -- it cannot change an answer -- and the binomial sum is the form that
    stays correct if someone declines to absorb it. That is worth pinning rather than taking on
    faith, because it is the only thing that makes the exclusion safe rather than merely
    convenient.
    """
    oracle = oracles["collateral"]
    eq = oracle.equilibrium
    rho_g, V_A = eq.rho_g_symbol, eq.V_A
    engine_says = oracle.cov_g("i0_0", "i2_0")  # grandparent -- grandchild

    through_the_couple = cf.PathProperties(
        n_lineal=2, mating_chains=(cf.MatingChain(N_mu=1, N_o=1),),
        position_a="source", position_b="sink",
    )
    assert through_the_couple.transmission_exponent == 1
    assert zero(
        engine_says - cf.cov_genetic(through_the_couple, V_A, rho_g, eq.rho_y)
    ), "the defining sum reproduces the engine"

    # and the printed branch, substituted in by hand, does not
    with_the_branch = (
        V_A * ((1 + rho_g) / 2) ** 1 * (1 + 2 * rho_g + rho_g * eq.rho_y) / 4
    )
    assert not zero(engine_says - with_the_branch), "the N_S = 1 branch does not"


def test_the_tabulated_sibling_weights_are_the_ones_the_table_prints():
    """Spot-check the four sibling weights against ``tab:relationship-classes`` verbatim."""
    w = lambda N_mu: cf.chain_weight(N_mu, 2, RHO_G, RHO_Y)  # noqa: E731
    assert zero(w(1) - (1 + RHO_G) / 2)                                   # full
    assert zero(w(2) - (1 + 2 * RHO_G + RHO_G * RHO_Y) / 4)               # half (Nagylaki)
    assert zero(w(3) - RHO_G * ((1 + RHO_Y) / 2) ** 2)                    # step
    assert zero(w(4) - RHO_G * RHO_Y * ((1 + RHO_Y) / 2) ** 2)            # step-step


def test_c_of_zero_is_one_and_not_the_general_formula_at_zero():
    """``eq:chain-g``'s two cases are genuinely two cases.

    ``c(0) = 1``: an individual's genetic value correlates with itself at one. The
    ``N_mu >= 1`` branch evaluated at zero would give ``rho_g / rho_y``, which is ``h^2``, not 1 --
    and it is ``c(0)`` that puts the ``1`` in the full- and half-sibling weights, so conflating
    the two would change two rows of the table.
    """
    assert cf.chain_correlation(0, RHO_G, RHO_Y) == 1
    assert zero(cf.chain_correlation(1, RHO_G, RHO_Y) - RHO_G)
    assert not zero(RHO_G / RHO_Y - 1)  # the wrong answer is genuinely different


def test_shared_entry_points_names_the_sibling_classes():
    """``N_S = 2, 1, 0`` is full, half, generalized-step siblings, for a source mating chain."""
    assert cf.shared_entry_points(1, 2) == 2  # full
    assert cf.shared_entry_points(2, 2) == 1  # half
    assert cf.shared_entry_points(3, 2) == 0  # step
    assert cf.shared_entry_points(4, 2) == 0  # step-step, still generalized step
    assert cf.shared_entry_points(1, 0) == 0  # a sink chain shares nothing


def test_the_self_pair_has_no_proband_correction():
    """``Cov[y_X, y_X] = V_Y``, which no product of corrections on ``V_A`` can produce."""
    properties = cf.PathProperties(n_lineal=0, position_a="none", position_b="none")
    with pytest.raises(ValueError, match="self-pair has no path"):
        cf.cov_phenotypic(properties, sp.Symbol("V_A"), RHO_G, RHO_Y)


# ======================================================================================
# 3. the engine agrees with the closed form, row by row
# ======================================================================================
@pytest.mark.parametrize(
    "entry", RELATIONSHIP_CLASSES, ids=[c.name for c in RELATIONSHIP_CLASSES]
)
def test_every_row_of_the_relationship_class_table(entry, oracles):
    """Each row of ``tab:relationship-classes``, engine against closed form, symbolically.

    ``Cov[g]`` comes from ``eq:path-product`` with ``eq:chain-weight``; ``Cov[y]`` adds
    ``eq:proband-correction`` per ``eq:path-product-pheno``. The self row takes ``V_A`` and
    ``V_Y`` directly, since it has no path for the product to run over.
    """
    oracle = _oracle_for(entry, oracles)
    eq = oracle.equilibrium
    rho_g, V_A = eq.rho_g_symbol, eq.V_A

    got_g = oracle.cov_g(entry.a, entry.b)
    if entry.path.position_a == "none":  # the degenerate self row
        assert zero(got_g - V_A), f"{entry.name}: Cov[g] != V_A"
        assert zero(
            eq.compact(oracle.engine.var(f"y_{entry.a}"), basis="V_Y") - eq.V_Y_symbol
        ), f"{entry.name}: Cov[y] != V_Y"
        return

    want_g = cf.cov_genetic(entry.path, V_A, rho_g, eq.rho_y)
    assert zero(got_g - want_g), (
        f"{entry.name}: Cov[g] engine {sp.factor(got_g)} vs closed form {sp.factor(want_g)}"
    )
    got_y = oracle.cov_y(entry.a, entry.b)
    want_y = cf.cov_phenotypic(entry.path, V_A, rho_g, eq.rho_y)
    assert zero(got_y - want_y), (
        f"{entry.name}: Cov[y] engine {sp.factor(got_y)} vs closed form {sp.factor(want_y)}"
    )


@pytest.mark.parametrize(
    "entry", RELATIONSHIP_CLASSES, ids=[c.name for c in RELATIONSHIP_CLASSES]
)
def test_every_rows_declared_mating_distance_matches_its_pedigree(entry):
    """A record's ``N_mu`` is checked against the pedigree, not taken on trust.

    :class:`PathProperties` is hand-written -- which path to use is a modelling choice under
    ``Dominant-path``, so it has to be. But ``N_mu`` is a structural fact about the mating graph,
    and a typo in it would change the closed form *and* nothing else, producing a clean
    disagreement that looks like a finding about the writeup. So: for every row with a mating
    chain, the declared ``N_mu`` must be a mating distance the pedigree actually realizes.
    """
    if not entry.path.mating_chains:
        return
    pedigree = entry.build()
    realized = {
        pedigree.mating_distance(a, b)
        for a in pedigree.individuals
        for b in pedigree.individuals
    }
    for chain in entry.path.mating_chains:
        assert chain.N_mu in realized, (
            f"{entry.name}: declares N_mu={chain.N_mu}, pedigree realizes "
            f"{sorted(d for d in realized if d != math.inf)}"
        )


def test_the_writeup_table_has_all_eleven_rows_in_order():
    """The eleven rows of ``tab:relationship-classes``, so a dropped row cannot pass as green."""
    assert [c.name for c in WRITEUP_TABLE_CLASSES] == [
        "self",
        "parent-parent",
        "parent-offspring",
        "grandparent-grandchild",
        "full siblings",
        "avuncular",
        "first cousins",
        "half siblings",
        "step siblings",
        "step-step siblings",
        "parents of a married couple",
    ]


def test_the_packaged_table_is_a_strict_superset_of_both_authorities():
    """Sixteen classes: the writeup's eleven, the script's fourteen, overlapping on nine.

    Two authorities list relationship classes and they list different ones, so the packaged table
    has to be demonstrably a superset of both rather than a third list nobody can reconcile.

    - ``tab:relationship-classes`` has 11 rows.
    - ``make_figures.py``'s ``PATH_CLS_CASES`` asserts 14 classes.
    - Nine are common, under different names on the two sides -- ``script_name`` records the
      mapping, e.g. the writeup's *parents of a married couple* is the script's
      *co-parents-in-law*, which is one class and not two.
    - The writeup has 2 the script lacks: ``self`` and ``step-step siblings``. Both are gaps with
      no other leg, which is why they were the rescoped deliverables.
    - The script has 5 the writeup's table lacks: half cousins, step cousins, step-child,
      mother-in-law, spouses of sibs.

    11 + 5 = 16, and 9 + 5 = 14. If those arithmetic identities stop holding, a class has been
    added without recording where it came from.
    """
    assert len(WRITEUP_TABLE_CLASSES) == 11
    assert len(SCRIPT_CLASSES) == 14
    assert len(RELATIONSHIP_CLASSES) == 16
    common = [c for c in RELATIONSHIP_CLASSES if TABLE in c.sources and SCRIPT in c.sources]
    assert len(common) == 9
    table_only = [c.name for c in RELATIONSHIP_CLASSES if c.sources == (TABLE,)]
    assert table_only == ["self", "step-step siblings"], (
        "the two classes with no other verification leg at all"
    )
    script_only = [c.name for c in RELATIONSHIP_CLASSES if c.sources == (SCRIPT,)]
    assert script_only == [
        "half cousins",
        "step cousins",
        "step-child",
        "mother-in-law",
        "spouses of sibs",
    ]
    # every class is attributed to at least one authority, and names are unique
    assert all(c.sources for c in RELATIONSHIP_CLASSES)
    assert len({c.name for c in RELATIONSHIP_CLASSES}) == 16


def test_nothing_caps_the_number_of_mating_chains_on_a_path(oracles):
    """D-0010, demonstrated rather than asserted: a path with THREE mating chains works.

    *Spouses of sibs* -- two people who each married one of a pair of full siblings -- is
    connected by mating, lineal, mating, lineal, mating: three mating chains, which is more than
    any row of ``tab:relationship-classes`` uses and more than the superseded ceiling allowed. Any
    cap belongs in a simulator's path search, never in the symbolic oracle, so this test exists to
    fail loudly if one is ever reintroduced.

    The engine's answer is checked against the closed form assembled from all three chains, so it
    is not merely that the call returns -- it returns the right thing.
    """
    entry = next(c for c in RELATIONSHIP_CLASSES if c.name == "spouses of sibs")
    assert len(entry.path.mating_chains) == 3, "the point of this row"
    oracle = oracles["all-classes"]
    eq = oracle.equilibrium
    got = oracle.cov_g(entry.a, entry.b)
    want = cf.cov_genetic(entry.path, eq.V_A, eq.rho_g_symbol, eq.rho_y)
    assert zero(got - want), f"3-chain path: engine {sp.factor(got)} vs {sp.factor(want)}"
    # V_A rho_g^2 (1+rho_g)/2 -- a mating at each end, the full-sibling chain in the middle
    assert zero(got - eq.V_A * eq.rho_g_symbol**2 * (1 + eq.rho_g_symbol) / 2)


def test_two_different_pedigrees_give_the_same_class_answers(oracles):
    """The sibling family, computed twice on unrelated topologies, agrees.

    :func:`sib_chain_pedigree` hangs one child off each mating of a bare chain of founders;
    :func:`relationship_class_pedigree` embeds the same chain in a 21-individual pedigree where the
    probands also have partners, children, and in-laws. Those are different models with different
    ``Sigma``, and a relationship class is supposed to be a property of the path rather than of
    everything else in the pedigree -- so the two must agree, and if they do not, the surrounding
    structure is leaking into the answer.

    This also checks the same thing for the in-law class, whose two pedigrees are a minimal
    four-founder one and the big one.
    """
    big = oracles["all-classes"]
    for n_matings, (a, b), (x, y) in (
        (1, ("c0", "c1"), ("a", "b")),
        (2, ("c0", "c1"), ("a", "h")),
        (3, ("c0", "c2"), ("a", "s")),
        (4, ("c0", "c3"), ("a", "t")),
    ):
        small = oracles[f"sibs-{n_matings}"]
        assert zero(small.cov_g(a, b) - big.cov_g(x, y)), f"N_mu={n_matings} genetic"
        assert zero(small.cov_y(a, b) - big.cov_y(x, y)), f"N_mu={n_matings} phenotypic"
    # parents of a married couple, on the minimal pedigree and the big one
    assert zero(oracles["in-law"].cov_g("p0", "p2") - big.cov_g("m", "cx"))
    assert zero(oracles["in-law"].cov_y("p0", "p2") - big.cov_y("m", "cx"))
    # and spouses of sibs, whose minimal pedigree exists so the class can be DRAWN
    assert zero(oracles["spouses"].cov_g("ax", "bx") - big.cov_g("ax", "bx"))
    assert zero(oracles["spouses"].cov_y("ax", "bx") - big.cov_y("ax", "bx"))


def test_the_drawable_three_chain_pedigree_is_the_same_class(oracles):
    """``spouses_of_sibs_pedigree`` exists to be rendered, so it must be the same class.

    ``relationship_class_pedigree`` also carries this class, but at 21 individuals it cannot be
    drawn legibly, and a figure nobody can read is not a figure. So there are two pedigrees for one
    row -- which is a drift risk, and the reason this test exists: the small one must give the
    same covariance, and it must have the same structure the class record declares.

    The probands are worth a second look. ``ax`` and ``bx`` share no ancestor, have no mating
    between them, and sit three matings apart; ``relationship()`` therefore calls them unrelated.
    Their genetic values covary all the same, because assortment reaches back to the causes at
    each of the three matings. That is the whole content of the class.
    """
    small = oracles["spouses"]
    assert len(small.pedigree.individuals) == 6, "small enough to draw"
    assert not small.pedigree.has_mating_loop()
    # three matings, and the probands are three of them apart
    assert len(small.pedigree.couples) == 3
    assert small.relationship("ax", "bx") == "unrelated"  # by IBD, and yet:
    assert small.cov_g("ax", "bx") != 0
    eq = small.equilibrium
    rho_g = eq.rho_g_symbol
    assert zero(small.cov_g("ax", "bx") - eq.V_A * rho_g**2 * (1 + rho_g) / 2)
    # the two lineal chains are one meiosis each, from the founding couple to each sibling
    assert small.lineal_distance("m", "a") == 1
    assert small.lineal_distance("p", "b") == 1
    assert small.mating_distance("ax", "bx") == math.inf  # no mating chain joins the probands


def test_the_step_child_class_exercises_an_N_o_of_one(oracles):
    """The one class in the table with ``N_o = 1``, so that branch is not dead code.

    Every row of ``tab:relationship-classes`` has a mating chain that is either a source
    (``N_o = 2``) or a sink (``N_o = 0``), which leaves the middle case untested by the writeup's
    own table. *Step-child* has ``N_mu = 2, N_o = 1``: a mating chain reached from a mate pair on
    one side and a single descendant on the other. Its ``N_S`` is 0, so it sits safely inside
    ``eq:chain-weight-cases``' general branch and has nothing to do with the ``N_mu = N_o = 1``
    corner.
    """
    entry = next(c for c in RELATIONSHIP_CLASSES if c.name == "step-child")
    (chain,) = entry.path.mating_chains
    assert (chain.N_mu, chain.N_o) == (2, 1)
    assert cf.shared_entry_points(chain.N_mu, chain.N_o) == 0, "inside the general branch"
    oracle = oracles["all-classes"]
    eq = oracle.equilibrium
    rho_g = eq.rho_g_symbol
    assert zero(oracle.cov_g("m", "h") - eq.V_A * rho_g * (1 + eq.rho_y) / 2)
    assert zero(oracle.cov_y("m", "h") - eq.V_A * eq.rho_y * (1 + eq.rho_y) / 2)


def test_a_second_N_o_of_one_case_hardens_that_branch(oracles):
    """A second ``N_o = 1`` configuration, at ``N_mu = 3`` -- deliberately NOT a table row.

    Every row of ``tab:relationship-classes`` has a mating chain that is a source (``N_o = 2``) or
    a sink (``N_o = 0``), so the middle case rests on the single *step-child* row. One test of a
    branch is thin, so here is a second configuration on the same pedigree: proband ``m`` and
    ``s``, the child of the couple three matings along the chain. ``M(m,r)`` is entered from ``m``
    alone and points down into ``Lin(r,s)``, whose second-oldest individual ``s`` has both parents
    ``q`` and ``r`` in the chain -- so the out-edge requirement holds and ``N_o`` is genuinely 1.

    It is added as a test rather than as a row of :data:`RELATIONSHIP_CLASSES` on purpose. The
    class table is what the verification notebook renders as a three-way comparison, and this
    class has neither a closed-form row in the writeup nor a simulation leg, so as a row it would
    render mostly empty. That is the same reason the ``N_mu >= 5`` classes were left out: no
    consumer. What it *is* good for is pinning the branch, which is what it does here.

    Note ``N_S = 0``, so this sits in ``eq:chain-weight-cases``' general branch and has nothing to
    do with the ``N_mu = N_o = 1`` corner -- the two ``N_o = 1`` situations are unrelated.
    """
    oracle = oracles["all-classes"]
    eq = oracle.equilibrium
    rho_g, rho_y, V_A = eq.rho_g_symbol, eq.rho_y, eq.V_A

    # the structure the path properties claim, measured on the pedigree
    assert oracle.mating_distance("m", "r") == 3
    assert oracle.lineal_distance("r", "s") == 1
    assert set(oracle.pedigree.individuals["s"].parents) == {"q", "r"}
    assert cf.shared_entry_points(3, 1) == 0, "the general branch, not the gap"

    properties = cf.PathProperties(
        n_lineal=1,
        mating_chains=(cf.MatingChain(N_mu=3, N_o=1),),
        position_a="terminal-mating",
        position_b="sink",
    )
    assert properties.transmission_exponent == 0
    assert zero(oracle.cov_g("m", "s") - cf.cov_genetic(properties, V_A, rho_g, rho_y))
    assert zero(oracle.cov_y("m", "s") - cf.cov_phenotypic(properties, V_A, rho_g, rho_y))
    # written out, so a change of value is visible and not just a re-derivation
    assert zero(oracle.cov_g("m", "s") - V_A * rho_g * rho_y * (1 + rho_y) / 2)
    assert zero(oracle.cov_y("m", "s") - V_A * rho_y**2 * (1 + rho_y) / 2)


def test_the_decomposition_renders_as_a_per_chain_contribution_table(oracles):
    """``Decomposition.to_latex(style="tabular")`` already is the diagnostic artefact.

    A per-chain contribution table is what makes a formula-vs-simulation mismatch diagnosable at a
    glance rather than by reading expressions -- and the tracer already emits one, so this pins
    that it works on the equilibrium models rather than building a second one.

    Half siblings are the case worth looking at: Nagylaki's ``(1 + 2 rho_g + rho_g rho_y)/4``
    decomposes into five routes, one of which is the plain shared-parent term and the rest of
    which arrive through co-paths. A reader who sees only the total has no way to tell which part
    of that is disagreeing with a simulation.
    """
    decomposition = oracles["all-classes"].decompose("a", "h")
    table = decomposition.to_latex(style="tabular")
    assert table.startswith("\\begin{tabular}") and "chain & contribution" in table
    assert table.count("\\\\") >= len(list(decomposition)), "one row per chain, at least"
    # the table's rows must sum to what the engine says, or it is decoration
    assert zero(decomposition.total - oracles["all-classes"].engine.cov("g_a", "g_h"))
    assert len(list(decomposition)) == 5, "the five routes behind the half-sibling multiplier"


def test_the_sibling_ladder_needs_one_more_remating_at_each_rung():
    """0, 1, 2, 3 re-mated individuals across the ladder -- why the classes get rarer.

    Each re-mated individual is a person who formed a second union, so a class needing ``k`` of
    them has a population frequency scaling like the ``k``-th power of the re-mating rate. Across
    full / half / step / step-step that count is exactly 0, 1, 2, 3.

    That is the whole explanation of why step-step siblings will never have a simulation leg: at
    three re-matings they are too rare to sample at feasible ``N``, which leaves the oracle and an
    algebraic identity as the only checks the class will ever have. Worth asserting rather than
    asserting *about*, because it is also what the figures put in front of a reader -- a count they
    can take off the diagram instead of a claim they have to accept.
    """
    from pathmgr.genetics.relatives import SIBLING_LADDER, relationship_class, remated_individuals

    counts = [
        len(remated_individuals(relationship_class(name).build_drawable()))
        for name in SIBLING_LADDER
    ]
    assert counts == [0, 1, 2, 3], dict(zip(SIBLING_LADDER, counts))
    # and it is the middle of the chain that does the re-mating, not the ends
    step_step = relationship_class("step-step siblings").build_drawable()
    assert remated_individuals(step_step) == ("p1", "p2", "p3")
    assert step_step.partners_of("p0") == ("p1",), "an end parent mates once"


def test_the_figure_set_is_drawable_and_its_stand_in_agrees():
    """The classes that get FIGURES must be small enough to draw, and agree with their class row.

    Only the in-scope figure set is held to a size limit -- the sibling ladder plus 'spouses of
    sibs'. The cousin and in-law classes deliberately have no figure (the controller scoped them
    out: no consumer), so they keep the 21-individual comprehensive pedigree, which computes
    perfectly well and simply is not drawn. Asserting drawability for *every* class would be
    asserting something false.

    ``spouses of sibs`` is the one class needing a stand-in. It is declared on the class record
    rather than chosen inside a figure script, so it is checkable here: the small pedigree must
    contain both probands and must give the same covariance, or the figure depicts a different
    model from the one the oracle queried.
    """
    from pathmgr.genetics.relatives import SIBLING_LADDER, class_caption, relationship_class

    figure_set = SIBLING_LADDER + ("spouses of sibs",)
    for name in figure_set:
        entry = relationship_class(name)
        drawable = entry.build_drawable()
        assert len(drawable.individuals) <= 12, (
            f"{name}: {len(drawable.individuals)} individuals is too many to draw legibly"
        )
        for who in (entry.a, entry.b):
            assert who in drawable.individuals, f"{name}: proband {who} missing from the figure"
        caption = class_caption(name)
        assert "\n" in caption and "**" not in caption, f"{name}: malformed caption"

    # only 'spouses of sibs' substitutes a pedigree, and the two must agree
    substituting = [c.name for c in RELATIONSHIP_CLASSES if c.drawable is not None]
    assert substituting == ["spouses of sibs"]
    entry = relationship_class("spouses of sibs")
    small, big = RelativeOracle(entry.build_drawable()), RelativeOracle(entry.build())
    assert zero(small.cov_g(entry.a, entry.b) - big.cov_g(entry.a, entry.b))
    assert zero(small.cov_y(entry.a, entry.b) - big.cov_y(entry.a, entry.b))
    assert len(entry.build().individuals) == 21, "the class pedigree, which cannot be drawn"


def test_the_comprehensive_pedigree_carries_the_whole_sibling_family(oracles):
    """``N_mu = 1, 2, 3, 4`` all present in one pedigree, which is why it was extended.

    ``make_figures.py``'s version of this pedigree stops at three matings. The fourth mating
    ``(r,u)`` and its child ``t`` are this module's addition, and they are what make step-step
    siblings queryable -- the class that will never have a simulation leg.
    """
    pedigree = relationship_class_pedigree()
    assert pedigree.mating_distance("m", "p") == 1  # full sibs a, b
    assert pedigree.mating_distance("m", "q") == 2  # half sibs a, h
    assert pedigree.mating_distance("m", "r") == 3  # step sibs a, s
    assert pedigree.mating_distance("m", "u") == 4  # step-step sibs a, t
    assert not pedigree.has_mating_loop()
    # a has two partners, which is what puts the in-law classes on the same pedigree
    assert set(pedigree.partners_of("a")) == {"ax", "cw"}


def test_the_two_coincidences_arrive_from_different_branches():
    """Full siblings match parent--offspring, avuncular matches grandparent--grandchild.

    The writeup flags both, and they are worth a test precisely because they are coincidences:
    each pair comes from a different branch of ``eq:chain-weight-cases`` -- one row has no mating
    chain at all, the other has an ``N_S = 2`` source chain whose weight ``(1+rho_g)/2`` exactly
    replaces the transmission factor the two out-edges removed. A bug that collapsed the branches
    would still reproduce both numbers, so the test asserts the *structures* differ too.
    """
    V_A = sp.Symbol("V_A", positive=True)
    classes = {c.name: c for c in RELATIONSHIP_CLASSES}
    for lineal, collateral in (
        ("parent-offspring", "full siblings"),
        ("grandparent-grandchild", "avuncular"),
    ):
        a, b = classes[lineal].path, classes[collateral].path
        assert zero(
            cf.cov_genetic(a, V_A, RHO_G, RHO_Y) - cf.cov_genetic(b, V_A, RHO_G, RHO_Y)
        ), f"{lineal} and {collateral} should coincide"
        assert not a.mating_chains and b.mating_chains, "...but not for the same reason"


# ======================================================================================
# the worked example
# ======================================================================================
def test_the_path_example_worked_result(oracles):
    """``fig:path-example``, the acceptance criterion's named case, at both levels.

        Cov[g_A, g_B] = V_A rho_g^2 rho_y ((1+rho_g)/2)^4 ((1+rho_y)/2)^2
        Cov[y_A, y_B] = V_A rho_g^2 rho_y ((1+rho_g)/2)^3 ((1+rho_y)/2)^3

    Written out literally as the writeup evaluates them, rather than assembled from
    :mod:`~pathmgr.genetics.closed_forms`, so this stands even if the generic machinery is wrong.
    ``A`` is a source and takes ``C_A = (1+rho_y)/(1+rho_g)``; ``B`` is a sink and takes 1, and
    that one correction is the entire difference between the two lines -- it trades a
    ``(1+rho_g)/2`` for a ``(1+rho_y)/2``.
    """
    oracle = oracles["path-example"]
    eq = oracle.equilibrium
    V_A, rho_y, rho_g = eq.V_A, eq.rho_y, eq.rho_g_symbol
    T_g, T_y = (1 + rho_g) / 2, (1 + rho_y) / 2

    want_g = V_A * rho_g**2 * rho_y * T_g**4 * T_y**2
    assert zero(oracle.cov_g("A", "B") - want_g), (
        f"genetic: {sp.factor(oracle.cov_g('A', 'B'))}"
    )
    want_y = V_A * rho_g**2 * rho_y * T_g**3 * T_y**3
    assert zero(oracle.cov_y("A", "B") - want_y), (
        f"phenotypic: {sp.factor(oracle.cov_y('A', 'B'))}"
    )


def test_the_path_example_also_matches_the_generic_path_product(oracles):
    """The same example assembled from the generic formulas, as the writeup assembles it.

    ``sum_i N_Lin_i = 2 + 3 + 1 = 6``, ``sum_j N_o_j = 0 + 2 = 2``, and the two mating chains
    weigh ``rho_g rho_y`` (the sink, ``N_mu = 2``) and ``rho_g ((1+rho_y)/2)^2`` (the source,
    ``N_mu = 3``). Checking the worked answer twice -- once literal, once generic -- is what
    distinguishes "the machinery is right" from "this one case is right".
    """
    oracle = oracles["path-example"]
    eq = oracle.equilibrium
    rho_g = eq.rho_g_symbol
    properties = cf.PathProperties(
        n_lineal=6,
        mating_chains=(cf.MatingChain(N_mu=2, N_o=0), cf.MatingChain(N_mu=3, N_o=2)),
        position_a="source",
        position_b="sink",
    )
    assert properties.transmission_exponent == 4
    assert zero(
        cf.chain_weight(2, 0, rho_g, eq.rho_y) - rho_g * eq.rho_y
    ), "the sink chain's weight"
    assert zero(
        cf.chain_weight(3, 2, rho_g, eq.rho_y) - rho_g * ((1 + eq.rho_y) / 2) ** 2
    ), "the source chain's weight"
    assert zero(
        oracle.cov_g("A", "B") - cf.cov_genetic(properties, eq.V_A, rho_g, eq.rho_y)
    )
    assert zero(
        oracle.cov_y("A", "B") - cf.cov_phenotypic(properties, eq.V_A, rho_g, eq.rho_y)
    )


# ======================================================================================
# tab:g-only-cov, and the asymmetry it exists to show
# ======================================================================================
def test_the_g_only_covariance_table(oracles):
    """``tab:g-only-cov``: all four readings of a mate pair and a parent--offspring pair.

    Including the two mixed ones, which is where the asymmetry lives: a parent's *phenotype*
    predicts the genetic value their child received from the **other** parent, because assortment
    matched the parents on phenotype -- while a parent's genetic value does not predict the
    child's environment. So ``Cov[y_parent, g_child] > Cov[g_parent, y_child]``, and an
    implementation that symmetrised the mixed case would pass every other test in this file.
    """
    oracle = oracles["collateral"]
    eq = oracle.equilibrium
    V_A, V_Y, rho_y, rho_g = eq.V_A, eq.V_Y_symbol, eq.rho_y, eq.rho_g_symbol
    mother, child = "i0_0", "i1_0"
    partner = "i0_1"

    # mate pair
    assert zero(oracle.cov_g(mother, partner) - rho_g * V_A)
    assert zero(oracle.cov_gy(mother, partner) - rho_y * V_A)
    assert zero(oracle.cov_gy(partner, mother) - rho_y * V_A)  # symmetric here
    assert zero(
        eq.compact(oracle.engine.cov(f"y_{mother}", f"y_{partner}"), basis="V_Y")
        - rho_y * V_Y
    )

    # parent -- offspring
    assert zero(oracle.cov_g(mother, child) - V_A * (1 + rho_g) / 2)
    assert zero(oracle.cov_gy(mother, child) - V_A * (1 + rho_g) / 2)  # Cov[g_m, y_o]
    assert zero(oracle.cov_gy(child, mother) - V_A * (1 + rho_y) / 2)  # Cov[g_o, y_m]
    assert zero(oracle.cov_y(mother, child) - V_A * (1 + rho_y) / 2)

    # the asymmetry, stated as an inequality rather than two equalities
    difference = sp.simplify(
        oracle.cov_gy(child, mother) - oracle.cov_gy(mother, child)
    )
    assert zero(difference - V_A * (rho_y - rho_g) / 2)
    # and rho_y > rho_g, since rho_g = rho_y h^2 and h^2 < 1
    assert sp.simplify((eq.rho_y - eq.rho_g).subs({eq.V_A: 3, eq.V_E: 2, eq.rho_y: 1})) > 0


def test_the_segregation_variance_is_eq_g_seg_var(oracles):
    """``eq:g-seg-var``: ``Var[g_perp] = V_A(1 - rho_g)/2``, and it is what the model carries."""
    oracle = oracles["collateral"]
    eq = oracle.equilibrium
    rho_g = eq.rho_g_symbol
    assert zero(eq.compact(eq.V_K) - eq.V_A * (1 - rho_g) / 2)
    # and it is on the disturbance node of a non-founder, uncorrelated with both parents
    assert zero(oracle.engine.var("s_i1_0") - eq.V_K)
    for parent in ("i0_0", "i0_1"):
        assert oracle.engine.cov("s_i1_0", f"g_{parent}") == 0


# ======================================================================================
# the notebook-facing entry point
# ======================================================================================
def test_the_decomposition_itemizes_the_entry_points_the_weight_averages(oracles):
    """The in-law pair's four Wright chains ARE ``eq:chain-weight``'s four entry points.

    This is the test that makes the decomposition worth exposing. ``eq:chain-weight`` averages
    ``c`` over entry points: two out-edges give ``2 x 2 = 4`` ways in, and the tracer -- which
    knows nothing about entry points -- enumerates exactly four chains, each crossing the middle
    couple's co-path, and their sum is the engine's total. The closed form's binomial average and
    the tracer's enumeration are the same object seen twice.
    """
    oracle = oracles["in-law"]
    decomposition = oracle.decompose("p0", "p2")
    chains = list(decomposition)
    assert len(chains) == 4, [str(c) for c in chains]
    assert zero(decomposition.total - oracle.engine.cov("g_p0", "g_p2"))
    # every one of them goes through the married couple's co-path
    assert all("y_x" in str(chain) and "y_z" in str(chain) for chain in chains)


def test_the_oracle_reports_covariances_in_the_tables_own_notation(oracles):
    """Compaction puts a result in ``(V_A, rho_g, rho_y)``, which is what the table is written in.

    And it is checked by substitution rather than trusted: ``compact`` puts its own output back
    through :meth:`definitions` and refuses to return anything that changed the value.
    """
    oracle = oracles["sibs-2"]
    eq = oracle.equilibrium
    compacted = oracle.cov_g("c0", "c1")
    raw = oracle.cov_g("c0", "c1", compact=False)
    assert eq.rho_g_symbol in compacted.free_symbols
    assert eq.rho_g_symbol not in raw.free_symbols
    assert eq.V_E in raw.free_symbols
    # the same value, said two ways
    assert zero(compacted.subs(eq.definitions()) - raw)


def test_compaction_refuses_an_unknown_basis(oracles):
    with pytest.raises(ValueError, match="basis must be"):
        oracles["sibs-2"].equilibrium.compact(sp.Integer(1), basis="V_P")


def test_substituting_values_goes_through_the_models_own_symbols(oracles):
    """``at()`` exists because a freshly-built ``sp.Symbol`` silently fails to substitute.

    A ``Symbol("V_A")`` without the model's ``positive=True`` does not compare equal to the
    model's, so ``subs`` against it changes nothing and returns an expression that still looks
    like an answer. This pins both halves: the naive route quietly does nothing, and ``at`` works.
    """
    oracle = oracles["sibs-2"]
    expression = oracle.cov_g("c0", "c1")
    naive = expression.subs({sp.Symbol("V_A"): 0.4})  # no assumptions -- a different symbol
    assert naive == expression, "if this ever starts working, the footgun is gone"

    value = oracle.at(expression, V_A=sp.Rational(2, 5), rho_g=sp.Rational(1, 10), rho_y=sp.Rational(3, 10))
    # (1 + 2*0.1 + 0.1*0.3)/4 * 0.4
    assert value == sp.Rational(2, 5) * (1 + 2 * sp.Rational(1, 10)
                                        + sp.Rational(1, 10) * sp.Rational(3, 10)) / 4

    with pytest.raises(KeyError, match="unknown symbol"):
        oracle.at(expression, V_P=1.0)


def test_only_three_symbols_ever_survive_compaction(oracles):
    """Every class, both levels, depends on ``V_A``, ``rho_g``, ``rho_y`` and nothing else.

    A guarantee the notebook side asked for, and worth pinning rather than observing: if ``V_Y`` or
    ``V_E`` could appear in some rows and not others, a caller would have to know which before
    deciding whether a measured ``V_Y`` mattered. They cannot. The compact basis eliminates
    ``V_E`` by construction, and ``V_Y`` only ever reappears if the ``"V_Y"`` basis is asked for
    explicitly -- which is the one sensible way to read the self pair at the phenotypic level.
    """
    allowed = {"V_A", "rho_g", "rho_y"}
    for entry in RELATIONSHIP_CLASSES:
        oracle = _oracle_for(entry, oracles)
        got = {str(sym) for sym in oracle.cov_g(entry.a, entry.b).free_symbols}
        assert got <= allowed, f"{entry.name} Cov[g] leaked {got - allowed}"
        if entry.a == entry.b:
            continue  # the self pair's phenotypic reading is V_Y, by design
        got = {str(sym) for sym in oracle.cov_y(entry.a, entry.b).free_symbols}
        assert got <= allowed, f"{entry.name} Cov[y] leaked {got - allowed}"


def test_at_raises_on_an_inconsistent_over_determination(oracles):
    """``V_Y = V_A + V_E`` is an identity of the model, so violating it is an error, not a choice.

    Over-determining is the intended use -- a measured ``rho_g`` is deliberately allowed to differ
    from ``rho_y h^2``, since that departure is what the comparison against simulation exists to
    measure. But ``V_Y = V_A + V_E`` is a different kind of statement: ``GE-indep`` makes
    ``Cov[g,e]`` zero, so the model has no covariance term. An *empirically* measured ``V_Y``
    picks one up, and a drift of about 1% has been seen in real validation numbers -- big enough
    to swamp the effects being chased, and invisible if the helper silently picked one value.

    So: consistent values pass, an inconsistent pair raises with both numbers and the relative
    difference, a looser tolerance admits it, and ``tolerance=None`` skips the check outright.
    """
    oracle = oracles["sibs-3"]
    expression = oracle.cov_g("c0", "c2")
    consistent = dict(V_A=0.4, V_E=0.6, V_Y=1.0, rho_y=0.3, rho_g=0.11)
    answer = oracle.at(expression, **consistent)

    drifted = dict(consistent, V_Y=1.005)  # half a percent of realized Cov[g,e]
    with pytest.raises(ValueError, match="inconsistent values"):
        oracle.at(expression, **drifted)
    # the message has to carry the numbers, or it cannot be acted on
    try:
        oracle.at(expression, **drifted)
    except ValueError as error:
        assert "0.498%" in str(error) and "V_A + V_E" in str(error)
        assert "rho_g" in str(error), "and which symbols the expression actually depends on"

    # both escape hatches give the same answer, since V_Y does not appear in this expression
    assert oracle.at(expression, tolerance=0.01, **drifted) == answer
    assert oracle.at(expression, tolerance=None, **drifted) == answer


def test_at_does_not_police_the_relation_it_exists_to_measure(oracles):
    """A realized ``rho_g`` that differs from ``rho_y h^2`` must pass -- that is the whole point.

    Enforcing ``rho_g = rho_y V_A / V_Y`` would make the helper refuse exactly the comparison it
    was built for: the simulator's pairing is a rank-matching copula, not a bivariate normal, so
    realized ``rho_g`` lands near but not on the nominal value, and feeding the measured one in is
    how the theory gets evaluated at what the simulation actually did.
    """
    oracle = oracles["sibs-3"]
    expression = oracle.cov_g("c0", "c2")
    nominal = 0.3 * 0.4 / 1.0  # rho_y * V_A / V_Y = 0.12
    realized = 0.113  # what a finite sample actually produced
    assert oracle.at(expression, V_A=0.4, V_E=0.6, V_Y=1.0, rho_y=0.3, rho_g=realized) != (
        oracle.at(expression, V_A=0.4, V_E=0.6, V_Y=1.0, rho_y=0.3, rho_g=nominal)
    ), "the measured value is the one that gets used"


def test_the_oracle_rejects_an_unknown_individual(oracles):
    with pytest.raises(KeyError, match="unknown individual"):
        oracles["sibs-2"].cov_g("c0", "nobody")


def test_explain_flags_a_covarying_pair_it_calls_unrelated(oracles):
    """Step siblings are ``"unrelated"`` by IBD position and still covary.

    ``relationship()`` answers a question about common ancestors; a reader of a notebook is
    asking about covariance. Those differ exactly here, so the report says so rather than
    printing "unrelated" above a non-zero number.
    """
    report = oracles["sibs-3"].explain("c0", "c2")
    assert "unrelated" in report
    assert "is NOT zero" in report
    assert "N_mu  = inf" in report


def test_explain_reports_the_self_pair_as_V_Y(oracles):
    """The self pair's phenotypic variance reads ``V_Y``, not ``rho_y V_A / rho_g``."""
    report = oracles["collateral"].explain("i0_0", "i0_0")
    assert "Cov[y_i0_0, y_i0_0] = V_Y" in report
    assert "N_mu  = 0" in report


# ======================================================================================
# the invariant the whole comparison rests on
# ======================================================================================
def test_closed_forms_never_imports_the_engine():
    """The two sides of the comparison must stay independent, checked structurally.

    :mod:`pathmgr.genetics.closed_forms` is a hand transcription of the writeup's algebra. The
    tests above are worth something only because it cannot consult the engine -- if someone ever
    "helpfully" makes it call :class:`RAMEngine`, or import the oracle, every assertion in this
    file keeps passing and silently stops checking anything. That is the worst kind of regression:
    a green suite that has quietly become a tautology.

    Checked by reading the module's imports rather than by grepping its text, so a mention in a
    docstring -- there is one, pointing at ``Model`` for the reader -- does not trip it, and an
    import hidden inside a function does not slip past.
    """
    source = pathlib.Path(cf.__file__).read_text()
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # level > 0 is a relative import; record it as written so ".relatives" is visible
            imported.add("." * node.level + (node.module or ""))
    forbidden = {name for name in imported if "ram" in name or "tracing" in name}
    forbidden |= {name for name in imported if "relatives" in name or "model" in name}
    assert not forbidden, f"closed_forms.py must stay engine-free, but imports {forbidden}"
    assert imported <= {"__future__", "dataclasses", "sympy"}, (
        f"unexpected imports in closed_forms.py: {imported}"
    )


# ======================================================================================
# helpers
# ======================================================================================
def _oracle_for(entry, oracles: dict[str, RelativeOracle]) -> RelativeOracle:
    """Reuse a fixture oracle where the pedigree matches, so ``Sigma`` is built once per shape."""
    by_class = {
        "self": "collateral",
        "parent-parent": "collateral",
        "parent-offspring": "collateral",
        "grandparent-grandchild": "collateral",
        "avuncular": "collateral",
        "first cousins": "collateral",
        "full siblings": "sibs-1",
        "half siblings": "sibs-2",
        "step siblings": "sibs-3",
        "step-step siblings": "sibs-4",
        "parents of a married couple": "in-law",
        "half cousins": "all-classes",
        "step cousins": "all-classes",
        "step-child": "all-classes",
        "mother-in-law": "all-classes",
        "spouses of sibs": "all-classes",
    }
    return oracles[by_class[entry.name]]
