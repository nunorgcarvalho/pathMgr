"""The allele motif on the document's scale: centered alleles of variance ``p_k q_k``.

Every expected value below is written out by hand from ``relative_covariance.tex`` (sections
1.4 and 3.2), in the model's own symbols but never through the motif's ``V_A``/``V_P``
properties, so a mistake in those cannot hide behind itself:

- ``tab:am-pair-within``: within one ``t = 0`` mate, ``Var[x_k] = 2 p_k q_k``,
  ``Cov[x_k, g] = Cov[x_k, y] = 2 p_k q_k beta_k``, ``Var[g] = V_A0 = sum_k 2 p_k q_k beta_k^2``;
- ``tab:am-pair-between`` and R52: across the mates, every entry is the product of the two
  ``y``-columns times ``rho_y / V_Y0``, so ``Cov[x_mk, x_pl] = 4 p_k q_k p_l q_l beta_k beta_l
  rho_y / V_Y0``;
- ``eq:seg-var-allele`` / ``eq:seg-var-x``: ``Var[x_perp(u)] = (p_k q_k - D_k/k) / 2`` and
  ``Var[x_perp] = p_k q_k - D_k/k`` with ``D_k/k`` the TRANSMITTING PARENT's covariance between
  its two alleles. In the ``t = 0`` mates' child that is ``D^(0)_k/k = 0``; in a grandchild it is
  the child generation's ``D^(1)_k/k = Cov[x_mk, x_pk] / 4 = p_k^2 q_k^2 beta_k^2 rho_y / V_Y0``,
  which is where an error would hide, so the motif is also built two generations deep.
"""

import pytest
import sympy as sp

import pathmgr as pm
from pathmgr.genetics import allele_motif


def zero(expr) -> bool:
    """Exact for rational functions, and fast where ``simplify`` is not: the two-generation
    expressions run to thousands of operations."""
    return sp.cancel(sp.together(expr)) == 0


@pytest.fixture(scope="module")
def one():
    motif = allele_motif(n_variants=2, alleles="unstandardized")
    return motif, pm.RAMEngine(motif.model)


@pytest.fixture(scope="module")
def two():
    motif = allele_motif(n_variants=2, alleles="unstandardized", n_generations=2)
    return motif, pm.RAMEngine(motif.model)


def by_hand(motif):
    """``a_k = p_k q_k``, ``V_A0``, ``V_Y0`` written from the symbols, not read from the motif."""
    a = [pk * qk for pk, qk in zip(motif.p, motif.q)]
    V_A0 = sp.Add(*[2 * ak * b**2 for ak, b in zip(a, motif.betas)])
    return a, V_A0, V_A0 + motif.V_E


def test_the_scale_is_stated_and_the_symbols_are_the_documents():
    motif, _ = (allele_motif(n_variants=2, alleles="unstandardized"), None)
    assert motif.alleles == "unstandardized"
    assert [s.name for s in motif.p] == ["p_0", "p_1"] and [s.name for s in motif.q] == ["q_0", "q_1"]
    assert all(s.is_positive for s in (*motif.p, *motif.q))
    # q_k = 1 - p_k is recorded as a side relation, not substituted
    subs = motif.model.substitutions()
    assert all(subs[q] == 1 - p for p, q in zip(motif.p, motif.q))
    with pytest.raises(ValueError, match="alleles must be one of"):
        allele_motif(alleles="scaled")
    with pytest.raises(ValueError, match="generation"):
        allele_motif(n_generations=0)


def test_within_one_mate_at_t0(one):
    """tab:am-pair-within, every cell."""
    motif, eng = one
    a, V_A0, V_Y0 = by_hand(motif)
    b = motif.betas
    for i in motif.founders:
        for k in (0, 1):
            assert zero(eng.var(motif.x(i, k)) - 2 * a[k])
            assert zero(eng.cov(motif.x(i, k), motif.g(i)) - 2 * a[k] * b[k])
            assert eng.cov(motif.x(i, k), motif.e(i)) == 0
            assert zero(eng.cov(motif.x(i, k), motif.y(i)) - 2 * a[k] * b[k])
            for origin in ("mat", "pat"):
                assert zero(eng.var(motif.z(i, origin, k)) - a[k])
        assert eng.cov(motif.x(i, 0), motif.x(i, 1)) == 0
        assert zero(eng.var(motif.g(i)) - V_A0)
        assert eng.cov(motif.g(i), motif.e(i)) == 0
        assert zero(eng.cov(motif.g(i), motif.y(i)) - V_A0)
        assert zero(eng.var(motif.y(i)) - V_Y0)
    # the motif's own V_A agrees with the hand form
    assert zero(motif.V_A - V_A0)


def test_between_the_mates_at_t0(one):
    """tab:am-pair-between (x 1/ (rho_y / V_Y0)), R52 and R54."""
    motif, eng = one
    a, V_A0, V_Y0 = by_hand(motif)
    b, rho, V_E = motif.betas, motif.rho_y, motif.V_E
    c = rho / V_Y0
    for k in (0, 1):
        for l in (0, 1):
            assert zero(eng.cov(motif.x("m", k), motif.x("p", l)) - 4 * a[k] * a[l] * b[k] * b[l] * c)
        assert zero(eng.cov(motif.x("m", k), motif.g("p")) - 2 * a[k] * b[k] * V_A0 * c)
        assert zero(eng.cov(motif.x("m", k), motif.e("p")) - 2 * a[k] * b[k] * V_E * c)
        assert zero(eng.cov(motif.x("m", k), motif.y("p")) - 2 * a[k] * b[k] * V_Y0 * c)
    assert zero(eng.cov(motif.g("m"), motif.g("p")) - V_A0**2 * c)
    assert zero(eng.cov(motif.g("m"), motif.e("p")) - V_A0 * V_E * c)
    assert zero(eng.cov(motif.e("m"), motif.e("p")) - V_E**2 * c)
    assert zero(eng.cov(motif.y("m"), motif.y("p")) - V_Y0**2 * c)
    # R54: rho_g = rho_y V_A0 / V_Y0
    assert zero(eng.corr(motif.g("m"), motif.g("p")) - rho * V_A0 / V_Y0)


def test_the_t0_childs_segregation_residuals(one):
    """eq:seg-var-allele and eq:seg-var-x at t + 1 = 1, where the parents' D^(0)_k/k is 0."""
    motif, eng = one
    a, _, _ = by_hand(motif)
    for k in (0, 1):
        for parent in motif.founders:
            assert eng.cov(motif.z(parent, "mat", k), motif.z(parent, "pat", k)) == 0
        for origin in ("mat", "pat"):
            assert zero(eng.var(motif.s("o", origin, k)) - a[k] / 2)
        x_perp = eng.var(motif.s("o", "mat", k)) + eng.var(motif.s("o", "pat", k)) \
            + 2 * eng.cov(motif.s("o", "mat", k), motif.s("o", "pat", k))
        assert zero(x_perp - a[k])


def test_the_childs_disequilibrium_and_its_constant_allele_variance(one):
    """D^(1) in the t = 0 mates' child, and Constant-freq coming back out of the model."""
    motif, eng = one
    a, V_A0, V_Y0 = by_hand(motif)
    b, rho = motif.betas, motif.rho_y
    z = lambda origin, k: motif.z("o", origin, k)  # noqa: E731
    for k in (0, 1):
        # derived, not specified: the child's allele keeps variance p_k q_k
        for origin in ("mat", "pat"):
            assert zero(eng.var(z(origin, k)) - a[k])
        # Hardy-Weinberg disequilibrium D^(1)_k/k = Cov[x_mk, x_pk] / 4
        assert zero(eng.cov(z("mat", k), z("pat", k)) - a[k] ** 2 * b[k] ** 2 * rho / V_Y0)
        # eq:x-from-D: Var[x_k] = 2 (D_kk + D_k/k) with D_kk = p_k q_k
        assert zero(eng.var(motif.x("o", k)) - 2 * (a[k] + a[k] ** 2 * b[k] ** 2 * rho / V_Y0))
    # non-gametic D^(1)_k/l across the gametes, both ways round; gametic D^(1)_kl is zero
    D = a[0] * a[1] * b[0] * b[1] * rho / V_Y0
    assert zero(eng.cov(z("mat", 0), z("pat", 1)) - D)
    assert zero(eng.cov(z("pat", 0), z("mat", 1)) - D)
    assert eng.cov(z("mat", 0), z("mat", 1)) == 0 and eng.cov(z("pat", 0), z("pat", 1)) == 0
    # V_A^(1) = V_A0 (1 + rho_g0 / 2)
    assert zero(eng.var(motif.g("o")) - V_A0 * (1 + rho * V_A0 / V_Y0 / 2))


def test_the_grandchilds_segregation_variance_carries_D1(two):
    """eq:seg-var-allele at t + 1 = 2: the transmitting parents' alleles ARE correlated now."""
    motif, eng = two
    a, _, V_Y0 = by_hand(motif)
    b, rho = motif.betas, motif.rho_y
    assert motif.generation == {"mm": 0, "mp": 0, "pm": 0, "pp": 0, "m": 1, "p": 1, "o": 2}
    assert motif.parents["o"] == ("m", "p") and motif.parents["m"] == ("mm", "mp")
    for k in (0, 1):
        D1 = a[k] ** 2 * b[k] ** 2 * rho / V_Y0
        for parent in ("m", "p"):
            assert zero(eng.cov(motif.z(parent, "mat", k), motif.z(parent, "pat", k)) - D1)
        for origin in ("mat", "pat"):
            assert zero(eng.var(motif.s("o", origin, k)) - (a[k] - D1) / 2)
            # and still p_k q_k for the allele itself: Constant-freq is derived at every depth
            assert zero(eng.var(motif.z("o", origin, k)) - a[k])
        assert eng.cov(motif.s("o", "mat", k), motif.s("o", "pat", k)) == 0
    # the children's co-path is declared by its correlation and resolved at V_Y1 (their variances
    # are equal, so Corr = rho_y is Cov = rho_y Var)
    assert zero(eng.var(motif.y("m")) - eng.var(motif.y("p")))
    assert zero(eng.cov(motif.y("m"), motif.y("p")) - rho * eng.var(motif.y("m")))


def test_the_g_level_model_neglects_a_per_variant_term_from_generation_two(two):
    """Holding V_K = V_A0 / 2 is the g-level approximation; here is the term it drops.

    At generation 2 the allele-level V_A is the g-level recursion's value minus
    ``sum_k beta_k^4 p_k^2 q_k^2 rho_y / V_Y0`` -- the segregation variance lost to the parents'
    Hardy-Weinberg disequilibrium, of order 1/M of the total.
    """
    motif, eng = two
    a, V_A0, V_Y0 = by_hand(motif)
    b, rho, V_E = motif.betas, motif.rho_y, motif.V_E
    V_A1 = V_A0 + rho * V_A0**2 / (2 * V_Y0)
    assert zero(eng.var(motif.g("m")) - V_A1)
    V_Y1 = V_A1 + V_E
    g_level = V_A0 / 2 + V_A1 * (1 + rho * V_A1 / V_Y1) / 2
    lost = sp.Add(*[b[k] ** 4 * a[k] ** 2 * rho / V_Y0 for k in (0, 1)])
    assert zero(eng.var(motif.g("o")) - (g_level - lost))


def test_the_standardized_motif_is_the_unstandardized_one_at_p_q_one_half():
    std = allele_motif(n_variants=2)
    uns = allele_motif(n_variants=2, alleles="unstandardized")
    half = {**{p: sp.Rational(1, 2) for p in uns.p}, **{q: 1 for q in uns.q}}   # p q = 1/2
    e_std, e_uns = pm.RAMEngine(std.model), pm.RAMEngine(uns.model)
    for x, y in (("z_mat_o_0", "z_pat_o_0"), ("x_m_0", "x_p_1"), ("g_o", "g_o"), ("s_mat_o_1", "s_mat_o_1")):
        assert zero(e_uns.cov(x, y).subs(half) - e_std.cov(x, y)), (x, y)


def test_both_engines_agree_on_the_unstandardized_motif(two):
    """The battery covers the one-generation motif pair by pair; here, the deep one's key entries."""
    motif, eng = two
    tracer = pm.WrightTracer(motif.model, max_chains=500_000)
    for x, y in [
        (motif.z("m", "mat", 0), motif.z("m", "pat", 0)),
        (motif.s("o", "mat", 1), motif.s("o", "mat", 1)),
        (motif.x("mm", 0), motif.x("pp", 1)),
    ]:
        assert zero(tracer.cov(x, y) - eng.cov(x, y)), f"Cov[{x}, {y}]"
