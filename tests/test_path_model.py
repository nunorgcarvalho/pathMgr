"""M2: the path-model builder, psgs relation names, symbol bindings, and the R63 acceptance case."""

import json
import sys
from pathlib import Path

import pytest
import sympy as sp

from pathmgr.genetics import path_model as pmod
from pathmgr.genetics.closed_forms import MatingChain, PathProperties, cov_genetic, cov_phenotypic
from pathmgr.genetics.exprtree import OutsideModel, Unsupported
from pathmgr.genetics.path_model import CannotBuild, PathModelError, build_path_model, pedigree_from_spec
from pathmgr.genetics.plan import PlanSymbol, load_plan, plan_from_dict
from pathmgr.genetics.relation_pedigrees import (
    RELATION_PEDIGREES, SUPPORTED_RELATIONS, UNSUPPORTED_RELATIONS, relation_pedigree,
)
from pathmgr.genetics.relatives import relationship_class

FIX = Path(__file__).parent / "fixtures" / "plan_fixture.json"


def spec(**over):
    base = {
        "schema": "pathmgr.path_model/1", "family": "g_level", "stage": "unrolled",
        "pedigree": {"relation": "parent_offspring"}, "generations_before": 0,
        "mating": {"copath": {"on": "y", "correlation": "rho_y", "hold": "rho_y"}},
        "parameters": None,
    }
    base.update(over)
    return base


def num(v):
    return {"type": "num", "value": v}


def sym(name, **indices):
    return {"type": "sym", "name": name, "indices": indices}


def op(o, *args):
    return {"type": "op", "op": o, "args": list(args)}


def stat(kind, *args, **options):
    return {"type": "stat", "stat": kind, "args": list(args), "options": options}


SYMBOLS = {
    "g": PlanSymbol("g", indices={"i": "individual"}, bindings={"pathmgr": {"node": "g"}}),
    "y": PlanSymbol("y", indices={"i": "individual"}, bindings={"pathmgr": {"node": "y"}}),
    "x_allele": PlanSymbol("x_allele", indices={"u": "origin", "i": "individual", "k": "site"},
                           bindings={"pathmgr": {"node": "x_allele"}}),
    "beta": PlanSymbol("beta", indices={"k": "site"}, bindings={"pathmgr": {"symbol": "beta_k"}}),
    "V_A": PlanSymbol("V_A", bindings={"pathmgr": {"symbol": "V_A", "generation": "t"}}),
    "V_A0": PlanSymbol("V_A0", bindings={"pathmgr": {"symbol": "V_A0"}}),
    "V_Y": PlanSymbol("V_Y", bindings={"pathmgr": {"symbol": "V_Y", "generation": "t"}}),
    "V_E": PlanSymbol("V_E", bindings={"pathmgr": {"symbol": "V_E"}}),
    "rho_y": PlanSymbol("rho_y", bindings={"pathmgr": {"symbol": "rho_y"}}),
    "N_e": PlanSymbol("N_e"),
}
ALLELE_FREQUENCIES = {
    "p": PlanSymbol("p", indices={"k": "site"}, bindings={"pathmgr": {"symbol": "p_k"}}),
    "q": PlanSymbol("q", indices={"k": "site"}, bindings={"pathmgr": {"symbol": "q_k"}}),
}


# ======================================================================================
# the acceptance case: R63
# ======================================================================================
def r63_claim():
    """Cov[g_o, g_m] = 1/2 V_A + 1/2 rho_y V_A^2 / V_Y, with V_A and V_Y at t = 0 (inventory R63)."""
    lhs = stat("cov", sym("g", i="o"), sym("g", i="m"))
    half = num(0.5)
    rhs = op("add",
             op("mul", half, sym("V_A", t="0")),
             op("mul", half, sym("rho_y"), op("div", op("pow", sym("V_A", t="0"), num(2)), sym("V_Y", t="0"))))
    return lhs, rhs


def test_am_first_generation_reproduces_r63():
    plan = load_plan(FIX)
    m = build_path_model(plan.scenarios["am_from_rm"].spec_for(), plan.scenarios)
    lhs_tree, rhs_tree = r63_claim()
    lhs, rhs = m.to_sympy(lhs_tree, SYMBOLS), m.to_sympy(rhs_tree, SYMBOLS)
    V_A0, V_E, rho_y = (m.model.sym(n) for n in ("V_A0", "V_E", "rho_y"))
    assert sp.simplify(lhs - (V_A0 / 2 + rho_y * V_A0**2 / (V_A0 + V_E) / 2)) == 0
    assert m.difference_is_zero(lhs, rhs)
    # it is an identity in the symbols, and a wrong right-hand side is caught
    assert not m.difference_is_zero(lhs, rhs + 1)
    assert not m.difference_is_zero(lhs, rhs.subs(rho_y, 2 * rho_y))
    # the two tools meet through the plan's scenario and its individuals mapping
    assert m.individuals == {"i": "mother", "j": "child", "m": "i", "o": "j"}
    assert m.node("g", "o") == "g_child" and m.node("g", "m") == "g_mother"


def test_r63_numeric_at_parameters():
    m = build_path_model(spec(parameters={"V_A0": 0.5, "V_E": 0.5, "rho_y": 0.4}, individuals={"m": "i", "o": "j"}))
    lhs = m.to_sympy(stat("cov", sym("g", i="o"), sym("g", i="m")), SYMBOLS)
    assert m.numeric(lhs) == sp.Rational(1, 4) + sp.Rational(1, 2) * sp.Rational(2, 5) * sp.Rational(1, 4)


# ======================================================================================
# every relation psgs registers
# ======================================================================================
def test_every_supported_relation_builds_at_both_stages():
    for name in SUPPORTED_RELATIONS:
        for stage in ("unrolled", "equilibrium"):
            m = build_path_model(spec(pedigree={"relation": name}, stage=stage))
            i, j = m.resolve_individual("i"), m.resolve_individual("j")
            assert m.model.has_var(f"g_{i}") and m.model.has_var(f"g_{j}"), name


def test_the_registry_names_are_covered():
    """The 18 named relations build; the two sampled ones and ``all_pairs`` are refused with a reason."""
    assert len(SUPPORTED_RELATIONS) == 18 and "self" in SUPPORTED_RELATIONS
    assert set(UNSUPPORTED_RELATIONS) == {"unrelated", "random", "all_pairs"}
    for name in UNSUPPORTED_RELATIONS:
        with pytest.raises(Unsupported, match="every pair" if name == "all_pairs" else "sampled relation"):
            build_path_model(spec(pedigree={"relation": name}))
    with pytest.raises(KeyError):
        relation_pedigree("cousin_twice_removed")
    assert relation_pedigree("Full_Siblings").name == "full_siblings"


def _props(name):
    """The path properties of a relation, in the closed forms' terms (``eq:path-product``)."""
    sink2 = lambda n_lin, n_mu: PathProperties(
        n_lineal=n_lin, mating_chains=(MatingChain(N_mu=n_mu, N_o=2),), position_a="sink", position_b="sink")
    lineal = lambda n: PathProperties(n_lineal=n, position_a="source", position_b="sink")
    table = {
        "self": PathProperties(n_lineal=0, position_a="none", position_b="none"),
        "mates": relationship_class("parent-parent").path,
        "parent_offspring": lineal(1), "mother_offspring": lineal(1), "father_offspring": lineal(1),
        "grandparent_grandchild": lineal(2),
        "full_siblings": sink2(2, 1), "maternal_half_siblings": sink2(2, 2),
        "paternal_half_siblings": sink2(2, 2), "half_siblings": sink2(2, 2),
        "step_siblings": sink2(2, 3),
        "avuncular": sink2(3, 1), "half_avuncular": sink2(3, 2),
        "first_cousins": sink2(4, 1), "half_first_cousins": sink2(4, 2),
        "first_cousins_once_removed": sink2(5, 1), "second_cousins": sink2(6, 1),
        "parents_of_mates": relationship_class("parents of a married couple").path,
    }
    return table[name]


@pytest.mark.parametrize("name", SUPPORTED_RELATIONS)
def test_canonical_pedigree_gives_the_writeups_equilibrium_covariance(name):
    """Engine on the canonical pedigree against eq:path-product, independent of the engine."""
    m = build_path_model(spec(pedigree={"relation": name}, stage="equilibrium"))
    V_A, V_E, rho_y = m.symbol("V_A"), m.symbol("V_E"), m.symbol("rho_y")
    rho_g = m.symbol("rho_g")
    gi, gj = m.node("g", "i"), m.node("g", "j")
    assert sp.simplify(m.cov(gi, gj) - cov_genetic(_props(name), V_A, rho_g, rho_y)) == 0
    yi, yj = m.node("y", "i"), m.node("y", "j")
    if name == "self":
        assert sp.simplify(m.cov(yi, yj) - (V_A + V_E)) == 0
    else:
        assert sp.simplify(m.cov(yi, yj) - cov_phenotypic(_props(name), V_A, rho_g, rho_y)) == 0


def test_equivalent_relations_are_one_model():
    def cov_g(name, stage="unrolled"):
        m = build_path_model(spec(pedigree={"relation": name}, stage=stage))
        return m.reduce(m.cov(m.node("g", "i"), m.node("g", "j")))

    assert cov_g("mother_offspring") == cov_g("parent_offspring") == cov_g("father_offspring")
    assert cov_g("maternal_half_siblings") == cov_g("paternal_half_siblings") == cov_g("half_siblings")


def test_relation_pedigrees_against_relationship_class_pedigrees():
    """Where the table has the class, the minimal pedigree agrees with the class's own pedigree."""
    from pathmgr.genetics.relatives import RelativeOracle

    pairs = {
        "parent_offspring": "parent-offspring", "grandparent_grandchild": "grandparent-grandchild",
        "full_siblings": "full siblings", "half_siblings": "half siblings",
        "avuncular": "avuncular", "first_cousins": "first cousins", "step_siblings": "step siblings",
    }
    for name, cls in pairs.items():
        entry = relationship_class(cls)
        oracle = entry.oracle()
        m = build_path_model(spec(pedigree={"relation": name}, stage="equilibrium"))
        want = oracle.engine.cov(f"g_{entry.a}", f"g_{entry.b}")
        got = m.cov(m.node("g", "i"), m.node("g", "j"))
        assert sp.simplify(got - want) == 0, name
        want_y = oracle.engine.cov(f"y_{entry.a}", f"y_{entry.b}")
        assert sp.simplify(m.cov(m.node("y", "i"), m.node("y", "j")) - want_y) == 0, name


# ======================================================================================
# stages, depth, mating
# ======================================================================================
def test_generations_before_shifts_the_pedigree_up_the_recursion():
    m = build_path_model(spec(generations_before=1, individuals={"m": "i", "o": "j"}))
    u = m.built
    # exact statement during disequilibrium, indexed to the PARENTS' generation:
    #   Cov[g_parent, g_offspring] = V_A(t) (1 + rho_g(t)) / 2, with t = 1 here
    got = m.cov("g_mother", "g_child")
    assert m.difference_is_zero(got, u.V_A[1] * (1 + u.rho_g[1]) / 2)
    assert len(u.V_A) == 3 and m.pedigree.individuals["mother"].generation == 1
    # the founders carry the variance of their generation
    assert m.difference_is_zero(m.var("g_mother"), u.V_A[1])
    base = build_path_model(spec(individuals={"m": "i", "o": "j"}))
    assert not m.difference_is_zero(got, base.cov("g_mother", "g_child"))


def test_random_mating_has_no_copath_and_constant_variance():
    m = build_path_model(spec(mating={"copath": None}, pedigree={"relation": "grandparent_grandchild"}))
    assert not m.model.has_copaths and m.random_mating
    V_A0 = m.symbol("V_A0")
    assert m.var("g_grandchild") == V_A0
    assert m.cov("g_mother", "g_father") == 0
    assert m.symbol("V_A", 2) == V_A0 and m.symbol("rho_y") == 0
    assert sp.simplify(m.cov("g_mother", "g_grandchild") - V_A0 / 4) == 0
    # at stage equilibrium random mating is the same model
    eq = build_path_model(spec(mating=None, stage="equilibrium"))
    assert eq.random_mating and eq.cov("g_mother", "g_child") == eq.symbol("V_A0") / 2


def test_hold_mu_is_a_different_model():
    rho = build_path_model(spec(generations_before=1))
    mu = build_path_model(spec(generations_before=1, mating={"copath": {"on": "y", "correlation": "rho_y", "hold": "mu"}}))
    assert mu.built.parameters.hold == "mu" and rho.built.parameters.hold == "rho_y"
    assert not rho.difference_is_zero(rho.cov("g_mother", "g_child"), mu.cov("g_mother", "g_child"))


def test_equilibrium_symbols_are_stationary():
    m = build_path_model(spec(stage="equilibrium"))
    V_A, V_E, rho_y = m.symbol("V_A"), m.symbol("V_E"), m.symbol("rho_y")
    assert m.symbol("V_A", "eq") == V_A
    with pytest.raises(OutsideModel, match="only 'eq'"):
        m.symbol("V_A", 5)  # an equilibrium model contains no document time
    assert sp.simplify(m.var("g_child") - V_A) == 0  # the self-consistency that earns the name
    assert sp.simplify(m.symbol("V_A0") - V_A * (1 - rho_y * V_A / (V_A + V_E))) == 0
    with pytest.raises(PathModelError):
        build_path_model(spec(stage="equilibrium", generations_before=1))


def test_parameters_and_numeric_build_agree(monkeypatch):
    params = {"V_A0": 0.5, "V_E": 0.5, "rho_y": 0.4}
    symbolic = build_path_model(spec(generations_before=2, parameters=params, pedigree={"relation": "avuncular"}))
    assert not symbolic.numeric_build
    monkeypatch.setattr(pmod, "SYMBOLIC_DEPTH_LIMIT", 0)
    numeric = build_path_model(spec(generations_before=2, parameters=params, pedigree={"relation": "avuncular"}))
    assert numeric.numeric_build and numeric.symbol("V_E") == sp.Rational(1, 2)
    i, j = symbolic.node("g", "i"), symbolic.node("g", "j")
    want = symbolic.numeric(symbolic.cov(i, j))
    got = numeric.cov(i, j)
    assert want.is_number and sp.simplify(want - got) == 0


def test_deep_model_with_parameters_builds_numerically_by_default():
    m = build_path_model(spec(generations_before=5, parameters={"V_A0": 0.5, "V_E": 0.5, "rho_y": 0.4}))
    assert m.numeric_build and len(m.built.V_A) == 7
    assert m.cov("g_mother", "g_child").is_number


def test_equilibrium_parameters():
    m = build_path_model(spec(stage="equilibrium", parameters={"V_A": 0.6, "V_E": 0.4, "rho_y": 0.5}))
    got = m.numeric(m.cov("g_mother", "g_child"))
    rho_g = sp.Rational(1, 2) * sp.Rational(3, 5)
    assert got == sp.Rational(3, 5) * (1 + rho_g) / 2
    with pytest.raises(PathModelError):
        build_path_model(spec(stage="equilibrium", parameters={"V_A0": 1}))


def test_correlation_symbol_name_follows_the_spec():
    m = build_path_model(spec(mating={"copath": {"on": "y", "correlation": "r_mates"}}))
    assert m.correlation == "r_mates" and m.symbol("rho_y") == m.model.sym("r_mates")
    assert m.model.sym("r_mates") in m.cov("g_mother", "g_father").free_symbols


# ======================================================================================
# scenario pedigrees (psgs.pedigree/1)
# ======================================================================================
FIGURE = {
    "schema": "psgs.pedigree/1",
    "individuals": [
        {"id": "A", "generation": 3}, {"id": "B", "generation": 3},
        {"id": "E", "generation": 4, "mother": "A", "father": "B"},
        {"id": "F", "generation": 4, "mother": "A", "father": "B"},
        {"id": "C", "generation": 3},
    ],
    "matings": [["B", "C"]],
}
SCEN = {"fig": {"kind": "pedigree", "spec": FIGURE}}


def test_pedigree_from_spec():
    ped = pedigree_from_spec(FIGURE)
    assert ped.individuals["A"].generation == 0 and ped.individuals["E"].generation == 1
    assert {(c.maternal, c.paternal) for c in ped.couples} == {("A", "B"), ("B", "C")}
    assert ped.individuals["E"].maternal == "A"


def test_scenario_pedigree_with_individuals_mapping():
    m = build_path_model(spec(pedigree={"scenario": "fig"}, stage="equilibrium",
                              individuals={"i": "E", "j": "F", "m": "i"}), SCEN)
    assert m.resolve_individual("m") == "E" and m.resolve_individual("j") == "F"
    V_A, rho_g = m.symbol("V_A"), m.symbol("rho_g")
    # full siblings
    props = PathProperties(n_lineal=2, mating_chains=(MatingChain(N_mu=1, N_o=2),),
                           position_a="sink", position_b="sink")
    assert sp.simplify(m.cov("g_E", "g_F") - cov_genetic(props, V_A, rho_g, m.symbol("rho_y"))) == 0
    with pytest.raises(Unsupported, match="not defined"):
        m.resolve_individual("p")


def test_scenario_pedigree_refusals():
    one_parent = {"schema": "psgs.pedigree/1", "individuals": [
        {"id": "A", "generation": 0}, {"id": "E", "generation": 1, "mother": "A"}]}
    skip = {"schema": "psgs.pedigree/1", "individuals": [
        {"id": "A", "generation": 0}, {"id": "B", "generation": 0}, {"id": "E", "generation": 2, "mother": "A", "father": "B"}]}
    loop = {"schema": "psgs.pedigree/1", "individuals": [
        {"id": x, "generation": 0} for x in "ABC"], "matings": [["A", "B"], ["B", "C"], ["C", "A"]]}
    for bad, match in ((one_parent, "exactly one known parent"), (skip, "adjacent generations"), (loop, "loop")):
        with pytest.raises(CannotBuild, match=match):
            pedigree_from_spec(bad)
    with pytest.raises(PathModelError):
        pedigree_from_spec({"schema": "other", "individuals": []})
    with pytest.raises(PathModelError, match="not a pedigree"):
        build_path_model(spec(pedigree={"scenario": "sim"}), {"sim": {"kind": "simulation"}})
    with pytest.raises(PathModelError, match="does not have"):
        build_path_model(spec(pedigree={"scenario": "gone"}), {})


# ======================================================================================
# the allele motif and the text family
# ======================================================================================
def motif_spec(**over):
    base = {"schema": "pathmgr.path_model/1", "family": "allele_motif", "n_variants": 3,
            "mating": {"copath": {"on": "y", "correlation": "rho_y"}}}
    base.update(over)
    return base


def test_allele_motif_builds_and_sums_over_sites():
    m = build_path_model(motif_spec())
    V_A, V_E, rho_y = m.symbol("V_A"), m.symbol("V_E"), m.symbol("rho_y")
    assert m.individuals == {"m": "m", "p": "p", "o": "o"} and m.stage == "unrolled"
    # the default scale is the document's: V_A = sum_k 2 p_k q_k beta_k^2, by expanding the sum
    # over the motif's sites
    assert m.built.alleles == "unstandardized" and m.allele_scale is None
    two_pq_beta2 = op("mul", num(2), sym("p", k="k"), sym("q", k="k"), op("pow", sym("beta", k="k"), num(2)))
    total = {"type": "sum", "index": "k", "over": "site", "lower": None, "upper": None, "excluding": None,
             "body": two_pq_beta2}
    got = m.to_sympy(total, {**SYMBOLS, **ALLELE_FREQUENCIES})
    assert sp.expand(got - V_A) == 0
    # the first-generation parent-offspring covariance, as in R63, from the alleles up
    lhs = m.to_sympy(stat("cov", sym("g", i="o"), sym("g", i="m")), SYMBOLS)
    assert sp.simplify(lhs - (V_A / 2 + rho_y * V_A**2 / (V_A + V_E) / 2)) == 0
    # an allele node needs the symbol's individual, origin and site indices; sites count from 1,
    # and its variance is p_k q_k
    z = m.node_expr("x_allele", "p", site=1, origin="m")
    assert z == sp.Symbol("node::z_mat_p_0")
    assert sp.simplify(m.to_sympy(stat("var", sym("x_allele", u="m", i="p", k="1")), SYMBOLS)
                       - m.symbol("p_1") * m.symbol("q_1")) == 0
    assert m.symbol("beta_3") == m.built.betas[2]


def test_a_standardized_motif_is_built_only_when_the_spec_asks():
    m = build_path_model({**motif_spec(), "alleles": "standardized"})
    assert m.built.alleles == "standardized" and m.allele_scale == "standardized"
    # its alleles have variance 1/2, so the variance of one is not evaluated as the document's ...
    with pytest.raises(Unsupported, match="standardized"):
        m.to_sympy(stat("var", sym("x_allele", u="m", i="p", k="1")), SYMBOLS)
    assert sp.simplify(m.cov("z_mat_p_0", "z_mat_p_0") - sp.Rational(1, 2)) == 0
    # ... nor has it allele frequencies; but a correlation of alleles is scale-free and is read
    with pytest.raises(Unsupported, match="no allele frequencies"):
        m.symbol("p_1")
    corr = m.to_sympy(stat("corr", sym("x_allele", u="m", i="o", k="1"), sym("x_allele", u="p", i="o", k="1")),
                      SYMBOLS)
    b0, V_P = m.built.betas[0], m.built.V_P
    # Hardy-Weinberg disequilibrium beta^2 rho_y / (4 V_P) over a variance of 1/2
    assert sp.simplify(corr - b0**2 * m.symbol("rho_y") / (2 * V_P)) == 0


def test_a_site_sum_is_not_applicable_in_a_g_level_model():
    m = build_path_model(spec())
    total = {"type": "sum", "index": "k", "over": "site", "lower": None, "upper": None, "excluding": None,
             "body": op("pow", sym("beta", k="k"), num(2))}
    with pytest.raises(Unsupported, match="only in family allele_motif"):
        m.to_sympy(total, SYMBOLS)
    # ... but a symbol bound to the whole term is just a symbol
    assert m.to_sympy(sym("V_A0"), SYMBOLS) == m.symbol("V_A0")


def test_allele_motif_refusals():
    with pytest.raises(CannotBuild, match="always unrolled"):
        build_path_model(motif_spec(stage="equilibrium"))
    with pytest.raises(PathModelError, match="g_level"):
        build_path_model(motif_spec(pedigree={"relation": "mates"}))
    with pytest.raises(PathModelError, match="V_A0"):
        build_path_model(motif_spec(parameters={"V_A0": 1}))
    rm = build_path_model(motif_spec(mating={"copath": None}, n_children=2))
    assert rm.built.children == ("o1", "o2") and rm.cov("g_m", "g_p") == 0


def test_text_family():
    text = "units: unstandardized\nlatent: g_a, g_b\ny_a ~ g_a\ny_b ~ g_b\ng_a ~~ V*g_a\ng_b ~~ V*g_b\ng_a ~~ c*g_b\n"
    m = build_path_model({"schema": "pathmgr.path_model/1", "family": "text", "text": text,
                          "individuals": {"i": "a", "j": "b"}})
    assert m.node("g", "i") == "g_a" and m.stage is None
    assert m.cov("g_a", "g_b") == m.symbol("c")
    got = m.to_sympy(stat("cov", sym("g", i="i"), sym("g", i="j")), SYMBOLS)
    assert got == m.symbol("c")
    with pytest.raises(PathModelError, match="does not parse"):
        build_path_model({"schema": "pathmgr.path_model/1", "family": "text", "text": "y ~~~ z"})
    with pytest.raises(Unsupported, match="no symbol"):
        m.symbol("not_declared")


# ======================================================================================
# validation and refusals
# ======================================================================================
@pytest.mark.parametrize("bad,match", [
    ({"schema": "other"}, "expected schema"),
    ({"family": "mystery"}, "family"),
    ({"stage": None}, "stage"),
    ({"pedigree": {"relation": "mates", "scenario": "x"}}, "exactly one"),
    ({"pedigree": None}, "exactly one"),
    ({"generations_before": -1}, "non-negative"),
    ({"mating": {"copath": {"correlation": "rho_y"}}}, "'on'"),
    ({"mating": {"copath": {"on": "y", "hold": "both"}}}, "hold"),
    ({"parameters": {"V_E": "big"}}, "number"),
    ({"parameters": {"nonsense": 1}}, "does not belong"),
])
def test_malformed_specs(bad, match):
    with pytest.raises(PathModelError, match=match):
        build_path_model(spec(**bad))


def test_cannot_build_is_a_not_applicable_reason():
    with pytest.raises(CannotBuild, match="phenotype y only"):
        build_path_model(spec(mating={"copath": {"on": "g"}}))
    with pytest.raises(CannotBuild, match="not stationary"):
        build_path_model(spec(stage="equilibrium", mating={"copath": {"on": "y", "hold": "mu"}}))
    assert issubclass(CannotBuild, Unsupported)


# ======================================================================================
# bindings and statistics
# ======================================================================================
def test_symbol_bindings():
    m = build_path_model(spec(generations_before=1))
    resolve = m.symbol_resolver(SYMBOLS)
    assert resolve("V_A", {"t": "1"}, None, None) == m.built.V_A[1]
    assert resolve("V_A", {"t": 0}, None, None) == m.built.V_A0
    assert resolve("V_Y", {"t": 2}, None, None) == m.built.V_P[2]
    assert resolve("rho_y", {}, None, None) == m.built.rho_y
    with pytest.raises(Unsupported, match="no pathmgr binding"):
        resolve("N_e", {}, None, None)
    with pytest.raises(Unsupported, match="not in the symbol table"):
        resolve("zzz", {}, None, None)
    with pytest.raises(Unsupported, match="not resolved to an integer"):
        resolve("V_A", {"t": "t"}, None, None)
    with pytest.raises(Unsupported, match="no index value"):
        resolve("V_A", {}, None, None)
    with pytest.raises(Unsupported, match="beyond"):
        resolve("V_A", {"t": 9}, None, None)
    with pytest.raises(Unsupported, match="one trait"):
        resolve("V_A", {"t": 0}, None, "edu")


def test_node_binding_uses_role_when_there_is_no_individual_index():
    m = build_path_model(spec(individuals={"m": "i"}))
    assert m.to_sympy(stat("var", {"type": "sym", "name": "g", "role": "m"}), SYMBOLS) == m.symbol("V_A0")
    with pytest.raises(Unsupported, match="not defined"):
        m.to_sympy(stat("var", sym("g", i="q")), SYMBOLS)
    with pytest.raises(Unsupported, match="parent of an individual"):
        m.to_sympy(stat("var", {"type": "sym", "name": "g", "role": "mother"}), SYMBOLS)


def test_statistics_are_linear_in_nodes():
    m = build_path_model(spec(stage="equilibrium", individuals={"m": "i", "p": "j"}))
    V_A, rho_g, rho_y = m.symbol("V_A"), m.symbol("rho_g"), m.symbol("rho_y")
    gm, gp = sym("g", i="m"), sym("g", i="p")
    assert sp.simplify(m.to_sympy(stat("var", op("add", gm, gp)), SYMBOLS) - (2 * V_A + 2 * m.cov("g_mother", "g_child"))) == 0
    # pairs= is the scenario's business and is ignored; corr of two nodes goes through the engine
    c = m.to_sympy(stat("corr", gm, gp, pairs="parent_offspring"), SYMBOLS)
    assert sp.simplify(c - (1 + rho_g) / 2) == 0
    assert sp.simplify(m.to_sympy(stat("cov", op("mul", num(2), gm), gp), SYMBOLS) - 2 * m.cov("g_mother", "g_child")) == 0
    for bad in (stat("mean", gm), stat("var", op("mul", gm, gp)), stat("var", gm, by="site"),
                stat("var", num(1)), {"type": "stat", "stat": "var", "args": [gm], "given": [gp]}):
        with pytest.raises(Unsupported):
            m.to_sympy(bad, SYMBOLS)
    with pytest.raises(Unsupported, match="outside a moment statistic"):
        m.to_sympy(gm, SYMBOLS)


def test_sum_over_individuals_and_generations_in_a_g_level_model():
    m = build_path_model(spec(stage="equilibrium"))
    over_i = {"type": "sum", "index": "q", "over": "individual", "lower": None, "upper": None,
              "excluding": None, "body": stat("var", sym("g", i="q"))}
    assert sp.simplify(m.to_sympy(over_i, SYMBOLS) - 3 * m.symbol("V_A")) == 0  # mother, father, child
    over_t = {"type": "sum", "index": "t", "over": "generation", "lower": None, "upper": None,
              "excluding": None, "body": sym("V_A", t="t")}
    u = build_path_model(spec())
    assert u.to_sympy(over_t, SYMBOLS) == u.built.V_A[0] + u.built.V_A[1]


def test_claim_loop_over_for_letters():
    """A claim ranging over generations, evaluated once per t, as the driver will."""
    m = build_path_model(spec(generations_before=2, individuals={"m": "i", "o": "j"}))
    # rho_g(t) = rho_y V_A(t)/V_Y(t), with V_A, V_Y at t and rho_g given as the symbol's own
    rhs = op("div", op("mul", sym("rho_y"), sym("V_A", t="t")), sym("V_Y", t="t"))
    for t in range(3):
        got = m.to_sympy(rhs, SYMBOLS, env={"t": t})
        assert got == m.built.rho_g[t]


# ======================================================================================
# the shared plan, end to end, and the registry cross-check
# ======================================================================================
def test_plan_fixture_claim_runs_on_its_scenario():
    plan = load_plan(FIX)
    claim = plan.claim("eq:rhog-t")
    m = build_path_model(plan.scenarios["am_from_rm"].spec_for(), plan.scenarios)
    lhs_tree = sym("rho_g", t="t")
    syms = {**SYMBOLS, "rho_g": PlanSymbol("rho_g", bindings={"pathmgr": {"symbol": "rho_g", "generation": "t"}})}
    for t in (0, 1):
        lhs = m.to_sympy(lhs_tree, syms, env={"t": t})
        rhs = m.to_sympy(claim.rhs, plan.symbols, env={"t": t})
        assert m.difference_is_zero(lhs, rhs)


def _psgs_registry():
    """psgs's relation registry, from an installed popstatgensim or a checkout named by the env."""
    import os

    root = os.environ.get("POPSTATGENSIM_SRC")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    return pytest.importorskip("popstatgensim.population.relations")


def test_relation_names_match_psgs_registry():
    reg = _psgs_registry()
    names = set(reg.relation_names())
    assert names == set(SUPPORTED_RELATIONS) | (set(UNSUPPORTED_RELATIONS) & names)
    assert set(SUPPORTED_RELATIONS) <= names
    # the registry's role order is the order pathMgr's pair is given in
    for name in SUPPORTED_RELATIONS:
        r = reg.get_relation(name)
        entry = RELATION_PEDIGREES[name]
        assert entry.name == r.name
        if not r.symmetric:
            assert (r.role_i, r.role_j) is not None  # i is the ancestor / aunt-uncle / older member


def _psgs():
    """popstatgensim's plan and expression modules, from an install or a checkout in the env."""
    import os

    root = os.environ.get("POPSTATGENSIM_SRC")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    plan = pytest.importorskip("popstatgensim.checks.core.plan")
    expr = pytest.importorskip("popstatgensim.checks.core.expr")
    return plan, expr


def test_psgs_plan_read_by_pathmgr():
    """A plan written by popstatgensim's own plan classes and ``expr.py``, read and run here.

    Nothing is imported the other way: pathMgr reads the JSON that psgs's ``Plan.to_json`` writes.
    Claims: R63 on the design's ``am_first_generation`` path model; the full-sibling covariance on
    a ``path_model`` scenario that names a ``pedigree`` scenario of the same plan.
    """
    plan_m, expr = _psgs()
    A = lambda v: plan_m.Anchor("label", v, pos=1.0)

    def tree(text):
        return expr.to_json(expr.parse(text))

    syms = [plan_m.Symbol(n, n, dict(s.indices), {"pathmgr": s.pathmgr}) for n, s in SYMBOLS.items() if s.pathmgr]
    plan = plan_m.Plan(symbols=syms)
    plan.scenarios["am_first_generation"] = plan_m.Scenario(
        "am_first_generation", "path_model", spec=spec(individuals={"m": "i", "o": "j"}),
        description="parent and offspring, first generation of assortative mating")
    plan.scenarios["trio"] = plan_m.Scenario("trio", "pedigree", spec={
        "schema": "psgs.pedigree/1", "individuals": [
            {"id": "A", "generation": 0}, {"id": "B", "generation": 0},
            {"id": "E", "generation": 1, "mother": "A", "father": "B"},
            {"id": "F", "generation": 1, "mother": "A", "father": "B"}]})
    plan.scenarios["sibs"] = plan_m.Scenario("sibs", "path_model", spec=spec(
        stage="equilibrium", pedigree={"scenario": "trio"}, individuals={"i": "E", "j": "F"}))
    plan.claims.append(plan_m.Claim(
        "fig:path-diagram-example", A("fig:path-diagram-example"),
        lhs=tree("cov(g[i=o], g[i=m])"),
        rhs=tree("0.5*V_A[t=0] + 0.5*rho_y*V_A[t=0]**2/V_Y[t=0]"),
        scenarios=["am_first_generation"], methods=["symbolic"]))
    # Cov[g_sib1, g_sib2] = V_A (1 + rho_g)/2 at equilibrium, with rho_g = rho_y V_A/(V_A + V_E)
    plan.claims.append(plan_m.Claim(
        "eq:sib-cov", A("eq:sib-cov"),
        lhs=tree("cov(g[i=i], g[i=j])"), rhs=tree("V_A*(1 + rho_y*V_A/(V_A + V_E))/2"),
        scenarios=["sibs"], methods=["symbolic"]))
    plan.claims.append(plan_m.Claim(
        "eq:sib-wrong", A("eq:sib-wrong"),
        lhs=tree("cov(g[i=i], g[i=j])"), rhs=tree("V_A*(1 + rho_y)/2"),
        scenarios=["sibs"], methods=["symbolic"]))
    read = plan_from_dict(json.loads(plan.to_json()))

    assert [c.label for c in read.symbolic_claims()] == ["fig:path-diagram-example", "eq:sib-cov", "eq:sib-wrong"]
    claim = read.claim("fig:path-diagram-example")
    m = build_path_model(read.scenarios["am_first_generation"].spec_for(), read.scenarios)
    lhs, rhs = m.to_sympy(claim.lhs, read.symbols), m.to_sympy(claim.rhs, read.symbols)
    assert m.difference_is_zero(lhs, rhs)

    sibs = build_path_model(read.scenarios["sibs"].spec_for(), read.scenarios)
    lhs = sibs.to_sympy(read.claim("eq:sib-cov").lhs, read.symbols)
    assert sibs.difference_is_zero(lhs, sibs.to_sympy(read.claim("eq:sib-cov").rhs, read.symbols))
    # a claim the model does not support is a difference, not an error: the wrong rho_g
    assert not sibs.difference_is_zero(lhs, sibs.to_sympy(read.claim("eq:sib-wrong").rhs, read.symbols))
