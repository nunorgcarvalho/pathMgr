"""Reading the compiled plan as the design author ruled (design 4.6, 5.7, 7, 9).

Self-contained: every plan here is built in the test, in the shape the translation writes.
"""

import pytest
import sympy as sp

from pathmgr.genetics.exprtree import OutsideModel, Unsupported
from pathmgr.genetics.path_model import NODE_FAMILIES, PathModelError, build_path_model
from pathmgr.genetics.plan import PlanError, generation_ref, plan_from_dict
from pathmgr.genetics.statements import check_plan

SCHEMA = "pathmgr.path_model/1"
MARK = "node::"


# -- tree and plan builders --------------------------------------------------------------
def num(v):
    return {"type": "num", "value": v}


def sym(name, role=None, **indices):
    d = {"type": "sym", "name": name, "indices": indices}
    if role:
        d["role"] = role
    return d


def op(o, *args):
    return {"type": "op", "op": o, "args": list(args)}


def stat(kind, *args, **options):
    return {"type": "stat", "stat": kind, "args": list(args), "options": options}


def entry(id_, binding=None, indices=None, tex=None, on=None):
    return {"id": id_, "tex": tex or id_, "indices": indices or {},
            "bindings": {"pathmgr": binding} if binding else {}, "on": on or {}}


def table(*extra):
    """The symbol table: one entry per id, as the compile step writes it (tex is a list)."""
    ind = {"i": "individual"}
    base = [
        entry("y", {"node": "y"}, ind), entry("g", {"node": "g"}, ind), entry("e", {"node": "e"}, ind),
        entry("g_perp", {"node": "g_perp"}, ind),
        entry("x", {"node": "x"}, {**ind, "k": "site"}),
        entry("x_allele", {"node": "x_allele"}, {**ind, "k": "site", "u": "origin"}),
        entry("x_perp", {"node": "x_perp"}, {**ind, "k": "site"}),
        entry("x_perp_allele", {"node": "x_perp_allele"}, {**ind, "k": "site", "u": "origin"}),
        entry("V_A0", {"symbol": "V_A", "generation": 0}),
        entry("V_Y0", {"symbol": "V_Y", "generation": 0}),
        entry("V_A_t", {"symbol": "V_A", "generation": "t"}, on={"generation": "t"}),
        entry("V_Y_t", {"symbol": "V_Y", "generation": "t"}, on={"generation": "t"}),
        entry("rho_g_t", {"symbol": "rho_g", "generation": "t"}),
        entry("V_E", {"symbol": "V_E"}),
        entry("rho_y", {"symbol": "rho_y"}),
        entry("beta", {"symbol": "beta_k"}, {"k": "site"}),
        entry("V_A", {"symbol": "V_A"}),
    ]
    return base + list(extra)


def claim(label, lhs, rhs, scenarios, relation="=", **extra):
    return {"kind": "claim", "label": label, "relation": relation, "lhs": lhs, "rhs": rhs,
            "scenarios": list(scenarios), "methods": ["symbolic"], **extra}


def path_model(**spec):
    base = {"schema": SCHEMA, "family": "g_level", "stage": "unrolled",
            "pedigree": {"relation": "parent_offspring"}, "generations_before": 0,
            "mating": {"copath": {"on": "y", "correlation": "rho_y", "hold": "rho_y"}},
            "parameters": None}
    base.update(spec)
    return {"kind": "path_model", "spec": base}


def make_plan(scenarios, *claims, symbols=None, **top):
    return plan_from_dict({
        "schema": "psgs.plan/1", "document": {}, "conventions": {},
        "symbols": symbols if symbols is not None else table(),
        "scenarios": scenarios, "items": list(claims), **top,
    })


def one(plan, label):
    out = [r.to_dict() for r in check_plan(plan, [label])]
    assert len(out) == 1
    return out[0]


V_A0, V_E, RHO = sym("V_A0"), sym("V_E"), sym("rho_y")
FREQUENCIES = (entry("p", {"symbol": "p_k"}, {"k": "site"}), entry("q", {"symbol": "q_k"}, {"k": "site"}))
V_Y0 = sym("V_Y0")


# ======================================================================================
# 1. the reader
# ======================================================================================
def test_entries_sharing_an_id_are_merged():
    one_each = [
        {"id": "y", "tex": "y_{i}", "indices": {"i": "individual"}, "bindings": {"pathmgr": {"node": "y"}}},
        {"id": "y", "tex": "y", "indices": {"i": "individual"}, "bindings": {"pathmgr": {"node": "y"}}},
        {"id": "x_perp", "tex": "a", "indices": {"i": "individual"}, "bindings": {}},
        {"id": "x_perp", "tex": "b", "indices": {"t": "generation", "i": "individual"}, "bindings": {}},
    ]
    plan = make_plan({}, symbols=one_each)
    assert list(plan.symbols) == ["y", "x_perp"]
    assert plan.symbols["y"].tex == ["y_{i}", "y"] and plan.symbols["y"].pathmgr == {"node": "y"}
    assert plan.symbols["x_perp"].indices == {"i": "individual", "t": "generation"}
    # the current format: one entry per id, tex a list
    cur = make_plan({}, symbols=[{"id": "g", "tex": ["g", "g_{i}"], "indices": {}, "bindings": {}}])
    assert cur.symbols["g"].tex == ["g", "g_{i}"]


def test_entries_of_one_id_with_different_bindings_fail():
    clash = [entry("g", {"node": "g"}), entry("g", {"symbol": "g"})]
    with pytest.raises(PlanError, match="different bindings"):
        make_plan({}, symbols=clash)
    types = [entry("a", None, {"k": "site"}), entry("a", None, {"k": "origin"})]
    with pytest.raises(PlanError, match="index letter"):
        make_plan({}, symbols=types)


def test_a_binding_names_a_generation_three_ways():
    assert generation_ref({"symbol": "V_A"}) is None
    assert generation_ref({"symbol": "V_A", "generation": 0}).kind == "time"
    assert generation_ref({"symbol": "V_A", "generation": 2}).value == 2
    letter = generation_ref({"symbol": "V_A", "generation": "t"})
    assert (letter.kind, letter.value) == ("letter", "t")
    assert generation_ref({"symbol": "V_A", "generation": "eq"}).kind == "eq"
    with pytest.raises(PlanError):
        generation_ref({"symbol": "V_A", "generation": True})


def test_a_numeric_generation_is_document_time_and_a_letter_an_index():
    m = build_path_model(path_model(generations_before=1)["spec"])
    plan = make_plan({})
    at0 = m.convert(V_A0, plan.symbols)            # {"symbol": "V_A", "generation": 0}
    assert at0 == m.built.V_A[0]
    at_t = m.convert(sym("V_A_t", t="t"), plan.symbols, env={"t": 1})
    assert at_t == m.built.V_A[1]
    eq = build_path_model(path_model(stage="equilibrium")["spec"])
    assert eq.convert(sym("V_A_t", t="eq"), plan.symbols, env={}) == eq.symbol("V_A")
    with pytest.raises(OutsideModel, match="only 'eq'"):
        eq.convert(V_A0, plan.symbols)             # an equilibrium model has no document time 0
    with pytest.raises(OutsideModel, match="equilibrium is not in an unrolled"):
        m.convert(sym("V_A_t", t="eq"), plan.symbols)


# ======================================================================================
# 2. the node-family map
# ======================================================================================
def test_the_families_are_the_documented_ones():
    assert set(NODE_FAMILIES) == {"y", "g", "e", "g_perp", "x", "x_allele", "x_perp", "x_perp_allele",
                                  "x_founder", "x_perp_founder"}


def test_g_level_family_map():
    m = build_path_model(path_model()["spec"])      # mother, father, child; i = mother, j = child
    s = sp.Symbol
    assert m.node_expr("y", "i") == s(MARK + "y_mother")
    assert m.node_expr("g", "j") == s(MARK + "g_child")
    assert m.node_expr("e", "j") == s(MARK + "e_child")
    assert m.node_expr("g_perp", "j") == s(MARK + "s_child")      # the segregation residual
    with pytest.raises(Unsupported, match="founder"):
        m.node_expr("g_perp", "i")
    for fam in ("x", "x_allele", "x_perp", "x_perp_allele"):
        with pytest.raises(Unsupported, match="alleles exist only in family allele_motif"):
            m.node_expr(fam, "i", site=1, origin="m")
    with pytest.raises(Unsupported, match="not one of"):
        m.node_expr("mystery", "i")
    # no individual named: the one the scenario maps i to
    assert m.node_expr("g") == s(MARK + "g_mother")


def test_allele_motif_family_map():
    m = build_path_model({"schema": SCHEMA, "family": "allele_motif", "n_variants": 2,
                          "mating": {"copath": None}})
    N = lambda n: sp.Symbol(MARK + n)  # noqa: E731
    assert m.node_expr("g", "m") == N("g_m")
    assert m.node_expr("x_allele", "o", site=2, origin="p") == N("z_pat_o_1")   # sites count from 1
    assert m.node_expr("x_allele", "o", site=1, origin="m") == N("z_mat_o_0")
    # a genotype is the sum of its two allele nodes, and so is its residual
    assert m.node_expr("x", "p", site=1) == N("z_mat_p_0") + N("z_pat_p_0")
    assert m.node_expr("x_perp_allele", "o", site=1, origin="m") == N("s_mat_o_0")
    assert m.node_expr("x_perp", "o", site=2) == N("s_mat_o_1") + N("s_pat_o_1")
    beta0, beta1 = m.built.betas
    assert sp.expand(m.node_expr("g_perp", "o") - beta0 * (N("s_mat_o_0") + N("s_pat_o_0"))
                     - beta1 * (N("s_mat_o_1") + N("s_pat_o_1"))) == 0
    with pytest.raises(Unsupported, match="founder"):
        m.node_expr("x_perp", "m", site=1)
    with pytest.raises(OutsideModel, match="sites 1..2"):
        m.node_expr("x", "m", site=3)
    with pytest.raises(Unsupported, match="origin"):
        m.node_expr("x_allele", "m", site=1)
    # the genotype is two uncorrelated alleles of variance p_k q_k each (the document's scale)
    x = m.node_expr("x", "m", site=1)
    p1, q1 = m.symbol("p_1"), m.symbol("q_1")
    assert sp.simplify(m.cov("z_mat_m_0", "z_mat_m_0") - p1 * q1) == 0
    assert x.free_symbols == {N("z_mat_m_0"), N("z_pat_m_0")}


TEXT = (
    "latent: zm_a, zp_a, zm_b, zp_b\nreal: f_a, k\n"
    "zm_a ~~ 1*zm_a\nzp_a ~~ 1*zp_a\nzm_b ~~ 1*zm_b\nzp_b ~~ 1*zp_b\n"
    "zm_a ~~ f_a*zp_a\nzm_a ~~ k*zm_b\n"
)


def text_model(**over):
    spec = {"schema": SCHEMA, "family": "text", "text": TEXT, "individuals": {"i": "a", "j": "b"},
            "index_sets": {"origin": ["m", "p"], "site": [1]},
            "nodes": {"x_allele": "z{origin}_{individual}"}}
    spec.update(over)
    return build_path_model(spec)


def test_a_text_model_declares_index_sets_and_node_patterns():
    m = text_model()
    N = lambda n: sp.Symbol(MARK + n)  # noqa: E731
    assert m.node_expr("x_allele", "i", origin="m") == N("zm_a")
    assert m.node_expr("x_allele", "j", origin="p") == N("zp_b")
    # the genotype is built from the declared allele pattern over the declared origins
    assert m.node_expr("x", "i") == N("zm_a") + N("zp_a")
    assert m.index_sets()["origin"] == ["m", "p"] and m.index_sets()["site"] == [1]
    with pytest.raises(Unsupported, match="no node pattern for family 'g'"):
        m.node_expr("g", "i")
    with pytest.raises(Unsupported, match="needs an origin"):
        m.node_expr("x_allele", "i")
    with pytest.raises(OutsideModel, match="origins are"):
        m.node_expr("x_allele", "i", origin="q")
    # a pattern with {site}: only the declared sites exist
    sited = text_model(nodes={"x_allele": "z{origin}_{individual}{site}"},
                       text=TEXT.replace("_a", "_a1").replace("_b", "_b1"),
                       individuals={"i": "a", "j": "b"})
    assert sited.node_expr("x_allele", "i", site=1, origin="m") == N("zm_a1")
    with pytest.raises(OutsideModel, match="sites are"):
        sited.node_expr("x_allele", "i", site=2, origin="m")
    # without a declaration a text model contains no origins, sites or generations
    bare = build_path_model({"schema": SCHEMA, "family": "text", "text": TEXT, "individuals": {"i": "a"}})
    assert all(isinstance(bare.index_sets()[k], str) for k in ("origin", "site", "generation"))


def test_text_declarations_are_validated():
    for bad, match in (({"index_sets": {"planet": [1]}}, "index_sets"),
                       ({"nodes": {"mystery": "x"}}, "nodes"),
                       ({"nodes": {"x_allele": 3}}, "nodes")):
        with pytest.raises(PathModelError, match=match):
            text_model(**bad)
    with pytest.raises(PathModelError, match="family text only"):
        build_path_model(path_model(nodes={"g": "g_{individual}"})["spec"])


# ======================================================================================
# 3. statistics with no individual, and pair statistics
# ======================================================================================
def test_a_statistic_with_no_individual_is_read_at_i():
    plan = make_plan({"mates": path_model(pedigree={"relation": "mates"})},
                     claim("var-g", stat("var", sym("g")), V_A0, ["mates"]),
                     claim("cov-ge", stat("cov", sym("g"), sym("e")), num(0), ["mates"]),
                     claim("var-y", stat("var", sym("y")), V_Y0, ["mates"]))
    for label in ("var-g", "cov-ge", "var-y"):
        r = one(plan, label)
        assert r["verdict"] == "holds", r
        assert "instance" not in r
    # i is the scenario's: with i mapped to the second member the same claim is read there
    plan = make_plan({"mates": path_model(pedigree={"relation": "mates"}, individuals={"i": "father"})},
                     claim("var-g", stat("var", sym("g")), V_A0, ["mates"]))
    r = one(plan, "var-g")
    assert r["verdict"] == "holds" and "var(g_father" in str(r["table"])  # the chain table names father


def mates_claims(pairs):
    e_g = stat("cov", sym("g", role="i"), sym("e", role="j"), pairs=pairs)
    return claim("leg", e_g, op("div", op("mul", V_A0, V_E, RHO), V_Y0), ["mates"])


def test_a_pair_statistic_is_read_at_i_and_j_when_its_relation_is_the_models():
    scenarios = {"mates": path_model(pedigree={"relation": "mates"})}
    r = one(make_plan(scenarios, mates_claims("mates")), "leg")
    assert r["verdict"] == "holds" and "cov(g_mother, e_father)" in str(r["table"])
    # a bare pair statistic puts its first argument at i and its second at j
    bare = claim("leg", stat("cov", sym("g"), sym("e"), pairs="mates"),
                 op("div", op("mul", V_A0, V_E, RHO), V_Y0), ["mates"])
    assert one(make_plan(scenarios, bare), "leg")["verdict"] == "holds"
    # another relation is not the model's
    r = one(make_plan(scenarios, mates_claims("full_siblings")), "leg")
    assert r["verdict"] == "not_applicable" and "full_siblings" in r["reason"] and "mates" in r["reason"]
    # a relation set that contains the model's relation is
    sets = {"relation_sets": {"close": ["mates", "full_siblings"]}}
    assert one(make_plan(scenarios, mates_claims("close"), **sets), "leg")["verdict"] == "holds"
    other = {"relation_sets": {"far": ["second_cousins"]}}
    assert one(make_plan(scenarios, mates_claims("far"), **other), "leg")["verdict"] == "not_applicable"
    # a scenario on a pedigree names no relation, so no pair statistic reads on it
    ped = {"p": {"kind": "pedigree", "spec": {"schema": "psgs.pedigree/1", "individuals": [
        {"id": "a", "generation": 0}, {"id": "b", "generation": 0}], "matings": [["a", "b"]]}},
        "m": path_model(pedigree={"scenario": "p"}, individuals={"i": "a", "j": "b"})}
    r = one(make_plan(ped, claim("leg", mates_claims("mates")["lhs"], num(0), ["m"])), "leg")
    assert r["verdict"] == "not_applicable" and "none" in r["reason"]


# ======================================================================================
# 4. accessors
# ======================================================================================
def parent_claims(accessor):
    """Cov[g_i, g_{accessor(i)}] for the child i of a parent-offspring trio (R63, at t = 0)."""
    lhs = stat("cov", sym("g", i="i"), sym("g", i=accessor))
    half = num(0.5)
    rhs = op("add", op("mul", half, V_A0),
             op("mul", half, RHO, op("div", op("pow", V_A0, num(2)), V_Y0)))
    return claim("acc", lhs, rhs, ["child"], **{"for": {"i": "individuals"}})


def test_accessors_are_resolved_on_the_models_pedigree():
    scenarios = {"child": path_model(individuals={"i": "child"})}
    for accessor in ("m(i)", "p(i)"):
        r = one(make_plan(scenarios, parent_claims(accessor)), "acc")
        assert r["verdict"] == "holds", (accessor, r)
    r = one(make_plan(scenarios, parent_claims("m(i)")), "acc")
    assert "cov(g_child, g_mother)" in str(r["table"])
    assert "cov(g_child, g_father)" in str(one(make_plan(scenarios, parent_claims("p(i)")), "acc")["table"])
    # the accessor is read, not ignored: a wrong right side is violated, with the difference
    wrong = parent_claims("m(i)")
    wrong["rhs"] = op("add", wrong["rhs"], num(1))
    r = one(make_plan(scenarios, wrong), "acc")
    assert r["verdict"] == "violated" and r["deviation"] == "-1"
    # an individual letter the scenario does not map is not guessed
    r = one(make_plan({"child": path_model()}, parent_claims("m(q)")), "acc")
    assert r["verdict"] == "not_applicable" and "'q'" in r["reason"]
    # a founder has no parents in the pedigree
    r = one(make_plan(scenarios, parent_claims("m(m(i))")), "acc")
    assert r["verdict"] == "not_applicable" and "founder" in r["reason"]


def test_an_origin_letter_in_an_accessor_picks_the_parent():
    m = build_path_model(path_model(individuals={"i": "child"})["spec"])
    plan = make_plan({})
    for origin, parent in (("m", "mother"), ("p", "father")):
        assert m.resolve_individual(f"{origin}(i)") == parent
    assert m.resolve_individual("mother(i)") == "mother" and m.resolve_individual("father(i)") == "father"
    motif = build_path_model({"schema": SCHEMA, "family": "allele_motif", "mating": {"copath": None}})
    assert motif.resolve_individual("m(o)") == "m" and motif.resolve_individual("p(o)") == "p"
    with pytest.raises(Unsupported, match="founder"):
        motif.resolve_individual("m(m)")
    assert plan  # the plan is only here to show the accessor needs none


# ======================================================================================
# 5. instances
# ======================================================================================
def rho_g_claim(scenarios, **extra):
    rhs = op("div", op("mul", RHO, sym("V_A_t", t="t")), sym("V_Y_t", t="t"))
    return claim("rhog", sym("rho_g_t", t="t"), rhs, scenarios, **{"for": {"t": "generations"}, **extra})


def test_unrolled_generations_start_at_generations_before():
    plan = make_plan({"s": path_model(generations_before=2)}, rho_g_claim(["s"]))
    r = one(plan, "rhog")
    assert r["verdict"] == "holds" and r["instance"] == {"t": [2, 3]}
    assert "instance" in list(r)          # the record carries it
    # the claim's own generations option narrows the instances
    plan = make_plan({"s": path_model(generations_before=2)},
                     rho_g_claim(["s"], options={"generations": [3]}))
    assert one(plan, "rhog")["instance"] == {"t": [3]}
    plan = make_plan({"s": path_model(generations_before=2)},
                     rho_g_claim(["s"], options={"generations": {"from": 0, "to": 2}}))
    assert one(plan, "rhog")["instance"] == {"t": [2]}


def test_a_claim_none_of_whose_instances_the_model_contains_is_not_applicable():
    plan = make_plan({"s": path_model()}, rho_g_claim(["s"], options={"generations": [7]}))
    r = one(plan, "rhog")
    assert r["verdict"] == "not_applicable" and "none of the claim's instances" in r["reason"]
    # an instance the model lacks is skipped, not a failure: a claim about generation t + 1
    # holds at the t whose successor the model has, and says so
    ahead = claim("ahead", sym("V_A_t", t="t+1"), sym("V_A_t", t="t+1"), ["s"], **{"for": {"t": "generations"}})
    r = one(make_plan({"s": path_model()}, ahead), "ahead")
    assert r["verdict"] == "holds" and r["instance"] == {"t": [0]}
    # (t = 1 would read generation 2, past the two generations of the pedigree)
    shifted = claim("shift", sym("V_A_t", t="t"), sym("V_A_t", t="t+1"), ["s"], **{"for": {"t": "generations"}})
    r = one(make_plan({"s": path_model()}, shifted), "shift")
    assert r["verdict"] == "violated" and r["instance"] == {"t": [0]}


def test_an_equilibrium_model_contains_only_eq():
    plan = make_plan({"s": path_model(stage="equilibrium")}, rho_g_claim(["s"]))
    r = one(plan, "rhog")
    assert r["verdict"] == "holds" and r["instance"] == {"t": ["eq"]}


def test_the_claims_date_picks_the_generation_of_a_pair():
    """A pair is dated by its younger member: ``on: t + 1`` puts the mother at t."""
    lhs = stat("cov", sym("g", i="i"), sym("g", i="m(i)"))
    half = num(0.5)
    rhs = op("add", op("mul", half, sym("V_A_t", t="t")),
             op("mul", half, RHO, op("div", op("pow", sym("V_A_t", t="t"), num(2)), sym("V_Y_t", t="t"))))
    dated = claim("dated", lhs, rhs, ["s"], **{"for": {"i": "individuals", "t": "generations"}},
                  options={"on": {"generation": "t+1"}})
    plan = make_plan({"s": path_model(individuals={"i": "child"})}, dated)
    r = one(plan, "dated")
    # the child is at document time 1, so t = 0; t = 1 would put the claim at generation 2
    assert r["verdict"] == "holds" and r["instance"] == {"t": [0]}
    assert "not evaluated" in " ".join(r["messages"])
    # without a date, t = 1 is evaluated as well, and the mother is not at generation 1
    undated = claim("undated", lhs, rhs, ["s"], **{"for": {"i": "individuals", "t": "generations"}})
    r = one(make_plan({"s": path_model(individuals={"i": "child"})}, undated), "undated")
    assert r["verdict"] == "violated" and r["instance"] == {"t": [0, 1]}


def test_a_per_generation_symbol_needs_its_generation():
    # V_A has no generation in its binding and no `on`: in an unrolled model of two generations
    # the claim's own date is not a place to read a parameter, so the claim is outside the reading
    c = claim("bare", stat("var", sym("g")), sym("V_A"), ["s"])
    r = one(make_plan({"s": path_model()}, c), "bare")
    assert r["verdict"] == "not_applicable" and "which generation" in r["reason"]
    # with an `on` in the symbol table it is read there
    syms = table(entry("V_A_on", {"symbol": "V_A"}, on={"generation": 0}))
    c = claim("bare-on", stat("var", sym("g")), sym("V_A_on"), ["s"])
    assert one(make_plan({"s": path_model()}, c, symbols=syms), "bare-on")["verdict"] == "holds"
    # and in a single generation there is nothing to choose
    c = claim("bare-1", stat("var", sym("g")), sym("V_A"), ["s"])
    assert one(make_plan({"s": path_model(pedigree={"relation": "mates"})}, c), "bare-1")["verdict"] == "holds"


def test_an_allele_motif_contains_generations_zero_and_one_its_sites_and_both_origins():
    motif = {"m": {"kind": "path_model", "spec": {"schema": SCHEMA, "family": "allele_motif", "n_variants": 2,
                                                   "mating": {"copath": None}}}}
    loops = {"t": "generations", "k": "sites", "u": "origins"}
    c = claim("loops", V_E, V_E, ["m"], **{"for": loops})
    r = one(make_plan(motif, c), "loops")
    assert r["verdict"] == "holds"
    assert r["instance"] == {"t": [0, 1], "k": [1, 2], "u": ["m", "p"]}
    # sums over the sites run over 1..n_variants: sum_k 2 p_k q_k beta_k^2 is V_A at generation 0
    total = {"type": "sum", "index": "k", "over": "site", "lower": None, "upper": None, "excluding": None,
             "body": op("mul", num(2), sym("p", k="k"), sym("q", k="k"), op("pow", sym("beta", k="k"), num(2)))}
    assert one(make_plan(motif, claim("sum", total, V_A0, ["m"]), symbols=table(*FREQUENCIES)),
               "sum")["verdict"] == "holds"
    # per-generation parameters are read off the model at each generation's individuals
    c = claim("va", sym("V_A_t", t="t"), sym("V_A_t", t="t"), ["m"], **{"for": {"t": "generations"}})
    assert one(make_plan(motif, c), "va")["instance"] == {"t": [0, 1]}


def test_a_g_level_model_has_no_sites_or_origins():
    for letter, kind in (("k", "sites"), ("u", "origins")):
        c = claim("loop", V_E, V_E, ["s"], **{"for": {letter: kind}})
        r = one(make_plan({"s": path_model()}, c), "loop")
        assert r["verdict"] == "not_applicable" and "allele_motif" in r["reason"]


def test_a_text_model_has_what_it_declares():
    spec = {"schema": SCHEMA, "family": "text", "text": TEXT, "individuals": {"i": "a", "j": "b"},
            "index_sets": {"origin": ["m", "p"], "site": [1]}, "nodes": {"x_allele": "z{origin}_{individual}"}}
    scenarios = {"t": {"kind": "path_model", "spec": spec}}
    f_a = entry("f_a", {"symbol": "f_a"})
    one_allele = stat("var", sym("x_allele", u="u", i="i", k="k"))
    c = claim("alleles", one_allele, num(1), ["t"], **{"for": {"u": "origins", "k": "sites"}})
    r = one(make_plan(scenarios, c, symbols=table(f_a)), "alleles")
    assert r["verdict"] == "holds" and r["instance"] == {"u": ["m", "p"], "k": [1]}
    genotype = stat("var", sym("x", i="i", k="k"))
    c = claim("genotype", genotype, op("add", num(2), op("mul", num(2), sym("f_a"))), ["t"],
              **{"for": {"k": "sites"}})
    assert one(make_plan(scenarios, c, symbols=table(f_a, entry("f_a", {"symbol": "f_a"}))), "genotype")["verdict"] == "holds"
    # the covariance of one allele with another individual's: through the model's own symbol
    cross = stat("cov", sym("x_allele", u="m", i="i", k="1"), sym("x_allele", u="m", i="j", k="1"))
    c = claim("cross", cross, sym("k_cov"), ["t"])
    syms = table(entry("k_cov", {"symbol": "k"}))
    assert one(make_plan(scenarios, c, symbols=syms), "cross")["verdict"] == "holds"


# ======================================================================================
# 6. the scale of alleles
# ======================================================================================
def test_a_standardized_motif_is_not_applicable_to_claims_about_alleles():
    motif = {"m": {"kind": "path_model", "spec": {"schema": SCHEMA, "family": "allele_motif", "n_variants": 2,
                                                   "mating": {"copath": None}, "alleles": "standardized"}}}
    for fam, tree in (("x_allele", stat("var", sym("x_allele", u="m", i="m", k="1"))),
                      ("x", stat("var", sym("x", i="m", k="1"))),
                      ("x_perp", stat("var", sym("x_perp", i="o", k="1"))),
                      ("x_perp_allele", stat("var", sym("x_perp_allele", u="m", i="o", k="1")))):
        r = one(make_plan(motif, claim("al", tree, sp_num(), ["m"])), "al")
        assert r["verdict"] == "not_applicable", fam
        assert "alleles are standardized" in r["reason"] and "p_k q_k" in r["reason"]
    # claims about the genetic value are not about alleles
    c = claim("gv", stat("var", sym("g", i="m")), V_A0, ["m"])
    assert one(make_plan(motif, c), "gv")["verdict"] == "holds"
    # the default ("unstandardized") is the document's scale, and its alleles are evaluated
    for spec in ({**motif["m"]["spec"], "alleles": "unstandardized"},
                 {k: v for k, v in motif["m"]["spec"].items() if k != "alleles"}):
        two_pq = op("mul", num(2), sym("p", k="1"), sym("q", k="1"))
        c = claim("al", stat("var", sym("x", i="m", k="1")), two_pq, ["m"])
        r = one(make_plan({"m": {"kind": "path_model", "spec": spec}}, c, symbols=table(*FREQUENCIES)), "al")
        assert r["verdict"] == "holds"
    with pytest.raises(PathModelError, match="alleles"):
        build_path_model({**motif["m"]["spec"], "alleles": "scaled"})


def sp_num():
    return num(1)


# ======================================================================================
# 7. older plans
# ======================================================================================
def test_an_older_plan_binding_g_and_e_as_symbols_still_reads():
    old = [
        {"id": "g", "tex": "g_{i}", "indices": {"i": "individual"}, "bindings": {"pathmgr": {"symbol": "g"}}},
        {"id": "g", "tex": "g", "indices": {"i": "individual"}, "bindings": {"pathmgr": {"symbol": "g"}}},
        entry("V_A0", {"symbol": "V_A", "generation": 0}),
    ]
    plan = make_plan({"mates": path_model(pedigree={"relation": "mates"})},
                     claim("old", stat("var", sym("g")), V_A0, ["mates"]), symbols=old)
    assert one(plan, "old")["verdict"] == "holds"


def test_an_unbound_symbol_is_still_not_applicable():
    syms = table({"id": "y2", "tex": "y2", "indices": {}, "bindings": {"psgs": "y"}, "on": {}})
    c = claim("unbound", sym("y2"), sym("y2"), ["s"])
    r = one(make_plan({"s": path_model()}, c, symbols=syms), "unbound")
    assert r["verdict"] == "not_applicable" and "no pathmgr binding" in r["reason"]


# ======================================================================================
# 8. the document's scale of alleles, per-site claims, definitions, identities between values
# ======================================================================================
MOTIF = {"m": {"kind": "path_model", "spec": {"schema": SCHEMA, "family": "allele_motif", "n_variants": 2,
                                               "individuals": {"i": "m", "j": "p"},
                                               "mating": {"copath": {"on": "y", "correlation": "rho_y"}}}}}
CHILD = {"o": {"kind": "path_model", "spec": {**MOTIF["m"]["spec"], "individuals": {"i": "o"}}}}
D_DIAG = entry("D_diag", {"symbol": "D_nongametic_k_k", "generation": "t"}, {"t": "generation", "k": "site"})


def test_a_by_site_statistic_is_one_claim_per_site():
    """tab:am-pair-within's x cells: var(x; by=site) = 2 p q, cov(x, g; by=site) = 2 p q beta."""
    c = claim("x", stat("var", sym("x"), by="site"), op("mul", num(2), sym("p"), sym("q")), ["m"])
    r = one(make_plan(MOTIF, c, symbols=table(*FREQUENCIES)), "x")
    assert r["verdict"] == "holds" and r["instance"] == {"site": [1, 2]}
    c = claim("xg", stat("cov", sym("x"), sym("g"), by="site"),
              op("mul", num(2), sym("p"), sym("q"), sym("beta")), ["m"])
    assert one(make_plan(MOTIF, c, symbols=table(*FREQUENCIES)), "xg")["verdict"] == "holds"
    # a wrong per-site value is violated at each site
    c = claim("bad", stat("var", sym("x"), by="site"), op("mul", sym("p"), sym("q")), ["m"])
    r = one(make_plan(MOTIF, c, symbols=table(*FREQUENCIES)), "bad")
    assert r["verdict"] == "violated" and "site=1" in r["deviation"] and "site=2" in r["deviation"]
    # by anything else is not evaluated, and a g_level model has no sites to be per
    c = claim("role", stat("var", sym("g"), by="role"), V_A0, ["m"])
    assert "'by'" in one(make_plan(MOTIF, c), "role")["reason"]
    c = claim("gl", stat("var", sym("x"), by="site"), num(1), ["s"])
    assert one(make_plan({"s": path_model()}, c), "gl")["verdict"] == "not_applicable"


def test_the_mates_alleles_on_the_documents_scale():
    """R52 and R54/variant-sum, on the motif the translation names for them."""
    p, q, b = (lambda k: sym("p", k=k)), (lambda k: sym("q", k=k)), (lambda k: sym("beta", k=k))
    rhs = op("div", op("mul", num(4), p("k"), q("k"), p("l"), q("l"), b("k"), b("l"), RHO), V_Y0)
    c = claim("R52", stat("cov", sym("x", i="m", k="k"), sym("x", i="p", k="l")), rhs, ["m"],
              **{"for": {"(m, p)": "mates", "k": "sites", "l": "sites"}})
    r = one(make_plan(MOTIF, c, symbols=table(*FREQUENCIES)), "R52")
    assert r["verdict"] == "holds" and r["instance"] == {"k": [1, 2], "l": [1, 2]}
    body = op("div", op("mul", b("k"), b("l"), num(4), p("k"), q("k"), p("l"), q("l"), b("k"), b("l"), RHO), V_Y0)
    total = {"type": "sum", "index": "k", "over": "site", "lower": None, "upper": None, "excluding": None,
             "body": {"type": "sum", "index": "l", "over": "site", "lower": None, "upper": None,
                      "excluding": None, "body": body}}
    c = claim("R54", total, op("div", op("mul", op("pow", V_A0, num(2)), RHO), V_Y0), ["m"])
    assert one(make_plan(MOTIF, c, symbols=table(*FREQUENCIES)), "R54")["verdict"] == "holds"


def test_the_segregation_variances_at_the_t0_mates_child():
    """eq:seg-var-allele and eq:seg-var-x: the parents' D^(0)_k/k, read off the model, is 0."""
    half_pq_minus_D = op("mul", op("div", num(1), num(2)),
                         op("add", op("mul", sym("p", k="k"), sym("q", k="k")),
                            op("neg", sym("D_diag", t="t", k="k"))))
    lhs = stat("var", sym("x_perp_allele", u="u", t="t+1", i="i", k="k"))
    loops = {"t": "generations", "u": "origins", "i": "individuals", "k": "sites"}
    syms = table(*FREQUENCIES, D_DIAG, entry("x_perp_allele", {"node": "x_perp_allele"},
                                             {"u": "origin", "t": "generation", "i": "individual", "k": "site"}))
    r = one(make_plan(CHILD, claim("seg", lhs, half_pq_minus_D, ["o"], **{"for": loops}), symbols=syms), "seg")
    # t = 1 would need a generation-2 individual: skipped, not read at the child
    assert r["verdict"] == "holds" and r["instance"] == {"t": [0], "u": ["m", "p"], "k": [1, 2]}
    # the same claim with D read at the CHILD's generation (a definition gone wrong) is violated
    wrong = table(*FREQUENCIES, entry("D_diag", {"symbol": "D_nongametic_k_k", "generation": 1},
                                      {"t": "generation", "k": "site"}),
                  entry("x_perp_allele", {"node": "x_perp_allele"},
                        {"u": "origin", "t": "generation", "i": "individual", "k": "site"}))
    r = one(make_plan(CHILD, claim("seg", lhs, half_pq_minus_D, ["o"], **{"for": loops}), symbols=wrong), "seg")
    assert r["verdict"] == "violated"


def test_the_motifs_disequilibrium_symbols_are_per_generation():
    m = build_path_model({**MOTIF["m"]["spec"]})
    b, a, rho = m.built.betas, [pk * qk for pk, qk in zip(m.built.p, m.built.q)], m.symbol("rho_y")
    V_Y0 = m.symbol("V_Y")
    assert m.symbol("D_nongametic_1_1", 0) == 0 and m.symbol("D_gametic_1_2", 1) == 0
    assert sp.simplify(m.symbol("D_nongametic_1_1", 1) - a[0] ** 2 * b[0] ** 2 * rho / V_Y0) == 0
    assert sp.simplify(m.symbol("D_nongametic_1_2", 1) - a[0] * a[1] * b[0] * b[1] * rho / V_Y0) == 0
    assert sp.simplify(m.symbol("D_gametic_1_1", 0) - a[0]) == 0   # D_kk = p_k q_k
    with pytest.raises(OutsideModel, match="generations 0..1"):
        m.symbol("D_nongametic_1_1", 2)
    with pytest.raises(Unsupported, match="names none"):
        m.symbol("D_nongametic_1_1")
    with pytest.raises(OutsideModel, match="does not mate"):
        m.symbol("rho_g", 1)


def test_a_node_indexed_by_generation_must_be_an_individual_of_it():
    syms = table(entry("x_perp", {"node": "x_perp"}, {"t": "generation", "i": "individual", "k": "site"}))
    c = claim("g", stat("var", sym("x_perp", t="0", i="o", k="1")), num(0), ["o"])
    r = one(make_plan(CHILD, c, symbols=syms), "g")
    assert r["verdict"] == "not_applicable" and "generation 1" in r["reason"]


# -- definitions (design 5.2: {"define": {"tree": ..., "source": ...}}) --------------------------
ONE_GEN = (
    "latent: xr_m_mom, xr_p_mom, xr_m_dad, xr_p_dad, xr_m_kid1, xr_p_kid1, xr_m_kid2, xr_p_kid2\n"
    "real: f_m, k\n"
    "xr_m_mom ~~ 1*xr_m_mom\nxr_p_mom ~~ 1*xr_p_mom\nxr_m_dad ~~ 1*xr_m_dad\nxr_p_dad ~~ 1*xr_p_dad\n"
    "xr_m_mom ~~ f_m*xr_p_mom\nxr_m_mom ~~ k*xr_m_dad\n"
    "xr_m_kid1 ~ 1/2*xr_m_mom + 1/2*xr_p_mom\nxr_m_kid1 ~~ (1 - f_m)/2*xr_m_kid1\n"
    "xr_p_kid1 ~ 1/2*xr_m_dad + 1/2*xr_p_dad\nxr_p_kid1 ~~ 1/2*xr_p_kid1\n"
    "xr_m_kid2 ~ 1/2*xr_m_mom + 1/2*xr_p_mom\nxr_m_kid2 ~~ (1 - f_m)/2*xr_m_kid2\n"
    "xr_p_kid2 ~ 1/2*xr_m_dad + 1/2*xr_p_dad\nxr_p_kid2 ~~ 1/2*xr_p_kid2\n"
)


def one_gen(family="x_founder", origins=("m", "p"), **individuals):
    spec = {"schema": SCHEMA, "family": "text", "text": ONE_GEN,
            "individuals": {"m": "mom", "p": "dad", "i": "kid1", "j": "kid2", **individuals},
            "index_sets": {"origin": list(origins), "site": [1]}, "nodes": {family: "xr_{origin}_{individual}"}}
    return {"t": {"kind": "path_model", "spec": spec}}


def founder_corr(u, i, v, j):
    return stat("corr", sym("x_founder", u=u, i=i, k="1"), sym("x_founder", u=v, i=j, k="1"))


def define(tree, source="as written"):
    return {"define": {"tree": tree, "source": {"expr": source}}}


IBD = (
    entry("x_founder", {"node": "x_founder"}, {"u": "origin", "i": "individual", "k": "site"}),
    entry("Theta_uv_hat", define(founder_corr("u", "i", "v", "j")),
          {"u": "origin", "v": "origin", "i": "individual", "j": "individual"}),
    entry("f_hat", define(founder_corr("m", "i", "p", "i")), {"i": "individual"}),
    entry("k_sym", {"symbol": "k"}), entry("f_m", {"symbol": "f_m"}),
)


def test_a_text_model_may_declare_the_founder_allele_family():
    """The translation's pm_one_gen_alleles names x_founder; it used to be an error."""
    m = build_path_model(one_gen()["t"]["spec"])
    assert m.node_expr("x_founder", "m", site=1, origin="p") == sp.Symbol(MARK + "xr_p_mom")
    # a motif and a g_level model have no founder alleles
    with pytest.raises(Unsupported, match="founder alleles"):
        build_path_model(MOTIF["m"]["spec"]).node_expr("x_founder", "m", site=1, origin="m")


def test_a_definition_is_substituted_with_the_occurrences_indices():
    lhs = sym("Theta_uv_hat", u="m", v="m", i="i", j="j")
    rhs = op("div", op("add", num(1), sym("f_m")), num(2))
    r = one(make_plan(one_gen(), claim("mm", lhs, rhs, ["t"]), symbols=table(*IBD)), "mm")
    assert r["verdict"] == "holds"
    # the definition's letters are placeholders: Theta_uv_hat[u=m, v=m, i=m, j=p] is the parents'
    c = claim("mp", sym("Theta_uv_hat", u="m", v="m", i="m", j="p"), sym("k_sym"), ["t"])
    assert one(make_plan(one_gen(), c, symbols=table(*IBD)), "mp")["verdict"] == "holds"
    # a definition may use another, and origin spellings (m / mat) are one origin
    theta = entry("Theta_hat", define(op("div", op("add", *[sym("Theta_uv_hat", u=u, v=v, i="i", j="j")
                                                           for u in "mp" for v in "mp"]), num(4))),
                  {"i": "individual", "j": "individual"})
    expected = op("add", op("div", num(1), num(4)), op("div", sym("f_m"), num(8)),
                  op("div", sym("k_sym"), num(8)))
    for origins in (("m", "p"), ("mat", "pat")):
        spec = one_gen(origins=origins)
        if origins[0] == "mat":
            spec["t"]["spec"]["text"] = ONE_GEN.replace("xr_m_", "xr_mat_").replace("xr_p_", "xr_pat_")
        r = one(make_plan(spec, claim("sibs", sym("Theta_hat", i="i", j="j"), expected, ["t"]),
                          symbols=table(*IBD, theta)), "sibs")
        assert r["verdict"] == "holds", origins


def test_a_role_reaches_the_definitions_unbound_individual():
    """f_hat of the mother: without the role, a plain substitution would read f at the child."""
    lhs = sym("Theta_uv_hat", u="m", v="m", i="i", j="j")
    rhs = op("div", op("add", num(1), {"type": "sym", "name": "f_hat", "indices": {}, "role": "mother"}), num(2))
    r = one(make_plan(one_gen(**{"m(i)": "mom"}), claim("mat", lhs, rhs, ["t"]), symbols=table(*IBD)), "mat")
    assert r["verdict"] == "holds"
    # with no way to name the mother on a text model, it is not_applicable, never read at i
    r = one(make_plan(one_gen(), claim("mat", lhs, rhs, ["t"]), symbols=table(*IBD)), "mat")
    assert r["verdict"] == "not_applicable"


def test_a_definition_without_a_tree_or_in_a_cycle_is_refused():
    latex = entry("Theta_uv_hat", {"define": r"\Corr[x, x]"}, {"u": "origin"})
    c = claim("l", sym("Theta_uv_hat", u="m"), num(0), ["t"])
    r = one(make_plan(one_gen(), c, symbols=table(latex)), "l")
    assert r["verdict"] == "not_applicable" and "expression tree" in r["reason"]
    loop = (entry("a", define(sym("b"))), entry("b", define(sym("a"))))
    r = one(make_plan(one_gen(), claim("c", sym("a"), num(0), ["t"]), symbols=table(*loop)), "c")
    assert r["verdict"] == "error" and "circular" in r["messages"][-1]


# -- identities between node values (design form B) ---------------------------------------
G_TRANSMIT = op("add", op("mul", op("div", num(1), num(2)), sym("g", i="m(i)")),
                op("mul", op("div", num(1), num(2)), sym("g", i="p(i)")), sym("g_perp", i="i"))


def test_an_identity_between_node_values_is_checked_as_a_zero_variance():
    """eq:g-transmit: g_i = g_m(i)/2 + g_p(i)/2 + g_perp_i."""
    po = {"s": path_model(mating={"copath": None}, individuals={"i": "child"})}
    r = one(make_plan(po, claim("gt", sym("g", i="i"), G_TRANSMIT, ["s"])), "gt")
    assert r["verdict"] == "holds" and "identity" in r["flags"]
    assert any("Var(lhs - rhs)" in m for m in r["messages"])
    # on the allele motif too, under assortative mating
    r = one(make_plan(CHILD, claim("gt", sym("g", i="i"), G_TRANSMIT, ["o"])), "gt")
    assert r["verdict"] == "holds"
    # dropping the residual is a real difference: its variance is the deviation
    wrong = op("add", *G_TRANSMIT["args"][:2])
    r = one(make_plan(po, claim("gt", sym("g", i="i"), wrong, ["s"])), "gt")
    assert r["verdict"] == "violated" and r["deviation"]
    # a constant offset is a difference of means
    shifted = op("add", G_TRANSMIT, num(1))
    assert one(make_plan(po, claim("gt", sym("g", i="i"), shifted, ["s"])), "gt")["verdict"] == "violated"


# -- the claim's status, and where a leaf is measured -------------------------------------
def test_todo_and_skip_claims_get_no_record():
    plan = make_plan({"s": path_model()}, claim("a", V_E, V_E, ["s"], status="todo"),
                     claim("b", V_E, V_E, ["s"], status="skip"), claim("c", V_E, V_E, ["s"]))
    assert [r.to_dict()["subject"]["id"] for r in check_plan(plan)] == ["c"]


def test_on_symbol_takes_precedence_over_the_symbols_on_and_the_claims_on():
    """Design 5.8, on the parent-offspring trio: the child's variance is V_A at 1, not at 0."""
    po = {"s": path_model(individuals={"i": "child"})}
    syms = table(entry("V_A_on", {"symbol": "V_A"}, on={"generation": 0}), entry("V_A_free", {"symbol": "V_A"}))
    lhs = stat("var", sym("g", i="child"))
    dated = {"options": {"on": {"generation": 1}}}

    def verdict(rhs, **extra):
        return one(make_plan(po, claim("c", lhs, sym(rhs), ["s"], **extra), symbols=syms), "c")["verdict"]

    # the claim's on reads a symbol that says nothing itself
    assert verdict("V_A_free", **dated) == "holds"
    # the symbol's own on wins over the claim's (V_A at 0 is not the child's variance)
    assert verdict("V_A_on", **dated) == "violated"
    # and on_symbol wins over both
    opts = {"options": {"on": {"generation": 1}, "on_symbol": {"V_A_on": {"generation": 1},
                                                               "V_A_free": {"generation": 0}}}}
    assert verdict("V_A_on", **opts) == "holds"
    assert verdict("V_A_free", **opts) == "violated"
