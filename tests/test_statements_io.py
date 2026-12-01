"""M1: result-record writer, compiled-plan reader, expression tree to sympy."""

import json
from pathlib import Path

import pytest
import sympy as sp

from pathmgr.genetics.exprtree import ExprError, Unsupported, to_sympy
from pathmgr.genetics.plan import PlanError, load_plan, plan_from_dict
from pathmgr.genetics.records import (
    CheckResult, RecordError, claim_subject, read_results, write_results,
)

FIX = Path(__file__).parent / "fixtures" / "plan_fixture.json"


def test_plan_loads():
    p = load_plan(FIX)
    assert [c.label for c in p.claims] == ["eq:rhog-t", "q:std-var", "eq:sqrt"]
    assert [c.label for c in p.symbolic_claims()] == ["eq:rhog-t", "eq:sqrt"]
    assert p.symbols["V_A"].pathmgr == {"symbol": "V_A", "generation": "t"}
    assert p.symbols["N_e"].pathmgr is None
    assert p.scenarios["am_from_rm"].kind == "path_model"
    assert p.claim("eq:rhog-t").rests_on[-1] == "I5"
    assert len(p.items) == 4
    c = p.claim("eq:rhog-t")
    assert c.in_force_ids() == ["Primary-AM"] and c.in_force_ids("todo") == []
    assert c.claim_kind == "quantitative" and c.options == {"aggregate": "mean"}
    assert p.items[0]["kind"] == "assumption"


def test_plan_rejects_bad_schema_and_missing_side():
    with pytest.raises(PlanError):
        plan_from_dict({"schema": "other"})
    with pytest.raises(PlanError):
        plan_from_dict({"schema": "psgs.plan/1", "items": [{"kind": "claim", "label": "x", "relation": "="}]})


def test_tree_equals_hand_built():
    c = load_plan(FIX).claim("eq:rhog-t")
    s = lambda n: sp.Symbol(n)
    assert to_sympy(c.lhs) == s("rho_g[t=t]")
    assert to_sympy(c.rhs) == s("rho_y") * s("V_A[t=t]") / s("V_Y[t=t]")
    assert sp.simplify(to_sympy(load_plan(FIX).claim("eq:sqrt").lhs) - sp.Symbol("a")) == sp.sqrt(sp.Symbol("a") ** 2) - sp.Symbol("a")


def test_resolver_uses_model_symbols():
    VA = sp.Symbol("V_A", positive=True)
    c = load_plan(FIX).claim("eq:rhog-t")
    e = to_sympy(c.rhs, symbol=lambda n, i, r, tr: VA if n == "V_A" else sp.Symbol(n))
    assert VA in e.free_symbols


def test_numbers_exact():
    assert to_sympy({"type": "num", "value": 0.5}) == sp.Rational(1, 2)
    assert to_sympy({"type": "num", "value": 0.1}) == sp.Rational(1, 10)
    assert to_sympy({"type": "op", "op": "log2", "args": [{"type": "num", "value": 8}]}) == 3


def test_stat_and_sum():
    c = load_plan(FIX).claim("q:std-var")
    with pytest.raises(Unsupported):
        to_sympy(c.lhs)
    got = to_sympy(c.lhs, stat=lambda k, a, o: sp.Function(k)(*a))
    assert got == sp.Function("var")(sp.Symbol("x_std"))
    tree = {"type": "sum", "index": "k", "lower": {"type": "num", "value": 1},
            "upper": {"type": "num", "value": 3}, "body": {"type": "num", "value": 2}}
    assert to_sympy(tree) == 6
    with pytest.raises(Unsupported):
        to_sympy({**tree, "excluding": "l"})


def test_malformed_trees():
    for bad in ({"x": 1}, {"type": "zzz"}, {"type": "op", "op": "div", "args": [{"type": "num", "value": 1}]},
                {"type": "op", "op": "nope", "args": []}):
        with pytest.raises(ExprError):
            to_sympy(bad)


def test_record_roundtrip(tmp_path):
    r = CheckResult(claim_subject("eq:rhog-t"), "holds", scenario="am_from_rm",
                    lhs="rho_g", rhs="rho_y*V_A/V_Y", deviation="0",
                    flags=["identity"], in_force=["Primary-AM"],
                    provenance={"tool": "pathmgr"})
    d = r.to_dict()
    assert d["schema"] == "psgs.check_result/1" and d["method"] == "symbolic"
    assert "se" not in d and "table" not in d
    n = write_results([r, CheckResult(claim_subject("x"), "not_applicable", reason="no binding")], tmp_path / "r.jsonl")
    back = list(read_results(tmp_path / "r.jsonl"))
    assert n == 2 and back[0] == r and back[1].reason == "no binding"


def test_record_validation():
    with pytest.raises(RecordError):
        CheckResult(claim_subject("a"), "maybe")
    with pytest.raises(RecordError):
        CheckResult(claim_subject("a"), "not_applicable")
    with pytest.raises(RecordError):
        CheckResult.from_dict({"schema": "x"})


def test_design_example_record_parses():
    ex = json.loads('{"schema": "psgs.check_result/1", "subject": {"type": "claim", "id": "eq:rhog-t"}, "check": "derived", "method": "simulation", "scenario": "am_from_rm", "profile": "full", "verdict": "holds", "flags": ["nonzero_deviation"], "diagnosis": "confirmed", "lhs": 0.2391, "rhs": 0.2402, "deviation": -0.0011, "se": 0.0003, "z": -3.7, "tolerance": {"abs": 0.005}, "confidence_z": 3.0, "replicates": 6, "in_force": ["Additive-phenotype"], "rests_on": {"Primary-AM": "holds"}, "table": [], "figure": {"kind": "series", "data": []}, "messages": [], "provenance": {"nodes": ["a1b2"], "tool": "popstatgensim 0.9.0"}}')
    r = CheckResult.from_dict(ex)
    out = r.to_dict()
    assert {k: v for k, v in ex.items() if v not in ([], {})} == out


def test_c2_extensions():
    j = {"type": "sym", "name": "y", "role": "j", "trait": "edu"}
    assert to_sympy(j) == sp.Symbol("edu.y@j")
    assert to_sympy({"type": "op", "op": "abs", "args": [{"type": "num", "value": -2}]}) == 2
    with pytest.raises(Unsupported):
        to_sympy({"type": "op", "op": "lt", "args": [j, j]})
    with pytest.raises(Unsupported):
        to_sympy({"type": "call", "name": "rank_one_fit", "args": []})
    st = {"type": "stat", "stat": "mean", "args": [j], "given": [j], "options": {"where": {"type": "op", "op": "lt", "args": []}}}
    seen = {}
    to_sympy(st, stat=lambda k, a, o: seen.update(o=o) or sp.Integer(0))
    assert seen["o"]["given"] == [sp.Symbol("edu.y@j")] and seen["o"]["where"]["op"] == "lt"
    assert to_sympy({"type": "call", "name": "f", "args": [{"type": "num", "value": 1}]},
                    call=lambda n, a, o: sp.Function(n)(*a)) == sp.Function("f")(1)


# --- M2: the path_model scenario kind, the exact-scenario container, index sums ----------------
def test_exact_scenario_containers():
    p = load_plan(FIX)
    pm = p.scenarios["am_from_rm"]
    assert pm.kind == "path_model" and pm.exact and pm.description.startswith("parent and offspring")
    assert pm.spec_for()["family"] == "g_level" and pm.spec_for("toy") is pm.spec
    assert pm.profiles == {} and pm.replicates is None
    ped = p.scenarios["figure_trio"]
    assert ped.kind == "pedigree" and ped.spec["individuals"][2]["mother"] == "A"
    sim = p.scenarios["toy_sim"]
    assert not sim.exact and sim.spec_for("toy") == {"N": 100} and sim.replicates == 4
    with pytest.raises(KeyError):
        sim.spec_for("missing")


def test_exact_scenario_needs_a_spec_and_kind_is_checked():
    base = {"schema": "psgs.plan/1"}
    with pytest.raises(PlanError):
        plan_from_dict({**base, "scenarios": {"s": {"kind": "path_model"}}})
    with pytest.raises(PlanError):
        plan_from_dict({**base, "scenarios": {"s": {"kind": "mystery", "spec": {}}}})


def test_structural_verdicts():
    p = load_plan(FIX)
    assert p.structural("Primary-AM", "am_from_rm") == "holds"
    assert p.structural("Primary-AM", "figure_trio") == "not_evaluated"
    with pytest.raises(KeyError):
        p.structural("nope", "am_from_rm")


def _sym(name, **indices):
    return {"type": "sym", "name": name, "indices": indices}


def _sum(index, over, body, lower=None, upper=None, excluding=None):
    return {"type": "sum", "index": index, "over": over, "lower": lower, "upper": upper,
            "excluding": excluding, "body": body}


def test_sum_expands_over_an_index_set_by_substitution():
    tree = _sum("k", "site", _sym("beta", k="k"))
    got = to_sympy(tree, index_sets={"site": [0, 1, 2]})
    assert got == sp.Symbol("beta[k=0]") + sp.Symbol("beta[k=1]") + sp.Symbol("beta[k=2]")


def test_sum_excluding_a_bound_letter():
    # \sum_{l != k} beta_l D_{kl}, with k given by the claim's for-letters
    body = {"type": "op", "op": "mul", "args": [_sym("beta", k="l"), _sym("D", k="k", l="l")]}
    tree = _sum("l", "site", body, excluding="k")
    got = to_sympy(tree, env={"k": 1}, index_sets={"site": [0, 1, 2]})
    assert got == sp.Symbol("beta[k=0]") * sp.Symbol("D[k=1,l=0]") + sp.Symbol("beta[k=2]") * sp.Symbol("D[k=1,l=2]")
    with pytest.raises(Unsupported):  # k is not bound
        to_sympy(tree, index_sets={"site": [0, 1, 2]})


def test_sum_over_generations_with_bounds_and_offsets():
    tree = _sum("u", "generation", _sym("V_A", t="u+1"), lower={"type": "num", "value": 0},
                upper={"type": "num", "value": 2})
    got = to_sympy(tree)
    assert got == sum(sp.Symbol(f"V_A[t={u}]") for u in (1, 2, 3))
    # a letter from for: t+1 is evaluated once t is bound
    assert to_sympy(_sym("V_A", t="t+1"), env={"t": 4}) == sp.Symbol("V_A[t=5]")
    assert to_sympy(_sym("V_A", t="t+1")) == sp.Symbol("V_A[t=t+1]")  # unbound: kept as text


def test_sum_without_an_index_set_is_unsupported_with_the_reason():
    tree = _sum("k", "site", _sym("beta", k="k"))
    with pytest.raises(Unsupported, match="no index set"):
        to_sympy(tree)
    with pytest.raises(Unsupported, match="only in family allele_motif"):
        to_sympy(tree, index_sets={"site": "sites exist only in family allele_motif"})
    with pytest.raises(ExprError):  # one bound only
        to_sympy({**tree, "lower": {"type": "num", "value": 1}})


def test_amended_fields_round_trip_and_error_lines_are_skipped(tmp_path):
    from pathmgr.genetics.records import measurement_error
    r = CheckResult(claim_subject("a"), "violated", tolerance={"rel": 0.1}, band=[0.01, 0.02],
                    replicates_needed=12, error_scale=0.003, because=[{"path": "x", "reason": "y"}],
                    sweep={"parameter": {}}, table=[{"band": 0.01}])
    d = r.to_dict()
    keys = list(d)
    assert keys.index("tolerance") + 1 == keys.index("band") and "nominal" not in d
    assert CheckResult.from_dict(d).to_dict() == d
    path = tmp_path / "r.jsonl"
    write_results([r], path)
    with open(path, "a") as fh:
        fh.write(json.dumps(measurement_error("s", None, "no such quantity")) + "\n")
    assert len(list(read_results(path))) == 1


def test_psgs_reader_accepts_a_pathmgr_result():
    """popstatgensim's record reader and report loader read what pathMgr writes (skipped if it
    is not importable; set PYTHONPATH to its ``src``)."""
    records = pytest.importorskip("popstatgensim.checks.core.records")
    loading = pytest.importorskip("popstatgensim.checks.report.loading")
    from pathmgr.genetics.statements import check_plan
    out = check_plan(load_plan(FIX))
    out.append(CheckResult(claim_subject("q"), "violated", tolerance={"abs": 0.1}, band=0.1,
                           lhs=1.0, rhs=2.0, deviation=-1.0, replicates_needed=3))
    for r in out:
        d = r.to_dict()
        back = records.CheckResult.from_dict(d)       # rejects unknown fields and bad vocabularies
        assert back.to_dict()["verdict"] == d["verdict"] and back.band == d.get("band")
        assert records.from_json(json.dumps(d)).subject == d["subject"]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "results.jsonl"
        write_results(out, path)
        loaded, skipped = loading.load_records([path])
    assert len(loaded) == len(out) and skipped == {"other_schema": 0, "unreadable": 0}
