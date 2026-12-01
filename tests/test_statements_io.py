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
