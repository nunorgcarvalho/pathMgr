"""M3: statement evaluators and the ``check`` command."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pathmgr.genetics.plan import plan_from_dict
from pathmgr.genetics.records import read_results
from pathmgr.genetics.statements import check_file, check_plan

FIX = Path(__file__).parent / "fixtures" / "plan_fixture.json"


def num(v):
    return {"type": "num", "value": v}


def sym(name, **indices):
    return {"type": "sym", "name": name, "indices": indices}


def op(o, *args):
    return {"type": "op", "op": o, "args": list(args)}


def stat(kind, *args, **options):
    return {"type": "stat", "stat": kind, "args": list(args), "options": options}


def sym_entry(id_, binding, indices=None):
    return {"id": id_, "tex": id_, "indices": indices or {}, "bindings": {"pathmgr": binding}}


R63_LHS = stat("cov", sym("g", i="o"), sym("g", i="m"))
R63_RHS = op("add", op("mul", num(0.5), sym("V_A", t="0")),
             op("mul", num(0.5), sym("rho_y"), op("div", op("pow", sym("V_A", t="0"), num(2)), sym("V_Y", t="0"))))


def claim(label, lhs, rhs, relation="=", scenarios=("am",), methods=("symbolic",), **extra):
    return {"kind": "claim", "label": label, "relation": relation, "lhs": lhs, "rhs": rhs,
            "scenarios": list(scenarios), "methods": list(methods), **extra}


def assumption(label, **structural):
    return {"kind": "assumption", "label": label, "structural":
            {sc: {"verdict": v, "because": []} for sc, v in structural.items()}}


def make_plan(*items, scenarios=None, tolerance=None, **spec_over):
    d = json.loads(FIX.read_text())
    d["symbols"] += [
        sym_entry("g", {"node": "g"}, {"i": "individual"}),
        sym_entry("y", {"node": "y"}, {"i": "individual"}),
        sym_entry("rho_g", {"symbol": "rho_g", "generation": "t"}),
        sym_entry("V_E", {"symbol": "V_E"}),
        sym_entry("V_A0", {"symbol": "V_A0"}),
    ]
    spec = d["scenarios"]["am_from_rm"]["spec"]
    spec.update({"individuals": {"m": "i", "o": "j"}, **spec_over})
    d["scenarios"]["am"] = copy.deepcopy(d["scenarios"]["am_from_rm"])
    d["scenarios"].update(scenarios or {})
    d["items"] = list(items)
    if tolerance:
        d["tolerance"] = tolerance
    return plan_from_dict(d)


def only(results):
    assert len(results) == 1
    return results[0].to_dict()


# ======================================================================================
# identity, violation, not_applicable
# ======================================================================================
def test_r63_holds_as_an_identity_with_its_chains():
    r = only(check_plan(make_plan(claim("R63", R63_LHS, R63_RHS))))
    assert r["verdict"] == "holds" and r["method"] == "symbolic" and r["scenario"] == "am"
    assert "identity" in r["flags"] and r["diagnosis"] == "confirmed"
    chains = [row for row in r["table"] if row.get("row") == "chain"]
    assert chains and all(row["statistic"] == "cov(g_child, g_mother)" for row in chains)
    assert any(row["copaths"] == 1 for row in chains)  # the co-path of the mating contributes


def test_wrong_right_side_is_violated_with_the_difference():
    wrong = op("add", R63_RHS, num(1))
    r = only(check_plan(make_plan(claim("R63-wrong", R63_LHS, wrong))))
    assert r["verdict"] == "violated" and r["deviation"] == "-1"
    assert r["diagnosis"] == "discrepancy"
    bad_rho = op("mul", num(2), R63_RHS)
    r = only(check_plan(make_plan(claim("R63-double", R63_LHS, bad_rho))))
    assert r["verdict"] == "violated" and "V_A0" in r["deviation"]


def test_a_for_letter_loops_over_generations():
    rhs = op("div", op("mul", sym("rho_y"), sym("V_A", t="t")), sym("V_Y", t="t"))
    good = claim("rhog", sym("rho_g", t="t"), rhs, **{"for": {"t": "generations"}})
    r = only(check_plan(make_plan(good, generations_before=2)))
    assert r["verdict"] == "holds"
    # the pedigree's founders are at document time generations_before; its child one later
    assert [row["element"] for row in r["table"] if "element" in row][:2] == ["t=2", "t=3"]
    assert r["instance"] == {"t": [2, 3]}
    bad = claim("rhog-bad", sym("rho_g", t="t"), op("div", sym("V_A", t="t"), sym("V_Y", t="t")),
                **{"for": {"t": "generations"}})
    r = only(check_plan(make_plan(bad, generations_before=2)))
    assert r["verdict"] == "violated" and "t=2" in r["deviation"]


@pytest.mark.parametrize("c, reason", [
    (claim("ineq", R63_LHS, num(0), relation=">"), "inequality"),
    (claim("noeng", sym("N_e"), sym("N_e")), "no pathmgr binding"),
    (claim("cond", R63_LHS, R63_RHS, options={"mode": "conditional"}), "conditional"),
    (claim("qual", R63_LHS, R63_RHS, claim_kind="qualitative"), "qualitative"),
    (claim("mean", stat("mean", sym("g", i="o")), num(0)), "outside second moments"),
    (claim("sites", op("mul", sym("V_A0"), num(1)), op("mul", sym("V_A0"), num(1)),
           **{"for": {"k": "sites"}}), "sites"),
    (claim("nopm", R63_LHS, R63_RHS, scenarios=()), "no path_model scenario"),
    (claim("onlysim", R63_LHS, R63_RHS, scenarios=("toy_sim",)), "no path_model scenario"),
])
def test_not_applicable_with_a_reason(c, reason):
    r = only(check_plan(make_plan(c)))
    assert r["verdict"] == "not_applicable" and reason in r["reason"]


def test_claims_without_symbolic_are_skipped_and_filter_works():
    plan = make_plan(claim("a", R63_LHS, R63_RHS, methods=("simulation",)), claim("b", R63_LHS, R63_RHS))
    assert [r.subject["id"] for r in check_plan(plan)] == ["b"]
    assert check_plan(plan, claims=["a"]) == []


def test_unbuildable_scenario_is_not_applicable_and_bad_spec_is_error():
    sc = {"x": {"kind": "path_model", "spec": {"schema": "pathmgr.path_model/1", "family": "g_level",
          "stage": "unrolled", "pedigree": {"relation": "parent_offspring"},
          "mating": {"copath": {"on": "e", "correlation": "rho_y"}}}},
          "bad": {"kind": "path_model", "spec": {"schema": "pathmgr.path_model/1", "family": "nope"}}}
    plan = make_plan(claim("c1", R63_LHS, R63_RHS, scenarios=("x",)),
                     claim("c2", R63_LHS, R63_RHS, scenarios=("bad",)), scenarios=sc)
    r1, r2 = (r.to_dict() for r in check_plan(plan))
    assert r1["verdict"] == "not_applicable" and "assortment" in r1["reason"]
    assert r2["verdict"] == "error" and r2["messages"]


# ======================================================================================
# the numeric path
# ======================================================================================
def approx_claim(rhs, **extra):
    return claim("approx", R63_LHS, rhs, relation="≈", **extra)


PARAMS = {"V_A0": 0.5, "V_E": 0.5, "rho_y": 0.4}


def test_approximation_within_tolerance_holds_and_reports_the_neglected_term():
    # exact value 1/4 + 1/20 = 0.3; drop the co-path term, off by 0.05
    rhs = op("mul", num(0.5), sym("V_A", t="0"))
    r = only(check_plan(make_plan(approx_claim(rhs, tolerance={"abs": 0.06}), parameters=PARAMS)))
    assert r["verdict"] == "holds" and "neglected_term" in r["flags"]
    assert r["deviation"] == pytest.approx(0.05) and r["tolerance"] == {"abs": 0.06}
    assert any("neglected term" in m for m in r.get("messages", []))
    assert r["table"][0]["neglected_term"] != "0"
    # the amended record: ``tolerance`` is the rule, ``band`` the half-width it came to
    assert r["band"] == pytest.approx(0.06) == r["table"][0]["band"]


def test_approximation_outside_tolerance_is_violated():
    rhs = op("mul", num(0.5), sym("V_A", t="0"))
    r = only(check_plan(make_plan(approx_claim(rhs, tolerance={"abs": 0.01}), parameters=PARAMS)))
    assert r["verdict"] == "violated" and r["diagnosis"] == "discrepancy"


def test_relative_tolerance_and_plan_default():
    rhs = op("mul", num(0.5), sym("V_A", t="0"))
    r = only(check_plan(make_plan(approx_claim(rhs, tolerance={"rel": 0.2}), parameters=PARAMS)))
    assert r["verdict"] == "holds"  # 0.05 <= 0.2 * 0.25
    r = only(check_plan(make_plan(approx_claim(rhs), tolerance={"approx": {"abs": 0.1}}, parameters=PARAMS)))
    assert r["verdict"] == "holds" and r["tolerance"] == {"abs": 0.1}
    r = only(check_plan(make_plan(approx_claim(rhs), parameters=PARAMS)))  # default 0.005
    assert r["verdict"] == "violated" and any("default" in m for m in r.get("messages", []))


def test_exact_identity_under_approx_has_no_neglected_term():
    r = only(check_plan(make_plan(approx_claim(R63_RHS, tolerance={"abs": 1e-9}), parameters=PARAMS)))
    assert r["verdict"] == "holds" and "neglected_term" not in r.get("flags", [])


def test_approximation_without_parameters_is_not_applicable():
    r = only(check_plan(make_plan(approx_claim(R63_RHS))))
    assert r["verdict"] == "not_applicable" and "parameters" in r["reason"]


# ======================================================================================
# assumptions and diagnosis
# ======================================================================================
def test_assumption_verdicts_and_diagnosis():
    wrong = op("add", R63_RHS, num(1))
    items = [assumption("A-ok", am="holds"), assumption("A-bad", am="violated"),
             assumption("A-assumed", am="assumed"), assumption("A-none")]
    items[1]["expect"] = {"am": "violated"}
    c_hold = claim("h", R63_LHS, R63_RHS, rests_on=["A-ok", "A-assumed"],
                   in_force=[{"id": "A-ok", "status": "active"}, {"id": "A-none", "status": "active"}])
    c_despite = claim("hd", R63_LHS, R63_RHS, rests_on=["A-bad", "A-ok"])
    c_expl = claim("ex", R63_LHS, wrong, rests_on=["A-bad"])
    c_disc = claim("di", R63_LHS, wrong, rests_on=["A-ok", "A-missing", "A-none"])
    r = {x.subject["id"]: x.to_dict() for x in check_plan(make_plan(*items, c_hold, c_despite, c_expl, c_disc))}
    assert r["h"]["diagnosis"] == "confirmed"
    assert r["h"]["rests_on"] == {"A-ok": "holds", "A-assumed": "assumed"}
    assert r["h"]["in_force"] == ["A-ok", "A-none"]
    assert any("not_evaluated" in m and "A-none" in m for m in r["h"]["messages"])  # recorded, not fatal
    assert r["hd"]["diagnosis"] == "holds_despite"
    assert r["ex"]["diagnosis"] == "explained" and "expected" in r["ex"]["flags"]
    assert r["di"]["diagnosis"] == "discrepancy"
    assert r["di"]["rests_on"]["A-missing"] == "not_evaluated"
    assert r["di"]["rests_on"]["A-none"] == "not_evaluated"


# ======================================================================================
# the command and the end-to-end plan
# ======================================================================================
def test_check_command_writes_records(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(FIX.read_text())
    out = tmp_path / "results.jsonl"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    done = subprocess.run([sys.executable, "-m", "pathmgr", "check", str(plan), "-o", str(out)],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    recs = list(read_results(out))
    assert {r.subject["id"] for r in recs} == {"eq:rhog-t", "eq:sqrt"}
    by = {r.subject["id"]: r for r in recs}
    assert by["eq:sqrt"].verdict in ("holds", "not_applicable", "violated")
    bad = subprocess.run([sys.executable, "-m", "pathmgr", "check", str(tmp_path / "nope.json"), "-o", str(out)],
                         capture_output=True, text=True, env=env)
    assert bad.returncode == 2


def _psgs():
    root = os.environ.get("POPSTATGENSIM_SRC")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    plan = pytest.importorskip("popstatgensim.checks.core.plan")
    expr = pytest.importorskip("popstatgensim.checks.core.expr")
    return plan, expr


def test_plan_written_by_psgs_is_checked_end_to_end(tmp_path):
    plan_m, expr = _psgs()
    A = lambda v: plan_m.Anchor("label", v, pos=1.0)
    tree = lambda text: expr.to_json(expr.parse(text))
    pm_sym = lambda id_, b, idx=None: plan_m.Symbol(id_, id_, dict(idx or {}), {"pathmgr": b})
    spec = {"schema": "pathmgr.path_model/1", "family": "g_level", "stage": "equilibrium",
            "pedigree": {"scenario": "trio"}, "individuals": {"i": "E", "j": "F"},
            "mating": {"copath": {"on": "y", "correlation": "rho_y", "hold": "rho_y"}}}
    plan = plan_m.Plan(symbols=[
        pm_sym("g", {"node": "g"}, {"i": "individual"}),
        pm_sym("V_A", {"symbol": "V_A", "generation": "t"}),
        pm_sym("V_E", {"symbol": "V_E"}), pm_sym("rho_y", {"symbol": "rho_y"})])
    plan.scenarios["trio"] = plan_m.Scenario("trio", "pedigree", spec={
        "schema": "psgs.pedigree/1", "individuals": [
            {"id": "A", "generation": 0}, {"id": "B", "generation": 0},
            {"id": "E", "generation": 1, "mother": "A", "father": "B"},
            {"id": "F", "generation": 1, "mother": "A", "father": "B"}]})
    plan.scenarios["sibs"] = plan_m.Scenario("sibs", "path_model", spec=spec)
    for label, rhs in (("eq:sib-cov", "V_A*(1 + rho_y*V_A/(V_A + V_E))/2"), ("eq:sib-wrong", "V_A*(1 + rho_y)/2")):
        plan.claims.append(plan_m.Claim(label, A(label), lhs=tree("cov(g[i=i], g[i=j])"), rhs=tree(rhs),
                                        scenarios=["sibs"], methods=["symbolic"]))
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    out = tmp_path / "results.jsonl"
    by = {r.subject["id"]: r for r in check_file(str(path), str(out))}
    assert by["eq:sib-cov"].verdict == "holds" and by["eq:sib-wrong"].verdict == "violated"
    assert [r.verdict for r in read_results(out)] == ["holds", "violated"]


def test_basis_alias_gives_no_spurious_message():
    r = only(check_plan(make_plan(claim("w", R63_LHS, op("mul", num(2), R63_RHS)))))
    assert r["verdict"] == "violated"
    assert not any("outside the scenario's basis" in m for m in r.get("messages", []))
