"""Statement evaluators: verdicts on a compiled plan's claims (integration design section 7).

:func:`check_plan` reads a compiled plan (:mod:`.plan`), evaluates every claim that lists
``symbolic`` among its methods on each ``path_model`` scenario it names, and returns result
records (:mod:`.records`, ``method: symbolic``). The command line is
``python -m pathmgr check PLAN -o RESULTS``. Nothing here imports popstatgensim and nothing
here fits data: pathMgr computes exact second moments of linear structural models on a given
pedigree, and says ``not_applicable`` (with the reason) everywhere it cannot speak.

Verdict rules
-------------
For one claim on one ``path_model`` scenario:

1. The model is built from the scenario's spec (:func:`~.path_model.build_path_model`). A spec
   pathMgr cannot build (:class:`~.path_model.CannotBuild`) is ``not_applicable`` with that
   message; a malformed spec is ``error``.
   A claim of ``status`` ``todo`` or ``skip`` is not evaluated and gets no record.
2. The claim's ``for`` letters that range over generations, sites or origins are looped over;
   each combination is one *instance*, evaluated if the model contains it and skipped if not
   (a generation after its last, a site it lacks, a generation the claim's ``on`` dates
   elsewhere than the model's individuals), and the record's ``instance`` lists the values that
   were evaluated. A claim none of whose instances the model contains is ``not_applicable``,
   as is one that loops over a set the model has none of (sites in a ``g_level`` model).
   Individual letters are not looped: the scenario's ``individuals`` map them, and a pair
   or relation set names what the compile step already expanded into the scenario. A claim
   with a ``by=site`` statistic is also looped over the model's sites (instance letter ``site``).
3. Both sides are converted to sympy with the model's own symbols and nodes
   (:meth:`~.path_model.PathModel.to_sympy`); anything outside second moments, a symbol with no
   ``pathmgr`` binding, a conditional statistic and so on raises
   :class:`~.exprtree.Unsupported`, whose message is the ``not_applicable`` reason. A per-generation
   parameter is read where the claim's ``on_symbol``, else the symbol's ``on``, else the claim's
   ``on`` says (design 5.8).
4. ``=``: the difference, resolved to the model's base symbols (an unrolled model's ``V_A_t``
   from ``V_A0``), is simplified. Zero in every element is ``holds`` (flag ``identity``: an
   algebraic identity, not evidence from data); otherwise ``violated``, with the factored
   difference in ``deviation`` (or, over several elements, in the table). A claim between the
   values of nodes (``g_i = g_m(i)/2 + g_p(i)/2 + g_perp_i``, outside any statistic) is an identity
   between random variables: it holds when ``Var(lhs - rhs)`` and the difference of the means
   (the nodes are centered) are both zero (design form B).
5. ``≈``: the exact difference is reported as the neglected term; the verdict comes from a
   numeric comparison at the spec's ``parameters`` within the claim's tolerance (``abs``, ``rel``
   of ``|rhs|``, or ``rel`` of a stated scale ``of``; else the plan's ``tolerance.approx``; else
   :data:`DEFAULT_APPROX_TOLERANCE`, with a message). Holds when every element's deviation is
   inside the band; flag ``neglected_term`` when the exact difference is not zero. A claim with
   no parameters, or whose difference keeps free symbols after substitution, is
   ``not_applicable``.
6. ``!=``, ``<``, ``>``, qualitative or conditional claims, claims with no ``path_model``
   scenario: ``not_applicable``.
7. Assumptions: the plan's structural verdicts for the claim's ``rests_on`` and its active
   in-force assumptions in this scenario are carried into ``rests_on`` and ``in_force``. A
   missing or ``not_evaluated`` entry is recorded in ``messages`` and the evaluation goes on.
   The ``diagnosis`` follows design section 4.5 over the ``rests_on`` verdicts
   (``holds``/``by_construction``/``assumed`` hold; ``not_evaluated`` is not counted as
   violated): holds and none violated is ``confirmed``; holds with some violated is
   ``holds_despite``; violated with some assumption violated is ``explained`` (flag
   ``expected`` when the plan expects that violation); violated with none violated is
   ``discrepancy``.
8. The decomposition (which chains contribute, by Wright chain enumeration) is attached to
   ``table`` for every covariance or variance of two nodes in the claim, one row per chain.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Iterable

import sympy as sp

from .exprtree import ExprError, OutsideModel, Unsupported
from .path_model import PathModel, PathModelError, _evaluated_generation, build_path_model
from .plan import Claim, Plan, load_plan
from .records import CheckResult, claim_subject, write_results

__all__ = [
    "DEFAULT_APPROX_TOLERANCE",
    "MAX_CHAIN_ROWS",
    "check_claim",
    "check_plan",
    "check_file",
]

#: used for a ``≈`` claim when neither the claim nor the plan gives a tolerance
DEFAULT_APPROX_TOLERANCE = {"abs": 0.005}
#: chain rows attached per statistic, so a deep pedigree cannot flood a record
MAX_CHAIN_ROWS = 60
_TRACE_LIMIT = 5000

_EXACT = ("=", "==")
_APPROX = ("≈", "~=", "approx")
_SET_TYPES = {  # a claim's ``for`` type, singular and plural, to the model's index type
    "site": "site", "sites": "site", "generation": "generation", "generations": "generation",
    "individual": "individual", "individuals": "individual", "origin": "origin", "origins": "origin",
}
_LETTER = re.compile(r"^[A-Za-z][A-Za-z0-9]*'*$")
_HOLDING = ("holds", "by_construction", "assumed")
#: the instance letter of a claim whose statistic is per site (``by=site``), as the record shows it
BY_SITE = "site"


try:  # the package has no __version__ today; read the installed metadata when there is one
    from importlib.metadata import PackageNotFoundError, version as _version

    try:
        _TOOL = f"pathmgr {_version('pathmgr')}"
    except PackageNotFoundError:
        _TOOL = "pathmgr"
except ImportError:  # pragma: no cover
    _TOOL = "pathmgr"


class _NotApplicable(Exception):
    """Internal: the claim is outside what pathMgr can speak to, with the reason."""


# ======================================================================================
# the plan level
# ======================================================================================
def check_plan(plan: Plan, claims: Iterable[str] | None = None) -> list[CheckResult]:
    """Result records for every active claim of ``plan`` that lists ``symbolic`` among its methods.

    One record per (claim, ``path_model`` scenario). A symbolic claim with no such scenario gets
    one ``not_applicable`` record. A claim of ``status`` ``todo`` or ``skip`` gets none: the
    translation says it is not checkable yet. ``claims`` restricts the run to those labels.
    """
    wanted = None if claims is None else set(claims)
    out: list[CheckResult] = []
    for claim in plan.symbolic_claims():
        if wanted is not None and claim.label not in wanted:
            continue
        names = [n for n in claim.scenarios if n in plan.scenarios and plan.scenarios[n].kind == "path_model"]
        missing = [n for n in claim.scenarios if n not in plan.scenarios]
        if not names:
            reason = ("the claim lists no path_model scenario" if not missing else
                      f"the claim names scenarios the plan does not have: {', '.join(missing)}")
            out.append(_record(plan, claim, None, "not_applicable", reason=reason))
            continue
        for name in names:
            out.append(check_claim(plan, claim, name))
    return out


def check_file(plan_path: str, results_path: str, claims: Iterable[str] | None = None) -> list[CheckResult]:
    """Read a compiled plan, check it, write the records as JSON lines; returns the records."""
    results = check_plan(load_plan(plan_path), claims)
    write_results(results, results_path)
    return results


# ======================================================================================
# one claim on one scenario
# ======================================================================================
def check_claim(plan: Plan, claim: Claim, scenario: str) -> CheckResult:
    """The record for ``claim`` on the ``path_model`` scenario named ``scenario``."""
    messages: list[str] = []
    assumptions = _assumptions(plan, claim, scenario, messages)
    try:
        verdict, fields = _judge(plan, claim, scenario, messages)
    except _NotApplicable as why:
        return _record(plan, claim, scenario, "not_applicable", reason=str(why), messages=messages, **assumptions)
    except Unsupported as why:  # includes CannotBuild
        return _record(plan, claim, scenario, "not_applicable", reason=str(why), messages=messages, **assumptions)
    except (ExprError, PathModelError, KeyError, ValueError) as err:
        messages.append(f"error: {type(err).__name__}: {err}")
        return _record(plan, claim, scenario, "error", messages=messages, **assumptions)
    flags = list(fields.pop("flags", []))
    diagnosis, diag_flags = _diagnose(plan, claim, scenario, verdict, assumptions["rests_on"])
    return _record(plan, claim, scenario, verdict, flags=flags + diag_flags, diagnosis=diagnosis,
                   messages=messages + fields.pop("messages", []), **assumptions, **fields)


def _record(plan: Plan, claim: Claim, scenario: str | None, verdict: str, *, rests_on: dict | None = None,
            in_force: list | None = None, messages: list | None = None, **fields) -> CheckResult:
    if rests_on is None and in_force is None:
        in_force = claim.in_force_ids()
        rests_on = {}
    return CheckResult(
        subject=claim_subject(claim.label), verdict=verdict, check="derived", method="symbolic",
        scenario=scenario, in_force=in_force or [], rests_on=rests_on or {},
        messages=messages or [], provenance={"tool": _TOOL}, **fields,
    )


# -- assumptions ---------------------------------------------------------------------
def _assumptions(plan: Plan, claim: Claim, scenario: str, messages: list[str]) -> dict:
    """The structural verdicts of the claim's assumptions in this scenario (design 5.7)."""
    in_force = claim.in_force_ids()
    rests_on: dict[str, str] = {}
    unknown: list[str] = []
    for label in claim.rests_on:
        try:
            rests_on[label] = plan.structural(label, scenario)
        except KeyError:
            rests_on[label] = "not_evaluated"
            unknown.append(label)
    if unknown:
        messages.append("not_evaluated: not an assumption of the plan: " + ", ".join(unknown))
    unevaluated, violated = [], []
    for label in dict.fromkeys([*in_force, *claim.rests_on]):
        if label in unknown:
            continue
        v = rests_on.get(label) or plan.structural(label, scenario)
        if v == "not_evaluated":
            unevaluated.append(label)
        elif v == "violated" and label in in_force:
            violated.append(label)
    if unevaluated:
        messages.append("not_evaluated: no structural verdict in this scenario for "
                        + ", ".join(unevaluated))
    if violated:
        messages.append("assumption in force is violated in this scenario: " + ", ".join(violated))
    return {"in_force": in_force, "rests_on": rests_on}


def _diagnose(plan: Plan, claim: Claim, scenario: str, verdict: str, rests_on: dict) -> tuple[str | None, list]:
    """The diagnosis of design section 4.5, over the claim's ``rests_on`` assumptions."""
    if verdict not in ("holds", "violated"):
        return None, []
    violated = [k for k, v in rests_on.items() if v == "violated"]
    if verdict == "holds":
        return ("holds_despite" if violated else "confirmed"), []
    if not violated:
        return "discrepancy", []
    expected = all(_expects_violation(plan, k, scenario) for k in violated)
    return "explained", (["expected"] if expected else [])


def _expects_violation(plan: Plan, label: str, scenario: str) -> bool:
    for item in plan.items:
        if item.get("kind") == "assumption" and item.get("label") == label:
            return (item.get("expect") or {}).get(scenario) == "violated"
    return False


# -- the verdict -----------------------------------------------------------------------
def _judge(plan: Plan, claim: Claim, scenario: str, messages: list[str]) -> tuple[str, dict]:
    relation = claim.relation.strip()
    exact, approx = relation in _EXACT, relation in _APPROX
    if not (exact or approx):
        raise _NotApplicable(
            f"the relation {relation!r} is an inequality or a sign claim; pathMgr confirms "
            "identities and approximations of second moments only"
        )
    if claim.claim_kind == "qualitative":
        raise _NotApplicable("the claim is qualitative; it has no operational form to evaluate")
    mode = (claim.options or {}).get("mode")
    if mode == "conditional":
        raise _NotApplicable("a conditional claim is a statement about genotypes; pathMgr computes unconditional second moments")

    sc = plan.scenarios[scenario]
    pm = build_path_model(sc.spec_for(), plan.scenarios)
    letters, elements = _elements(pm, claim)
    on = ((claim.options or {}).get("on") or {}).get("generation")
    on_symbol = (claim.options or {}).get("on_symbol")
    value_identity = False
    tolerance = _tolerance(plan, claim, messages) if approx else None
    if approx and not pm.parameters and not pm.numeric_build:
        raise _NotApplicable(
            "an approximate claim is judged numerically at the scenario's parameters, and the "
            "path_model spec gives none"
        )

    rows: list[dict] = []
    worst = "holds"
    shown: dict[str, Any] = {}
    neglected = False
    deviations: list[float] = []
    evaluated: list[dict] = []
    skipped: list[str] = []
    for env in elements:
        seen: list[tuple[str, str, str]] = []
        try:
            lhs = _convert(pm, claim.lhs, plan, env, seen, on, on_symbol, values=True)
            date = pm.last_date
            rhs = _convert(pm, claim.rhs, plan, env, seen, on, on_symbol, values=True)
            _check_date(pm, on, env, date, pm.last_date)
        except OutsideModel as why:
            skipped.append(f"{_env_label(env) or 'the claim'}: {why}")
            continue
        evaluated.append(env)
        if _has_nodes(lhs - rhs):
            # an identity between the values of nodes (design form B): the two sides are the
            # same random variable when their difference has variance zero and mean zero
            if not exact:
                raise _NotApplicable("an approximate identity between node values is not evaluated")
            value_identity = True
            variance, constant = pm.value_variance(lhs - rhs)
            diff = sp.factor(pm.reduce(variance, canonical=True))
            zero = sp.simplify(diff) == 0 and sp.simplify(pm.reduce(constant, canonical=True)) == 0
            if sp.simplify(constant) != 0:
                diff = sp.factor(pm.reduce(constant, canonical=True))
        else:
            diff = sp.factor(pm.reduce(lhs - rhs, canonical=True))
            zero = sp.simplify(diff) == 0
        label = _env_label(env)
        row = {"element": label} if label else {}
        if exact:
            ok = zero
            if not zero:
                row["difference"] = sp.sstr(diff)
        else:
            lhs_n, rhs_n = pm.numeric(pm.reduce(lhs)), pm.numeric(pm.reduce(rhs))
            dev = sp.simplify(lhs_n - rhs_n)
            if dev.free_symbols:
                raise _NotApplicable(
                    "after substituting the spec's parameters the claim still has free symbols: "
                    + ", ".join(sorted(s.name for s in dev.free_symbols))
                )
            d = float(sp.N(dev))
            scale = _scale(pm, tolerance, plan, env, rhs_n)
            band = _band(tolerance, scale)
            ok = abs(d) <= band
            deviations.append(d)
            row.update({"deviation": d, "band": band, "neglected_term": sp.sstr(diff)})
            neglected = neglected or not zero
        row["verdict"] = "holds" if ok else "violated"
        if not ok:
            worst = "violated"
        rows.append(row)
        shown = {"lhs": lhs, "rhs": rhs, "diff": diff}
        rows.extend(_decomposition(pm, seen, env))

    if not evaluated:
        raise _NotApplicable(
            "the path model contains none of the claim's instances"
            + (f" ({', '.join(letters)})" if letters else "") + "; " + "; ".join(dict.fromkeys(skipped[:3]))
        )
    fields: dict[str, Any] = {"table": rows, "flags": [], "messages": []}
    if letters:
        fields["instance"] = {k: list(dict.fromkeys(env[k] for env in evaluated)) for k in letters}
        if skipped:
            fields["messages"].append("instances outside the model, not evaluated: " + "; ".join(skipped[:6]))
    single = len(evaluated) == 1 and not evaluated[0]
    if value_identity:
        fields["messages"].append(
            "an identity between node values, checked as Var(lhs - rhs) = 0 with mean zero; a "
            "violation's deviation is Var(lhs - rhs), or the difference of the means"
        )
    if exact:
        if worst == "holds":
            fields["flags"].append("identity")
            fields["messages"].append(
                "identity: the difference simplifies to zero in the model's base symbols "
                f"({', '.join(pm.basis) or 'its own symbols'}); this is algebra, not evidence from data"
            )
        if single:
            fields["lhs"] = sp.sstr(pm.reduce(shown["lhs"]))
            fields["rhs"] = sp.sstr(pm.reduce(shown["rhs"]))
            if worst == "violated":
                fields["deviation"] = sp.sstr(shown["diff"])
        elif worst == "violated":
            fields["deviation"] = "; ".join(
                f"{r['element']}: {r['difference']}" for r in rows if r.get("verdict") == "violated" and "difference" in r
            )
    else:
        fields["tolerance"] = dict(tolerance)
        bands = [r["band"] for r in rows if "band" in r]
        if bands:
            fields["band"] = bands[0] if single else bands
        if deviations:
            fields["deviation"] = max(deviations, key=abs)
        if single:
            fields["lhs"] = float(sp.N(pm.numeric(pm.reduce(shown["lhs"]))))
            fields["rhs"] = float(sp.N(pm.numeric(pm.reduce(shown["rhs"]))))
        if neglected:
            fields["flags"].append("neglected_term" if worst == "holds" else "nonzero_deviation")
            fields["messages"].append(
                "neglected term (exact lhs - rhs): "
                + ("; ".join(f"{r.get('element', '')}{': ' if r.get('element') else ''}{r['neglected_term']}"
                             for r in rows if "neglected_term" in r))
            )
    outside = _outside_basis(pm, shown.get("diff"))
    if outside:
        fields["messages"].append("the difference has symbols outside the scenario's basis: " + ", ".join(outside))
    return worst, fields


def _has_nodes(expr: sp.Expr) -> bool:
    return any(s.name.startswith("node::") for s in expr.free_symbols)


def _outside_basis(pm: PathModel, diff) -> list[str]:
    if diff is None or not pm.basis:
        return []
    allowed = set(pm.basis)
    if "V_A" in allowed:  # the design's own example basis names V_A for the base variance V_A0
        allowed.add("V_A0")
    return sorted(s.name for s in diff.free_symbols if s.name not in allowed)


# -- instances: the claim's for-letters ----------------------------------------------------
def _generation_filter(claim: Claim):
    """The generations the claim's ``generations`` option allows (a list or ``{from, to}``), or None."""
    g = (claim.options or {}).get("generations")
    if isinstance(g, (list, tuple)):
        return lambda v: not isinstance(v, int) or v in g
    if isinstance(g, dict):
        lo, hi = g.get("from"), g.get("to")
        return lambda v: not isinstance(v, int) or ((lo is None or v >= lo) and (hi is None or v <= hi))
    return None


def _elements(pm: PathModel, claim: Claim) -> tuple[list[str], list[dict]]:
    """The claim's ``for`` letters that are looped over, and each combination of their values.

    Generations, sites and origins are looped over the model's own sets; an individual letter is
    mapped by the scenario (a pair or relation set was expanded by the compile step), so it is
    not. The combinations include ones the model may not contain; the caller skips those.
    """
    sets = {"generation": pm.model_generations, "site": pm.model_sites, "origin": pm.model_origins}
    allowed = _generation_filter(claim)
    names: list[str] = []
    values: list[list] = []
    if _by_site(claim.lhs) or _by_site(claim.rhs):
        # a per-site statistic (``var(x; by=site)``): the claim is one statement per site
        sites = pm.model_sites()
        if isinstance(sites, str):
            raise Unsupported("the claim is per site (by=site); " + sites)
        names.append(BY_SITE)
        values.append(list(sites))
    for letter, type_name in claim.for_.items():
        kind = _SET_TYPES.get(str(type_name))
        if kind not in sets or not _LETTER.match(str(letter)):
            continue
        elements = sets[kind]()
        if isinstance(elements, str):
            raise Unsupported(elements)
        if kind == "generation" and allowed is not None:
            elements = [v for v in elements if allowed(v)]
        names.append(letter)
        values.append(list(elements))
    if not names:
        return [], [{}]
    return names, [dict(zip(names, combo)) for combo in itertools.product(*values)]


def _by_site(tree: Any) -> bool:
    """Does a statistic in ``tree`` carry ``by=site``?"""
    if isinstance(tree, list):
        return any(_by_site(x) for x in tree)
    if not isinstance(tree, dict):
        return False
    if tree.get("type") == "stat" and str((tree.get("options") or {}).get("by", "")).lower() in ("site", "sites"):
        return True
    return any(_by_site(v) for v in tree.values() if isinstance(v, (dict, list)))


def _check_date(pm: PathModel, on: Any, env: dict, *dates: int | None) -> None:
    """The claim is measured at ``on`` (document time); the model's individuals must be there."""
    if on is None or pm.stationary and not pm.random_mating:
        return
    where = _evaluated_generation(on, env)
    known = [d for d in dates if d is not None]
    if isinstance(where, int) and known and where != max(known):
        raise OutsideModel(
            f"the claim is measured at generation {where}, and the model's individuals are at "
            f"generation {max(known)}"
        )


def _env_label(env: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in env.items())


def _convert(pm: PathModel, tree: dict, plan: Plan, env: dict, seen: list, on: Any = None,
             on_symbol: dict | None = None, values: bool = False) -> sp.Expr:
    """``tree`` as a sympy expression, noting each cov or var of two single nodes in ``seen``.

    The implicit per-site letter (:data:`BY_SITE`) of a ``by=site`` claim is passed as the site
    to read the statistic at, not as a letter of the claim.
    """

    def observe(kind: str, nodes: list) -> None:
        if kind in ("cov", "var") and None not in nodes and len(nodes) == (2 if kind == "cov" else 1):
            pair = (kind, nodes[0], nodes[-1])
            if pair not in seen:
                seen.append(pair)

    env = dict(env)
    by_site = env.pop(BY_SITE, None)
    return pm.convert(tree, plan.symbols, env, relation_sets=plan.raw.get("relation_sets"), on=on,
                      observe=observe, by_site=by_site, values=values, on_symbol=on_symbol)


# -- tolerance -------------------------------------------------------------------------------
def _tolerance(plan: Plan, claim: Claim, messages: list[str]) -> dict:
    tol = dict(claim.tolerance or {})
    if not tol:
        tol = dict(((plan.raw.get("tolerance") or {}).get("approx")) or {})
    if not (set(tol) & {"abs", "rel"}):
        tol = dict(DEFAULT_APPROX_TOLERANCE)
        messages.append(f"no tolerance in the claim or the plan; used the default {tol}")
    return tol


def _scale(pm: PathModel, tol: dict, plan: Plan, env: dict, rhs: sp.Expr) -> float | None:
    if "rel" not in tol:
        return None
    of = tol.get("of")
    if of is None:
        return abs(float(sp.N(rhs)))
    if isinstance(of, (int, float)) and not isinstance(of, bool):
        return abs(float(of))
    if isinstance(of, dict):
        val = pm.numeric(pm.reduce(_convert(pm, of, plan, env, [])))
        if val.free_symbols:
            raise _NotApplicable("the tolerance scale has free symbols at the scenario's parameters")
        return abs(float(sp.N(val)))
    raise _NotApplicable(f"the tolerance scale {of!r} is not a number or an expression tree")


def _band(tol: dict, scale: float | None) -> float:
    parts = []
    if "abs" in tol:
        parts.append(float(tol["abs"]))
    if "rel" in tol and scale is not None:
        parts.append(float(tol["rel"]) * scale)
    return max(parts) if parts else 0.0


# -- the decomposition ---------------------------------------------------------------------
def _decomposition(pm: PathModel, seen: list[tuple[str, str, str]], env: dict) -> list[dict]:
    """One row per Wright chain of each cov or var of two nodes in the claim."""
    if not seen:
        return []
    from ..core.tracing import WrightTracer

    rows: list[dict] = []
    tracer = WrightTracer(pm.model, max_chains=_TRACE_LIMIT)
    for kind, x, y in seen:
        name = f"{kind}({x}, {y})" if kind == "cov" else f"var({x})"
        try:
            chains = tracer.trace(x, y).sorted_chains()
        except Exception as err:  # chain limit, a cyclic model, a missing node: keep the verdict
            rows.append({"row": "decomposition", "statistic": name, "unavailable": f"{type(err).__name__}: {err}"})
            continue
        for chain in chains[:MAX_CHAIN_ROWS]:
            row = {"row": "chain", "statistic": name, "chain": chain.path_string(),
                   "copaths": len(chain.crossings), "contribution": sp.sstr(chain.contribution)}
            if env:
                row["element"] = _env_label(env)
            rows.append(row)
        if len(chains) > MAX_CHAIN_ROWS:
            rows.append({"row": "decomposition", "statistic": name,
                         "truncated": f"{len(chains)} chains in all; the first {MAX_CHAIN_ROWS} are listed"})
    return rows
