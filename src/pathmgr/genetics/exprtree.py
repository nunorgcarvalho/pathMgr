"""Expression trees of the compiled plan, converted to sympy.

The tree is JSON (integration design section 5.4). Node types:

``{"type": "num", "value": 0.5}``
``{"type": "sym", "name": "V_A", "indices": {"t": "t"}, "role": "j", "trait": "edu.g"}``
  (``role`` and ``trait`` optional; index values are literals or index expressions as text)
``{"type": "op", "op": "add|mul|div|pow|neg|abs|sqrt|log|log2|exp", "args": [...]}``
  (comparisons ``eq|ne|lt|le|gt|ge`` occur only inside ``where=`` options, which are
  passed to the statistic resolver unconverted)
``{"type": "sum", "index": "k", "over": "site", "lower": expr|null, "upper": expr|null,
"excluding": "l", "body": expr}``  (binding rules: integration design section 5.7)
``{"type": "stat", "stat": "var|cov|corr|mean|sd|sum|count|fraction|quantile|slope",
"args": [...], "options": {...}, "given": [...]}`` (``\\E`` is ``mean``; ``given`` holds
conditioning and reaches the resolver converted, as ``options["given"]``)
``{"type": "call", "name": "rank_one_fit", "args": [...], "options": {...}}``

Index sums (design section 5.7, "Index sums") bind by name: the body's ``sym`` index values equal
to the sum's ``index`` are the bound letter, and a sum is **expanded** by substituting each
element of the index set for that letter. ``over`` names the index type (``site``,
``generation``, ``individual``, ``origin``, ``relation``); null ``lower`` and ``upper`` mean the
whole index set of that type, which the caller supplies as ``index_sets`` (a value that is a
string is the reason that set does not exist in the model, raised as :class:`Unsupported`).
Non-null bounds (sums over generations) are integer ranges. ``excluding`` names a letter that
is free in the sum; the caller binds it through ``env`` (the values of the claim's ``for``
letters), and the terms where the element equals it are dropped. A text index expression
(``t+1``) is evaluated once every letter in it is bound to an integer.

pathMgr reads trees; it never writes them. Symbols and moment statistics are resolved
through caller-supplied callbacks, because the meaning of a leaf depends on the model
(its declared symbols, its nodes). Without callbacks, symbols become plain sympy
``Symbol`` objects named after the tree and statistics raise :class:`Unsupported`.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

import sympy as sp


class ExprError(ValueError):
    """A malformed expression tree."""


class Unsupported(ExprError):
    """A well-formed tree pathMgr cannot evaluate; the message is the ``not_applicable`` reason."""


class OutsideModel(Unsupported):
    """An index value the model does not contain (a generation past its last, a site it lacks).

    The caller skips that instance of the claim and carries on with the others; only when the
    model contains none of the claim's instances is the claim ``not_applicable``, with this
    message as the reason.
    """


SymbolResolver = Callable[[str, dict, str | None, str | None], sp.Expr]  # name, indices, role, trait
CallResolver = Callable[[str, list, dict], sp.Expr]
StatResolver = Callable[[str, list, dict], sp.Expr]


def default_symbol_name(name: str, indices: dict, role: str | None = None, trait: str | None = None) -> str:
    """``V_A`` with ``{"t": "t"}`` becomes ``V_A[t=t]``; a trait prefixes, a role follows as ``@j``."""
    out = f"{trait}.{name}" if trait else name
    if indices:
        out += "[" + ",".join(f"{k}={v}" for k, v in sorted(indices.items())) + "]"
    if role:
        out += f"@{role}"
    return out


def _default_symbol(name: str, indices: dict, role: str | None = None, trait: str | None = None) -> sp.Expr:
    return sp.Symbol(default_symbol_name(name, indices, role, trait))


def _default_call(name: str, args: list, options: dict) -> sp.Expr:
    raise Unsupported(f"registered function {name!r} is not evaluated symbolically")


def _default_stat(stat: str, args: list, options: dict) -> sp.Expr:
    raise Unsupported(f"moment statistic {stat!r} needs a model to evaluate it")


def _num(value: Any) -> sp.Expr:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ExprError(f"bad number {value!r}")
    if isinstance(value, float):
        # Rational(str) keeps 0.5 exact and 0.1 as 1/10, so equality with hand-built
        # sympy expressions does not depend on binary floating point.
        return sp.Rational(repr(value)) if "e" not in repr(value).lower() else sp.Float(value)
    return sp.Rational(value)


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9']*")
_INT_ARITH = re.compile(r"^\s*[+-]?\s*\d+(\s*[+-]\s*\d+)*\s*$")


def substitute_index(value: Any, env: dict) -> Any:
    """An index value (a literal or a text expression) with the bound letters replaced.

    A value that is exactly a bound letter becomes the element itself (keeping its type). A text
    expression such as ``t+1`` has its bound identifiers replaced and, when what remains is
    integer arithmetic, is evaluated; otherwise it is returned as text. A value with no bound
    letter is returned unchanged.
    """
    if not env or not isinstance(value, str):
        return value
    if value in env:
        return env[value]
    hit = False

    def sub(match: re.Match) -> str:
        nonlocal hit
        if match.group(0) in env:
            hit = True
            return str(env[match.group(0)])
        return match.group(0)

    out = _TOKEN.sub(sub, value)
    if not hit:
        return value
    if _INT_ARITH.match(out):
        return int(sum(int(t.replace(" ", "")) for t in re.findall(r"[+-]?\s*\d+", out)))
    return out


_OPS: dict[str, tuple[int | None, Callable[..., sp.Expr]]] = {
    "add": (None, lambda *a: sp.Add(*a)),
    "mul": (None, lambda *a: sp.Mul(*a)),
    "div": (2, lambda a, b: a / b),
    "pow": (2, lambda a, b: a**b),
    "neg": (1, lambda a: -a),
    "abs": (1, sp.Abs),
    "sqrt": (1, sp.sqrt),
    "exp": (1, sp.exp),
    "log": (1, sp.log),
    "log2": (1, lambda a: sp.log(a, 2)),
}


def to_sympy(
    tree: dict,
    symbol: SymbolResolver | None = None,
    stat: StatResolver | None = None,
    call: CallResolver | None = None,
    env: Mapping[str, Any] | None = None,
    index_sets: Mapping[str, Sequence | str] | None = None,
) -> sp.Expr:
    """Convert an expression tree to a sympy expression.

    ``symbol(name, indices)`` returns the sympy object for a leaf (use the model's own
    symbols here so the result is comparable with its covariances); ``stat(kind, args,
    options)`` receives a statistic with its arguments already converted (options are raw);
    ``call(name, args, options)`` likewise for registered functions. ``env`` binds index letters
    (the claim's ``for`` letters, already given a value) and ``index_sets`` supplies the elements
    of each index type for sums with null bounds; both are described in the module docstring.
    The symbol callback receives the index values after substitution.
    """
    call = call or _default_call
    symbol = symbol or _default_symbol
    stat = stat or _default_stat

    env0 = dict(env or {})
    sets = dict(index_sets or {})

    def expand_sum(n: dict, e: dict) -> sp.Expr:
        index = n["index"]
        over = n.get("over")
        lo, hi = n.get("lower"), n.get("upper")
        excluded = n.get("excluding")
        if (lo is None) != (hi is None):
            raise ExprError(f"sum over {index!r} gives only one of lower and upper")
        if lo is None:
            if over is None:
                raise Unsupported(f"sum over {index!r} has no bounds and no index type")
            elements = sets.get(over)
            if elements is None:
                raise Unsupported(f"sum over {index!r}: no index set for type {over!r} in this model")
            if isinstance(elements, str):
                raise Unsupported(elements)
            elements = list(elements)
        else:
            lo_e, hi_e = conv(lo, e), conv(hi, e)
            if not (lo_e.is_Integer and hi_e.is_Integer):
                if excluded:
                    raise Unsupported(f"sum over {index!r} has symbolic bounds and an excluded index")
                # symbolic bounds: the body cannot be expanded, keep an unevaluated Sum
                k = sp.Symbol(index, integer=True)
                return sp.Sum(conv(n["body"], e), (k, lo_e, hi_e))
            elements = list(range(int(lo_e), int(hi_e) + 1))
        if excluded:
            if excluded not in e:
                raise Unsupported(
                    f"sum over {index!r} excludes {excluded!r}, which is not bound to a value here"
                )
            elements = [x for x in elements if x != e[excluded]]
        return sp.Add(*[conv(n["body"], {**e, index: x}) for x in elements])

    def conv(n: Any, e: dict) -> sp.Expr:
        if not isinstance(n, dict) or "type" not in n:
            raise ExprError(f"expression node must be an object with a 'type': {n!r}")
        t = n["type"]
        if t == "num":
            return _num(n.get("value"))
        if t == "sym":
            indices = {k: substitute_index(v, e) for k, v in dict(n.get("indices") or {}).items()}
            return symbol(n["name"], indices, n.get("role"), n.get("trait"))
        if t == "op":
            op = n.get("op")
            if op in ("eq", "ne", "lt", "le", "gt", "ge"):
                raise Unsupported(f"comparison {op!r} outside a where= option")
            if op not in _OPS:
                raise ExprError(f"unknown operation {op!r}")
            arity, fn = _OPS[op]
            args = [conv(a, e) for a in n.get("args", ())]
            if (arity is None and len(args) < 1) or (arity is not None and len(args) != arity):
                raise ExprError(f"operation {op!r} got {len(args)} arguments")
            return fn(*args)
        if t == "sum":
            return expand_sum(n, e)
        if t == "stat":
            opts = dict(n.get("options") or {})
            if n.get("given"):
                opts["given"] = [conv(g, e) for g in n["given"]]
            return stat(n["stat"], [conv(a, e) for a in n.get("args", ())], opts)
        if t == "call":
            return call(n["name"], [conv(a, e) for a in n.get("args", ())], dict(n.get("options") or {}))
        raise ExprError(f"unknown node type {t!r}")

    return conv(tree, env0)
