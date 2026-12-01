"""Expression trees of the compiled plan, converted to sympy.

The tree is JSON (integration design section 5.4). Node types:

``{"type": "num", "value": 0.5}``
``{"type": "sym", "name": "V_A", "indices": {"t": "t"}}``
``{"type": "op", "op": "add|mul|div|pow|neg|sqrt|log|log2|exp", "args": [...]}``
``{"type": "sum", "index": "k", "lower": expr, "upper": expr, "body": expr}``
``{"type": "stat", "stat": "var|cov|corr|mean", "args": [...], "options": {...}}``

pathMgr reads trees; it never writes them. Symbols and moment statistics are resolved
through caller-supplied callbacks, because the meaning of a leaf depends on the model
(its declared symbols, its nodes). Without callbacks, symbols become plain sympy
``Symbol`` objects named after the tree and statistics raise :class:`Unsupported`.
"""

from __future__ import annotations

from typing import Any, Callable

import sympy as sp


class ExprError(ValueError):
    """A malformed expression tree."""


class Unsupported(ExprError):
    """A well-formed tree pathMgr cannot evaluate; the message is the ``not_applicable`` reason."""


SymbolResolver = Callable[[str, dict], sp.Expr]
StatResolver = Callable[[str, list, dict], sp.Expr]


def default_symbol_name(name: str, indices: dict) -> str:
    """``V_A`` with ``{"t": "t"}`` becomes ``V_A[t=t]``; no indices leaves the name."""
    if not indices:
        return name
    return name + "[" + ",".join(f"{k}={v}" for k, v in sorted(indices.items())) + "]"


def _default_symbol(name: str, indices: dict) -> sp.Expr:
    return sp.Symbol(default_symbol_name(name, indices))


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


_OPS: dict[str, tuple[int | None, Callable[..., sp.Expr]]] = {
    "add": (None, lambda *a: sp.Add(*a)),
    "mul": (None, lambda *a: sp.Mul(*a)),
    "div": (2, lambda a, b: a / b),
    "pow": (2, lambda a, b: a**b),
    "neg": (1, lambda a: -a),
    "sqrt": (1, sp.sqrt),
    "exp": (1, sp.exp),
    "log": (1, sp.log),
    "log2": (1, lambda a: sp.log(a, 2)),
}


def to_sympy(
    tree: dict,
    symbol: SymbolResolver | None = None,
    stat: StatResolver | None = None,
) -> sp.Expr:
    """Convert an expression tree to a sympy expression.

    ``symbol(name, indices)`` returns the sympy object for a leaf (use the model's own
    symbols here so the result is comparable with its covariances); ``stat(kind, args,
    options)`` receives a moment statistic with its arguments already converted.
    """
    symbol = symbol or _default_symbol
    stat = stat or _default_stat

    def conv(n: Any) -> sp.Expr:
        if not isinstance(n, dict) or "type" not in n:
            raise ExprError(f"expression node must be an object with a 'type': {n!r}")
        t = n["type"]
        if t == "num":
            return _num(n.get("value"))
        if t == "sym":
            return symbol(n["name"], dict(n.get("indices") or {}))
        if t == "op":
            op = n.get("op")
            if op not in _OPS:
                raise ExprError(f"unknown operation {op!r}")
            arity, fn = _OPS[op]
            args = [conv(a) for a in n.get("args", ())]
            if (arity is None and len(args) < 1) or (arity is not None and len(args) != arity):
                raise ExprError(f"operation {op!r} got {len(args)} arguments")
            return fn(*args)
        if t == "sum":
            if n.get("excluding"):
                raise Unsupported("a sum with an excluded index (k != l) is not evaluated symbolically")
            k = sp.Symbol(n["index"], integer=True)
            lo, hi = n.get("lower"), n.get("upper")
            if lo is None or hi is None:
                raise Unsupported(f"sum over {n['index']!r} has no explicit bounds")
            body = conv(n["body"])
            lo_e, hi_e = conv(lo), conv(hi)
            # The body was built with the index as a plain symbol only if the resolver did so;
            # an unresolved index is a dummy of the same name.
            return sp.Sum(body, (k, lo_e, hi_e)).doit() if (lo_e.is_Integer and hi_e.is_Integer) else sp.Sum(body, (k, lo_e, hi_e))
        if t == "stat":
            return stat(n["stat"], [conv(a) for a in n.get("args", ())], dict(n.get("options") or {}))
        raise ExprError(f"unknown node type {t!r}")

    return conv(tree)
