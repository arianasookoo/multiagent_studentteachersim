"""Comparing a student's answer with the answer key by value, using sympy."""

import re

import pandas as pd
import sympy
from sympy.parsing.sympy_parser import (implicit_multiplication_application,
                                        parse_expr, standard_transformations)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_INEQ = re.compile(r"(<=|>=|<|>)")
_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}


def _clean(ans):
    s = str(ans).strip().strip("$").strip().rstrip(".")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = s.replace("\\(", "").replace("\\)", "")
    if "≈" in s:  # "√14 ≈ 3.74" -> "3.74"
        s = s.split("≈")[-1]
    s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
    # Square roots: without this sympy reads "√" as a variable name.
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r" sqrt(\1)", s)
    s = re.sub(r"√\s*\(", " sqrt(", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-zA-Z])", r" sqrt(\1)", s)
    s = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s)  # "4*sqrt10"
    s = s.replace("{", "(").replace("}", ")").strip()
    # Units: "10 dollars" -> "10".
    s = re.sub(r"^(-?\d+(?:\.\d+)?)\s*(?!sqrt)[a-zA-Z]{2,}[a-zA-Z ]*$", r"\1", s)
    for a, b in {"²": "**2", "³": "**3", "^": "**", "−": "-", "≤": "<=", "≥": ">=",
                 "·": "*", "×": "*", "\\leq": "<=", "\\geq": ">=", "\\le": "<=", "\\ge": ">=",
                 "\\cdot": "*"}.items():
        s = s.replace(a, b)
    return s


def _expr(s):
    return parse_expr(s.strip(), transformations=_TRANSFORMS)


def parse_answer(ans):
    """Turn an answer into ('ineq', op, value), ('expr', sympy_expr) or ('str', text)."""
    s = _clean(ans)
    try:
        parts = _INEQ.split(s)
        if len(parts) == 3:  # x > 5.67  or  5.67 < x
            lhs, op, rhs = parts
            if re.fullmatch(r"\s*[a-zA-Z]\s*", rhs):
                lhs, op, rhs = rhs, _FLIP[op], lhs
            return ("ineq", op, _expr(rhs))
        if "=" in s:  # "x = 3" -> "3"
            s = s.split("=")[-1]
        return ("expr", _expr(s))
    except Exception:
        return ("str", s.lower().replace(" ", ""))


def _equal_expr(a, b):
    diff = sympy.expand(a - b)
    if diff == 0:
        return True
    # Rounded decimals: 17/3 should match 5.67.
    return diff.is_number and abs(float(diff)) < 0.01


def same(a, b):
    """True if two answers mean the same thing: '3/1' == '3', 'x = 3' == '3',
    'x > 17/3' == 'x > 5.67', '81 + 18x + x²' == 'x² + 18x + 81'."""
    if a is None or b is None or (isinstance(b, float) and pd.isna(b)):
        return False
    pa, pb = parse_answer(a), parse_answer(b)
    if pa[0] != pb[0]:
        return False
    try:
        if pa[0] == "ineq":
            return pa[1] == pb[1] and _equal_expr(pa[2], pb[2])
        if pa[0] == "expr":
            return _equal_expr(pa[1], pb[1])
    except Exception:
        pass
    return pa[-1] == pb[-1]
