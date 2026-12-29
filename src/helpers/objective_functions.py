"""Restricted mathematical expressions for conic objective functions.

Requires SymPy (pip install sympy). The input is parsed with Python's AST
and an explicit allowlist, never with eval, sympify on strings, or exec.
See the expression example in jsons/objective_options.json.
Syntax: x1,...,xK; X12 or X1_2 for lifted matrix entries (one-based).
For multi-digit indices use X1_12, etc. X is symmetric.

Validation is structural and symbolic: it does NOT guarantee feasibility,
a real-valued domain on the feasible set, convexity, or representability.
"""
import ast
import math
import re
from dataclasses import dataclass

import sympy as sp

FUNCTIONS = {name: getattr(sp, name) for name in (
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "exp", "log", "sqrt", "Abs",
)}
FUNCTIONS["abs"] = sp.Abs
CONSTANTS = {"pi": sp.pi, "e": sp.E}
MAX_LENGTH = 4096
MAX_NODES = 300
MAX_LITERAL_EXPONENT = 100


class ObjectiveExpressionError(ValueError):
    """Invalid or unsupported objective expression."""


@dataclass(frozen=True)
class ExpressionResult:
    expression: sp.Expr
    status: str
    affine: bool


def x_symbol(i):
    return sp.Symbol(f"x{i}", real=True)


def X_symbol(i, j):
    i, j = sorted((i, j))
    return sp.Symbol(f"X_{i}_{j}", real=True)


def _variable(name, K, lifted):
    match = re.fullmatch(r"x([1-9][0-9]*)", name)
    if match:
        i = int(match.group(1))
        if i <= K:
            return x_symbol(i)
        raise ObjectiveExpressionError(f"Variable {name} is outside 1..{K}")
    match = re.fullmatch(r"X([1-9][0-9]*)_([1-9][0-9]*)", name)
    if not match:
        match = re.fullmatch(r"X([1-9])([1-9])", name)
    if match:
        if not lifted:
            raise ObjectiveExpressionError(f"{name} requires lifted_expression")
        i, j = map(int, match.groups())
        if not (i <= K and j <= K):
            raise ObjectiveExpressionError(f"Matrix entry {name} is outside 1..{K}")
        return X_symbol(i, j)
    if name in CONSTANTS:
        return CONSTANTS[name]
    raise ObjectiveExpressionError(f"Unknown symbol {name!r}")


def parse_expression(source, K, *, lifted=False):
    """Parse a scalar formula into a real-symbol SymPy expression."""
    if type(K) is not int or K < 1:
        raise ObjectiveExpressionError("K must be a positive integer")
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_LENGTH:
        raise ObjectiveExpressionError(f"Expression must be nonempty and at most {MAX_LENGTH} characters")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ObjectiveExpressionError("Invalid expression syntax; use ** for powers") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ObjectiveExpressionError(f"Expression exceeds {MAX_NODES} AST nodes")

    def build(node):
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is int and abs(value) <= 10**100:
                return sp.Integer(value)
            if type(value) is float and math.isfinite(value):
                # Use the decimal rendering of the parsed Python literal as a rational.
                return sp.Rational(str(value))
            raise ObjectiveExpressionError("Only finite real numeric literals are supported")
        if isinstance(node, ast.Name):
            return _variable(node.id, K, lifted)
        if isinstance(node, ast.UnaryOp):
            value = build(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return sp.Mul(-1, value, evaluate=False)
        if isinstance(node, ast.BinOp):
            a, b = build(node.left), build(node.right)
            if isinstance(node.op, ast.Add):
                return sp.Add(a, b, evaluate=False)
            if isinstance(node.op, ast.Sub):
                return sp.Add(a, sp.Mul(-1, b, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Mult):
                return sp.Mul(a, b, evaluate=False)
            if isinstance(node.op, ast.Div):
                if b.is_zero is True:
                    raise ObjectiveExpressionError("Division by zero")
                return sp.Mul(a, sp.Pow(b, -1, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Pow):
                # Reject huge literal powers and nested constant exponent towers.
                if not b.free_symbols:
                    if b.is_number and b.is_Atom:
                        if b.is_real is not True or abs(b) > MAX_LITERAL_EXPONENT:
                            raise ObjectiveExpressionError("Constant exponents must be real and within +/-100")
                    else:
                        # Accept simple rationals and signed literals, not constant towers.
                        if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.operand, ast.Constant):
                            if abs(node.right.operand.value) > MAX_LITERAL_EXPONENT:
                                raise ObjectiveExpressionError("Constant exponent exceeds limit")
                        elif not (isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Div)
                                  and isinstance(node.right.left, ast.Constant)
                                  and isinstance(node.right.right, ast.Constant)
                                  and node.right.right.value != 0
                                  and abs(node.right.left.value / node.right.right.value) <= MAX_LITERAL_EXPONENT):
                            raise ObjectiveExpressionError("Use a literal or simple rational constant exponent")
                return sp.Pow(a, b, evaluate=False)
            if isinstance(node.op, ast.BitXor):
                raise ObjectiveExpressionError("Use ** rather than ^ for exponentiation")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name in FUNCTIONS and len(node.args) == 1 and not node.keywords:
                arg = build(node.args[0])
                return FUNCTIONS[name](arg, evaluate=False)
        raise ObjectiveExpressionError(f"Unsupported syntax: {type(node).__name__}")

    try:
        result = build(tree.body)
        # Catch obvious non-real or undefined constant expressions, without
        # claiming that expressions with variables are real over their domains.
        if not result.free_symbols:
            simplified = result.doit()
            if simplified.is_finite is False or simplified.is_real is False or simplified.has(sp.nan, sp.zoo):
                raise ObjectiveExpressionError("Constant objective is undefined or non-real")
        return result
    except ObjectiveExpressionError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        raise ObjectiveExpressionError(f"Invalid mathematical expression: {exc}") from exc


def _degree(expr):
    """Conservative syntactic polynomial degree, without expanding high powers."""
    if not expr.free_symbols:
        return 0
    if expr.is_Symbol:
        return 1
    if expr.is_Add:
        ds = [_degree(a) for a in expr.args]
        return None if None in ds else max(ds)
    if expr.is_Mul:
        ds = [_degree(a) for a in expr.args]
        return None if None in ds else sum(ds)
    if expr.is_Pow:
        base, exponent = expr.args
        if exponent.is_Integer and exponent >= 0:
            d = _degree(base)
            return None if d is None else d * int(exponent)
    return None


def lift_quadratic_expression(expr):
    """Return exact lifted polynomial for degree <=2, or None if unsupported."""
    degree = _degree(expr)
    if degree is None or degree > 2:
        return None
    symbols = sorted(expr.free_symbols, key=lambda a: int(a.name[1:]))
    if not symbols:
        return expr
    poly = sp.Poly(expr, *symbols)
    out = []
    for exponents, coefficient in poly.terms():
        factors = [symbol for symbol, exponent in zip(symbols, exponents)
                   for _ in range(exponent)]
        if len(factors) == 2:
            i, j = (int(s.name[1:]) for s in factors)
            out.append(coefficient * X_symbol(i, j))
        elif len(factors) == 1:
            out.append(coefficient * factors[0])
        else:
            out.append(coefficient)
    return sp.Add(*out)


def rank_one_substitution(expr):
    """Substitute X_ij = x_i*x_j only for matrix symbols actually present."""
    substitutions = {}
    for symbol in expr.free_symbols:
        match = re.fullmatch(r"X_([1-9][0-9]*)_([1-9][0-9]*)", symbol.name)
        if match:
            i, j = map(int, match.groups())
            substitutions[symbol] = x_symbol(i)*x_symbol(j)
    return expr.xreplace(substitutions)


def validate_expression_objective(objective, K):
    """Check formula syntax and optional explicit lift's rank-one identity.

    An unresolved symbolic equivalence is rejected, not silently accepted.
    Equality where expressions are defined is not a proof of equal domains.
    """
    original = parse_expression(objective["expression"], K)
    if "lifted_expression" in objective:
        explicit = parse_expression(objective["lifted_expression"], K, lifted=True)
        try:
            difference = sp.simplify(rank_one_substitution(explicit) - original)
        except Exception as exc:
            raise ObjectiveExpressionError("Could not verify lifted_expression symbolically") from exc
        if difference != 0 and difference.is_zero is not True:
            raise ObjectiveExpressionError(
                "lifted_expression could not be verified equal to expression at X = x*x^T"
            )
    return original


def expression_for_formulation(objective, K, *, lifted=False):
    """Choose original, explicit lift, exact quadratic lift, or unchanged F(x)."""
    original = validate_expression_objective(objective, K)
    if not lifted:
        return ExpressionResult(original, "original", _degree(original) in (0, 1))
    if "lifted_expression" in objective:
        expr = parse_expression(objective["lifted_expression"], K, lifted=True)
        status = "explicit"
    else:
        candidate = lift_quadratic_expression(original)
        if candidate is None:
            expr, status = original, "unchanged_nonlinear"
        else:
            expr, status = candidate, "automatic_polynomial"
    return ExpressionResult(expr, status, _degree(expr) in (0, 1))


def expression_latex(expr):
    names = {}
    for symbol in expr.free_symbols:
        if symbol.name.startswith("X_"):
            _, i, j = symbol.name.split("_")
            names[symbol] = rf"X_{{{i},{j}}}"
        else:
            names[symbol] = rf"x_{{{symbol.name[1:]}}}"
    return sp.latex(expr, symbol_names=names)
