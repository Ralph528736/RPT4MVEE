"""Render original or lifted conic JSON into LaTeX.

Only expression objectives require SymPy.
The numerical arrays are never modified. The optional latex
metadata is trusted raw LaTeX math, not executable Python or symbolic algebra.

The output uses the input filename with a .tex extension in tex/original
or tex/lifted, according to the JSON document format.

Run from the repository root with PowerShell.

    $original = "jsons/original/conic_x_notation.json"
    $lifted = "jsons/lifted/conic_xX_notation.json"
    python -m tex.conic_json_to_latex $original
    python -m tex.conic_json_to_latex $lifted --original $original

You can also run the script directly.

    python tex/conic_json_to_latex.py $original
"""
import argparse
import math
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import TEX_DIR
from src.checks.validate_conic_json import (
    ValidationError,
    as_pencil,
    load_problem,
    validate_document,
    validate_problem,
)

MODES = ("numeric-matrix", "numeric-expanded", "symbolic-full",
         "symbolic-shorthand", "mixed", "numeric", "symbolic")


def normalize_mode(mode):
    key = mode.strip().lower().replace("_", "-").replace(" ", "-")
    if key not in MODES:
        raise ValueError(f"Unknown display mode: {mode!r}")
    return {"numeric": "numeric-matrix", "symbolic": "symbolic-full"}.get(key, key)


x = r"\boldsymbol{x}"
X = r"\boldsymbol{X}"


def num(value):
    """Format finite real numbers, maintaining the previous 15-digit display."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite numerical coefficient")
    s = str(value) if isinstance(value, int) else format(value, ".15g")
    if "e" in s:
        a, b = s.split("e")
        return a + r"\times 10^{" + str(int(b)) + "}"
    return s


def matrix(rows):
    body = r"\\".join(" & ".join(num(v) for v in row) for row in rows)
    # amsmath bmatrix defaults to a maximum of 10 columns.
    if len(rows[0]) > 10:
        return (r"\left[\begin{array}{" + "r"*len(rows[0]) + "}" + body
                + r"\end{array}\right]")
    return r"\begin{bmatrix}" + body + r"\end{bmatrix}"


def vector(values):
    return matrix([[v] for v in values])


def scalar_or_vector(values):
    return num(values[0]) if len(values) == 1 else vector(values)


def default_symbol(name, index, component=None, term=None, bold=True):
    """Generate an indexed coefficient name; indices refer to rendered maps."""
    indices = [str(index)]
    if component is not None:
        indices.append(str(component))
    if term is not None:
        indices.append(str(term))
    symbol = r"\boldsymbol{" + name + "}" if bold else name
    return symbol + "_{" + ",".join(indices) + "}"


class Notation:
    """One rendering context, including a deduplicated coefficient glossary."""

    def __init__(self, display_mode="numeric"):
        self.style = normalize_mode(display_mode)
        self.display_mode = self.style.split("-")[0]
        self.definitions = {}

    def coefficient(self, data, key, symbol, numeric_renderer):
        value = data[key]
        if self.display_mode == "numeric":
            return numeric_renderer(value)
        custom = data.get("latex", {}).get(key)
        if custom is None and self.display_mode == "mixed":
            return numeric_renderer(value)
        name = custom.strip() if custom is not None else symbol
        # Reject an exact symbol reused for different numerical data.
        if name in self.definitions:
            old_value, old_renderer = self.definitions[name]
            if old_value != value or old_renderer != numeric_renderer:
                raise ValueError(f"Conflicting coefficient definitions for {name!r}")
        else:
            self.definitions[name] = (value, numeric_renderer)
        return name

    def appendix(self):
        if not self.definitions:
            return ""
        lines = [r"\subsection*{Numerical definitions of symbolic coefficients}"]
        for name, (value, renderer) in self.definitions.items():
            lines.extend([r"\[", name + " = " + renderer(value), r"\]"])
        return "\n".join(lines)


def render_coefficient(data, key, default, numeric_renderer, display_mode="numeric"):
    """Convenient independent coefficient renderer (without a shared glossary)."""
    return Notation(display_mode).coefficient(data, key, default, numeric_renderer)


def _number(v):
    # Accumulate decimal input exactly, including cancellations across X_terms.
    return Fraction(str(v))


def _polynomial(linear, quadratic, constant, lifted=True, quadratic_first=False):
    """Format a scalar using symmetric coordinates, omitting 0 and unit factors."""
    first = [(v, rf"x_{{{i}}}") for i, v in enumerate(linear, 1)]
    second = []
    for (i, j), v in sorted(quadratic.items()):
        if lifted:
            name = rf"X_{{{i},{j}}}"
        elif i == j:
            name = rf"x_{{{i}}}^2"
        else:
            name = rf"x_{{{i}}} x_{{{j}}}"
        second.append((v, name))
    parts = []
    for v, name in (second + first if quadratic_first else first + second) + [(constant, "")]:
        if not v:
            continue
        sign = (" - " if v < 0 else " + ") if parts else ("-" if v < 0 else "")
        magnitude = abs(v)
        if name and magnitude == 1:
            factor = ""
        elif magnitude.denominator == 1:
            factor = str(magnitude.numerator)
        else:
            # All coefficients here come from finite decimal sums and products.
            with localcontext() as ctx:
                ctx.prec = 15
                factor = format(Decimal(magnitude.numerator) / Decimal(magnitude.denominator), "g")
            if "e" in factor:
                mantissa, power = factor.split("e")
                factor = mantissa + r"\times 10^{" + str(int(power)) + "}"
        parts.append(sign + factor + (" " if factor and name else "") + name)
    return "".join(parts) or "0"


def _expanded_rows(m):
    """Expand each row of A x + sum P X R + b with X symmetric."""
    rows = []
    for k, row in enumerate(m["A"]):
        coefficients = {}
        for term in m.get("X_terms", []):
            for i, p in enumerate(term["pre"][k], 1):
                if not p:
                    continue
                for j, (r,) in enumerate(term["post"], 1):
                    if r:
                        key = (min(i, j), max(i, j))
                        coefficients[key] = coefficients.get(key, 0) + _number(p)*_number(r)
        rows.append(_polynomial(map(_number, row), coefficients, _number(m["b"][k])))
    return rows


def _expanded_psd(c):
    f = as_pencil(c["cone"], c["affine"])
    A = f["A"]
    n = c["cone"]["matrix_dim"]

    def entry(i, j):
        linear = [_number(M[i][j]) for M in A[1:]]
        # PSD B already contains the combined off-diagonal contributions.
        quadratic = {(t["i"], t["j"]): _number(t["B"][i][j])
                     for t in f.get("X_terms", [])}
        return _polynomial(linear, quadratic, _number(A[0][i][j]))

    return [[entry(i, j) for j in range(n)] for i in range(n)]


def _expanded_objective(obj, lifted, K):
    """Expand matrix-based objectives, including nonsymmetric quadratic Q."""
    kind = obj["type"]
    quadratic = {}
    if kind == "least_squares":
        A = [list(map(_number, row)) for row in obj["A"]]
        b = list(map(_number, obj["b"]))
        constant = sum(v*v for v in b)
        linear = [2*sum(row[i]*v for row, v in zip(A, b)) for i in range(K)]
        for i in range(K):
            for j in range(i, K):
                quadratic[i+1, j+1] = (1 if i == j else 2)*sum(row[i]*row[j] for row in A)
    else:
        linear = list(map(_number, obj["c"]))
        constant = _number(obj["constant"])
        if kind == "quadratic":
            Q = obj["Q"]
            for i in range(K):
                for j in range(i, K):
                    quadratic[i+1, j+1] = _number(Q[i][j]) + (_number(Q[j][i]) if i != j else 0)
    return _polynomial(linear, quadratic, constant, lifted, quadratic_first=True)


def _math_array(rows):
    if len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0]
    return r"\begin{bmatrix}" + r"\\".join(" & ".join(row) for row in rows) + r"\end{bmatrix}"


def _expanded_definition(c, lhs, blocks):
    """Use entrywise definitions for matrices too large to fit a display."""
    a = c["affine"]
    is_psd = c["cone"]["type"] == "positive_semidefinite"
    if is_psd:
        rows = _expanded_psd(c)
    else:
        leaves = [a[k] for k in blocks] if blocks else [a]
        rows = [[s] for leaf in leaves for s in _expanded_rows(leaf)]
    if (len(rows) <= 14 and len(rows[0]) <= 10
            and max(sum(map(len, row)) for row in rows) <= 100):
        return [lhs + " &= " + _math_array(rows)]
    lines = []
    if is_psd:
        lines.append(lhs + r" &= " + lhs + r"^{\top}")
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row, 1):
            if is_psd and j < i:
                continue
            idx = f"{i},{j}" if is_psd else str(i)
            lines.append(r"\left[" + lhs + r"\right]_{" + idx + "} &= " + value)
    return lines


def affine_terms(m, index, component, notation):
    if notation.style == "numeric-expanded":
        return [_math_array([[v] for v in _expanded_rows(m)])]
    d = m["output_dim"]
    terms = []
    def coef(data, key, name, renderer, term=None, bold=True):
        return notation.coefficient(
            data, key, default_symbol(name, index, component, term, bold), renderer
        )

    if any(v != 0 for row in m["A"] for v in row):
        terms.append(coef(m, "A", "A", matrix) + x)
    for r, term in enumerate(m.get("X_terms", []), 1):
        if (any(v != 0 for row in term["pre"] for v in row)
                and any(v != 0 for row in term["post"] for v in row)):
            terms.append(coef(term, "pre", "P", matrix, r) + X
                         + coef(term, "post", "R", matrix, r))
    if any(v != 0 for v in m["b"]):
        terms.append(coef(m, "b", "b", scalar_or_vector, bold=(d > 1)))
    return terms or ["0" if d == 1 else vector([0]*d)]


def affine(m, index=1, component=None, display_mode="numeric", *, notation=None):
    """Return one affine expression; old affine(m) usage remains valid."""
    context = notation if notation is not None else Notation(display_mode)
    return " + ".join(affine_terms(m, index, component, context))


def cone_name(c):
    t, d = c["cone"], c["affine"]["output_dim"]
    kind = t["type"]
    if kind == "nonnegative":
        return r"\mathbb{R}_+" if d == 1 else rf"\mathbb{{R}}_+^{{{d}}}"
    if kind == "second_order":
        return rf"\mathcal{{Q}}^{{{d}}}"
    if kind == "power":
        weights = ",".join(num(a) for a in t["weights"])
        return rf"\mathcal{{P}}^{{{d}}}_{{({weights})}}"
    if kind == "exponential":
        return r"\mathcal{K}_{\exp}"
    if kind == "positive_semidefinite":
        return rf'\mathbb{{S}}_+^{{{t["matrix_dim"]}}}'
    raise ValueError(f"Unsupported cone {kind}")


def objective_latex(obj, lifted, K, display_mode="numeric", *, notation=None):
    # Objective is already checked by the document validator in render().
    ctx = notation if notation is not None else Notation(display_mode)
    if obj["sense"] not in ("max", "min"):
        raise ValueError("Unknown objective sense")
    if ctx.style == "numeric-expanded" and obj["type"] in ("affine", "quadratic", "least_squares"):
        return _expanded_objective(obj, lifted, K)
    if obj["type"] in ("affine", "quadratic"):
        if len(obj["c"]) != K:
            raise ValueError("Objective dimension mismatch")
        if ctx.display_mode == "numeric" or (
                ctx.display_mode == "mixed" and "c" not in obj.get("latex", {})):
            c = matrix([obj["c"]])
        else:
            c = ctx.coefficient(obj, "c", r"\boldsymbol{c}",
                    vector) + r"^\top"
        constant = ctx.coefficient(obj, "constant", r"c_0", num)
        linear = c + x + " + " + constant
        if obj["type"] == "quadratic":
            Q = ctx.coefficient(obj, "Q", r"\boldsymbol{Q}", matrix)
            Z = X if lifted else x + x + r"^\top"
            return r"\operatorname{tr}\!\left(" + Q + Z + r"\right) + " + linear
        return linear
    if obj["type"] == "expression":
        from src.helpers.objective_functions import (
            expression_for_formulation,
            expression_latex,
        )

        return expression_latex(expression_for_formulation(obj, K, lifted=lifted).expression)
    if obj["type"] == "least_squares":
        A, b = obj["A"], obj["b"]
        if not A or len(A) != len(b) or any(len(row) != K for row in A):
            raise ValueError("Least-squares dimensions mismatch")
        M = ctx.coefficient(obj, "A", r"\boldsymbol{A}", matrix)
        B = ctx.coefficient(obj, "b", r"\boldsymbol{b}", vector)
        Z = X if lifted else x + x + r"^\top"
        return (r"\operatorname{tr}\!\left(" + M + r"^\top " + M + Z
                + r"\right) + 2" + B + r"^\top " + M + x + " + "
                + B + r"^\top " + B)
    raise ValueError("Unsupported objective type: " + obj["type"])


def constraint_definition(c, i, lifted, display_mode="numeric", *, notation=None):
    ctx = notation if notation is not None else Notation(display_mode)
    a, t = c["affine"], c["cone"]["type"]
    name = ("g" if lifted else "f") + "_{" + str(i) + "}"
    args = "(" + x + ("," + X if lifted else "") + ")"
    blocks = {"second_order": ("t", "u"), "power": ("v", "w"),
              "exponential": ("a", "b", "c")}.get(t)
    lines = []

    def add_equation(lhs, m, component=None):
        terms = affine_terms(m, i, component, ctx)
        if len(terms) <= 3:
            lines.append(lhs + " &= " + " + ".join(terms))
        else:
            # One term per continuation line for long lifted maps.
            lines.append(lhs + " &= " + terms[0])
            lines.extend(r"&\quad {}+ " + part for part in terms[1:])

    if ctx.style == "numeric-expanded":
        lines.extend(_expanded_definition(c, name + args, blocks))
    elif ctx.style == "symbolic-shorthand":
        pass  # Only the cone line below is needed.
    elif blocks:
        names = [rf"{k}_{{{i}}}{args}" for k in blocks]
        lines.append(name + args + r" &= \begin{pmatrix}"
                     + r"\\".join(names) + r"\end{pmatrix}")
        for key, block_name in zip(blocks, names):
            add_equation(block_name, a[key], key)
    elif t == "positive_semidefinite":
        pencil = as_pencil(c["cone"], a)
        terms = []
        for k, M in enumerate(pencil["A"]):
            key = f"A{k}"
            data = {key: M, "latex": pencil.get("latex", {})}
            mat = ctx.coefficient(data, key, default_symbol("A", i, k), matrix)
            terms.append(mat + (rf"\,x_{{{k}}}" if k else ""))
        for term in pencil.get("X_terms", []):
            j, k = term["i"], term["j"]
            mat = ctx.coefficient(term, "B", default_symbol("B", i, j, k), matrix)
            terms.append(mat + rf"\,X_{{{j},{k}}}")
        width = 3 if ctx.display_mode == "symbolic" else 1
        lines.append(name + args + " &= " + " + ".join(terms[:width]))
        for pos in range(width, len(terms), width):
            lines.append(r"&\quad {}+ " + " + ".join(terms[pos:pos+width]))
    else:
        add_equation(name + args, a)
    if ctx.style != "numeric-expanded":
        lines.append(r"\mathcal{K}_{" + str(i) + "} &= " + cone_name(c))
    return "\\begin{align*}\n" + (" " + r"\\" + "\n").join(lines) + "\n\\end{align*}\n"


def render(problem, original=None, include_original=True, sdp=True,
           display_mode="numeric", define_symbols=False):
    """Return LaTeX fragment, retaining original positional arguments/defaults."""
    validate_document(problem)
    ctx = Notation(display_mode)
    lifted = problem["format"] == "lifted-affine-conic-constraints"
    K = problem["K"]
    constraints = list(problem["constraints"])
    obj = problem.get("objective")
    if original is not None:
        if not lifted:
            raise ValueError("Original companion is only for lifted documents")
        validate_problem(original)
        if original["K"] != K:
            raise ValueError("Original and lifted K differ")
        if obj is None:
            obj = original["objective"]
        if include_original:
            constraints = list(original["constraints"]) + constraints
    if obj is None:
        raise ValueError("Missing objective; supply --original or an objective in the input JSON")
    index, sub, fn = ("J", "j", "g") if lifted else ("I", "i", "f")
    args = x + (", " + X if lifted else "")
    sense = r"\sup" if obj["sense"] == "max" else r"\inf"
    lines = [r"\begingroup", r"\allowdisplaybreaks[1]",
             r"\begin{equation}", r"\begin{array}{rll}",
             r"\displaystyle " + sense + "_{" + args + "} & \\quad "
             + objective_latex(obj, lifted, K, notation=ctx) + r" & \\",
             r"\text{s.t.} & \quad " + fn + "_" + sub + "(" + args
             + r")\in\mathcal{K}_" + sub + r" & \forall " + sub
             + r"\in[" + index + "]" + (r", \\" if lifted and sdp else ".")]
    if lifted and sdp:
        lines.append(r"& \quad " + X + "-" + x + x + r"^\top\succeq 0 &")
    # lines += [r"\end{array}",
    #           r"\label{eq:methodology.primal(" + ("rpt-sdp-x" if lifted else "rc") + ")}",
    #           r"\end{equation}", rf"Here ${index}={len(constraints)}$, ${x}\in\mathbb{{R}}^{{{K}}}$"
    #           + (rf" and ${X}\in\mathbb{{S}}^{{{K}}}$." if lifted else "."), ""]
    lines += [r"\end{array}",
        r"\label{eq:methodology.primal(" + ("rpt-sdp-x" if lifted else "rc") + ")}",
        r"\end{equation}", rf"Here ${x}\in\mathbb{{R}}^{{{K}}}$" + (rf", ${X}\in\mathbb{{S}}^{{{K}}}$" if lifted else "")
        + rf" and ${index}={len(constraints)}$. The cones follow the same notation convention as in the paper and RPT Table.", ""]
    if lifted and obj["type"] == "expression":
        from src.helpers.objective_functions import expression_for_formulation

        result = expression_for_formulation(obj, K, lifted=True)
        if result.status == "unchanged_nonlinear":
            lines.append("The general objective is retained as a function of $"
                         + x + "$; no automatic nonlinear objective lift was applied.")
        if not result.affine:
            lines.append("The displayed lifted objective is nonlinear; conic representability "
                         "and convexity have not been established.")
    # kinds = {c["cone"]["type"] for c in constraints}
    # if "power" in kinds:
    #     lines.append(r"For $\alpha\in\mathbb{R}_{++}^m$ with $\sum_i\alpha_i=1$, the notation $\mathcal{P}^d_\alpha$ denotes $\{(v,w)\in\mathbb{R}_+^m\times\mathbb{R}^{d-m}:\prod_i v_i^{\alpha_i}\geq\|w\|_2\}$.")
    # if "exponential" in kinds:
    #     lines.append(r"The exponential cone uses the convention $\mathcal{K}_{\exp}=\operatorname{cl}\{(a,b,c):b>0,\ a\geq b\exp(c/b)\}$.")
    def comment(i, c):
        return "% Constraint " + str(i) + ": " + c["id"].replace("\n", " ").replace("\r", " ")

    if ctx.style != "symbolic-shorthand":
        for i, c in enumerate(constraints, 1):
            lines.append(comment(i, c))
            lines.append(constraint_definition(c, i, lifted, notation=ctx))
    if ctx.style in ("numeric-expanded", "symbolic-shorthand") and constraints:
        # Keep a compact cone list separate from expanded map definitions.
        if ctx.style == "numeric-expanded":
            lines.append(r"\paragraph{Cones}")
        lines.append(r"\begin{align*}")
        for i, c in enumerate(constraints, 1):
            if ctx.style == "symbolic-shorthand":
                lines.append(comment(i, c))
            suffix = r" \\" if i < len(constraints) else ""
            lines.append(rf"\mathcal{{K}}_{{{i}}} &= " + cone_name(c) + suffix)
        lines.append(r"\end{align*}")
    if define_symbols:
        lines.append(ctx.appendix())
    lines.append(r"\endgroup")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("--original", type=Path, help="Original problem for objective and constraints")
    p.add_argument("--rpt-only", action="store_true", help="Do not append original constraints")
    p.add_argument("--no-sdp", action="store_true", help="Omit X-xx^T PSD condition")
    p.add_argument("--standalone", action="store_true", help="Wrap in a compilable LaTeX document")
    p.add_argument("--display", type=normalize_mode, choices=MODES, default="numeric-matrix",
                   help="Use numeric-matrix (default), numeric-expanded, symbolic-full, symbolic-shorthand or mixed. Legacy numeric and symbolic are accepted.")
    p.add_argument("--define-symbols", action="store_true",
                   help="Append numerical definitions of displayed symbols")
    a = p.parse_args()
    try:
        problem = load_problem(a.input)
        result = render(problem,
                        load_problem(a.original) if a.original else None,
                        not a.rpt_only, not a.no_sdp, a.display, a.define_symbols)
        if a.standalone:
            result = "\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n" + result + "\\end{document}\n"
        lifted = problem["format"] == "lifted-affine-conic-constraints"
        folder = TEX_DIR / ("lifted" if lifted else "original")
        output = folder / a.input.with_suffix(".tex").name
        if output.resolve() in (a.input.resolve(), a.original.resolve() if a.original else None):
            p.error("Output must not overwrite input")
        folder.mkdir(parents=True, exist_ok=True)
        output.write_text(result, encoding="utf-8")
        print(output)
    except (ValidationError, ValueError, OSError) as exc:
        p.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
