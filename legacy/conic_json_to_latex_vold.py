"""Render original or lifted conic JSON into LaTeX.

Requires validate_conic_json_v2.py from this release. No external Python
packages for matrix-based objectives; expression objectives require SymPy.
The numerical arrays are never modified. The optional latex
metadata is trusted raw LaTeX math, not executable Python or symbolic algebra.

python conic_json_to_latex_v2.py conic_x_problem_notation_v2.json output_numeric_v2.tex --display numeric
python conic_json_to_latex_v2.py conic_x_problem_notation_v2.json output_symbolic_v2.tex --display symbolic
"""
import argparse
import math
from pathlib import Path
from validate_conic_json_v2 import (
    ValidationError, load_problem, validate_document, validate_problem,
)

MODES = ("numeric", "symbolic", "mixed")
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
        if display_mode not in MODES:
            raise ValueError(f"Unknown display mode: {display_mode!r}")
        self.display_mode = display_mode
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


def affine_terms(m, index, component, notation):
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
        from objective_functions import expression_for_formulation, expression_latex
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

    if blocks:
        names = [rf"{k}_{{{i}}}{args}" for k in blocks]
        lines.append(name + args + r" &= \begin{pmatrix}"
                     + r"\\".join(names) + r"\end{pmatrix}")
        for key, block_name in zip(blocks, names):
            add_equation(block_name, a[key], key)
    elif t == "positive_semidefinite":
        n = c["cone"]["matrix_dim"]
        lines.append(name + args + rf" &= \operatorname{{smat}}_{{{n}}}\!\left(h_{{{i}}}{args}\right)")
        add_equation(rf"h_{{{i}}}{args}", a)
    else:
        add_equation(name + args, a)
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
    lines += [r"\end{array}",
              r"\label{eq:methodology.primal(" + ("rpt-sdp-x" if lifted else "rc") + ")}",
              r"\end{equation}", rf"Here ${index}={len(constraints)}$, ${x}\in\mathbb{{R}}^{{{K}}}$"
              + (rf" and ${X}\in\mathbb{{S}}^{{{K}}}$." if lifted else "."), ""]
    if lifted and obj["type"] == "expression":
        from objective_functions import expression_for_formulation
        result = expression_for_formulation(obj, K, lifted=True)
        if result.status == "unchanged_nonlinear":
            lines.append("The general objective is retained as a function of $"
                         + x + "$; no automatic nonlinear objective lift was applied.")
        if not result.affine:
            lines.append("The displayed lifted objective is nonlinear; conic representability "
                         "and convexity have not been established.")
    kinds = {c["cone"]["type"] for c in constraints}
    if "positive_semidefinite" in kinds:
        lines.append(r"The operator $\operatorname{smat}_n$ fills the upper triangle of a symmetric matrix column by column and reflects it into the lower triangle.")
    if "power" in kinds:
        lines.append(r"For $\alpha\in\mathbb{R}_{++}^m$ with $\sum_i\alpha_i=1$, the notation $\mathcal{P}^d_\alpha$ denotes $\{(v,w)\in\mathbb{R}_+^m\times\mathbb{R}^{d-m}:\prod_i v_i^{\alpha_i}\geq\|w\|_2\}$.")
    if "exponential" in kinds:
        lines.append(r"The exponential cone uses the convention $\mathcal{K}_{\exp}=\operatorname{cl}\{(a,b,c):b>0,\ a\geq b\exp(c/b)\}$.")
    for i, c in enumerate(constraints, 1):
        lines.append("% Constraint " + str(i) + ": " + c["id"].replace("\n", " ").replace("\r", " "))
        lines.append(constraint_definition(c, i, lifted, notation=ctx))
    if define_symbols:
        lines.append(ctx.appendix())
    lines.append(r"\endgroup")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--original", type=Path, help="Original problem for objective and constraints")
    p.add_argument("--rpt-only", action="store_true", help="Do not append original constraints")
    p.add_argument("--no-sdp", action="store_true", help="Omit X-xx^T PSD condition")
    p.add_argument("--standalone", action="store_true", help="Wrap in a compilable LaTeX document")
    p.add_argument("--display", choices=MODES, default="numeric",
                   help="numeric coefficients, automatic symbolic names, or explicit names only")
    p.add_argument("--define-symbols", action="store_true",
                   help="Append numerical definitions of displayed symbols")
    a = p.parse_args()
    if a.output.resolve() in (a.input.resolve(), a.original.resolve() if a.original else None):
        p.error("Output must not overwrite input")
    try:
        result = render(load_problem(a.input),
                        load_problem(a.original) if a.original else None,
                        not a.rpt_only, not a.no_sdp, a.display, a.define_symbols)
        if a.standalone:
            result = "\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n" + result + "\\end{document}\n"
        a.output.write_text(result, encoding="utf-8")
    except (ValidationError, ValueError, OSError) as exc:
        p.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
