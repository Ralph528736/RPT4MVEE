"""Check feasible-set boundedness with a direct certificate or MOSEK Fusion.

Run from the repository root with PowerShell.

    $original = "jsons/original/conic_x_notation.json"
    $lifted = "jsons/lifted/conic_xX_notation.json"
    python -m src.checks.check_boundedness $original
    python -m src.checks.check_boundedness $lifted --original $original --sdp

The original objective is never optimized. Generated problems can be checked
with NumPy alone. Other inputs may require MOSEK and a license. Expression
objectives require SymPy for validation.

For a nonempty closed convex set C = {z : L_i z+b_i in K_i}, C is
unbounded iff there is a nonzero d with L_i d in K_i for every i.
Scale d to infinity norm 1. Some coordinate must then equal +1 or -1.
We solve one feasibility problem and at most 2*dim(z) normalized tests.
All classifications depend on numerical solver tolerances.

Lifted JSON alone tests exactly its listed constraints, on (x,X) jointly.
Use --original to add the original constraints, and --sdp to impose
[[1,x^T],[x,X]] >= 0 in the PSD sense, as in the LaTeX relaxation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.checks.check_full_dimensionality import check_full_dimensionality
from src.checks.validate_conic_json import (
    as_pencil,
    load_problem,
    validate_document,
    validate_problem,
)


def _balanced_injective_map(problem):
    """Sufficient recession test for the generator's integer coefficient maps.

    On each cone, the following linear functional is nonnegative and vanishes
    only at zero: sum of coordinates, t, sum(v), a+b-c, or trace, respectively.
    For the exponential cone use a-b-c >= 0 and b >= 0. Equality in a+b-c
    forces b=0, where the closed cone requires a>=0 and c<=0.

    If the sum of these functionals on the linear parts is identically zero,
    a recession direction must annihilate every map. Full column rank then
    forces that direction to be zero. Never round a near-zero sum to zero.
    """
    rows = []
    total = [0] * problem["K"]
    for constraint in problem["constraints"]:
        cone, f = constraint["cone"], constraint["affine"]
        kind = cone["type"]
        if kind == "positive_semidefinite":
            matrices = as_pencil(cone, f)["A"][1:]
            n = cone["matrix_dim"]
            terms = [([M[i][j] for M in matrices], int(i == j))
                     for i in range(n) for j in range(i, n)]
        elif kind == "nonnegative":
            terms = [(row, 1) for row in f["A"]]
        else:
            weights = {"second_order": {"t": 1, "u": 0},
                       "power": {"v": 1, "w": 0},
                       "exponential": {"a": 1, "b": 1, "c": -1}}[kind]
            terms = [(row, weight) for key, weight in weights.items() for row in f[key]["A"]]
        for row, weight in terms:
            if not all(type(v) is int for v in row):
                return False
            rows.append(row)
            if weight:
                total = [s + weight * v for s, v in zip(total, row)]
    if any(total) or len(rows) <= problem["K"]:
        return False

    # Full rank modulo a prime proves full real rank for an integer matrix.
    # A failed pivot merely leaves the certificate inconclusive.
    prime = 65537
    A = np.array([[v % prime for v in row] for row in rows], dtype=np.int64)
    for j in range(problem["K"]):
        pivots = np.flatnonzero(A[j:, j])
        if not len(pivots):
            return False
        i = j + pivots[0]
        A[[j, i]] = A[[i, j]]
        pivot = A[j, j:] * pow(int(A[j, j]), -1, prime) % prime
        A[j+1:, j:] = (A[j+1:, j:] - A[j+1:, j:j+1] * pivot) % prime
    return True


class FeasibleSet:
    """Compile the input into affine maps on z=(x, upper triangle of X)."""

    def __init__(self, problem, original=None, sdp=False):
        validate_document(problem)
        self.K = problem["K"]
        self.lifted = problem["format"] == "lifted-affine-conic-constraints"
        if not self.lifted and (original is not None or sdp):
            raise ValueError("--original and --sdp apply only to lifted input")
        self.sdp = sdp
        self.constraints = list(problem["constraints"])
        if original is not None:
            validate_problem(original)
            if original["K"] != self.K:
                raise ValueError("Original and lifted K differ")
            self.constraints = list(original["constraints"]) + self.constraints
        self.pairs = ([(i,j) for i in range(self.K) for j in range(i,self.K)]
                      if self.lifted else [])
        self.index = {pair:self.K+k for k,pair in enumerate(self.pairs)}
        self.n = self.K + len(self.pairs)

    def decode(self, z):
        result = {"x": [float(v) for v in z[:self.K]]}
        if self.lifted:
            X = np.zeros((self.K,self.K))
            for (i,j), pos in self.index.items():
                X[i,j] = X[j,i] = z[pos]
            result["X"] = X.tolist()
        return result

    def vector_map(self, leaf):
        L = np.zeros((leaf["output_dim"], self.n))
        L[:, :self.K] = leaf["A"]
        for term in leaf.get("X_terms", []):
            P = np.asarray(term["pre"], dtype=float)
            R = np.asarray(term["post"], dtype=float)[:,0]
            for (i,j), pos in self.index.items():
                L[:,pos] += P[:,i]*R[j]
                if i != j:
                    L[:,pos] += P[:,j]*R[i]
        return L, np.asarray(leaf["b"], dtype=float)

    def matrix_map(self, c):
        pencil = as_pencil(c["cone"], c["affine"])
        n = c["cone"]["matrix_dim"]
        A = np.asarray(pencil["A"], dtype=float)
        L = np.zeros((n,n,self.n))
        L[:,:,:self.K] = A[1:].transpose(1,2,0)
        for t in pencil.get("X_terms", []):
            L[:,:,self.index[t["i"]-1,t["j"]-1]] = t["B"]
        return L.reshape(n*n,self.n), A[0].reshape(-1)

    def schur_map(self):
        n = self.K+1
        L = np.zeros((n,n,self.n))
        for i in range(self.K):
            L[0,i+1,i] = L[i+1,0,i] = 1
        for (i,j), pos in self.index.items():
            L[i+1,j+1,pos] = L[j+1,i+1,pos] = 1
        b = np.zeros(n*n)
        b[0] = 1
        return L.reshape(n*n,self.n), b

    def build(self, model, recession=False):
        from mosek.fusion import Domain, Expr, Matrix, ObjectiveSense

        domain = Domain.inRange(-1.,1.) if recession else Domain.unbounded()
        z = model.variable("d" if recession else "z", self.n, domain)

        def affine(pair):
            L,b = pair
            if not np.isfinite(L).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite coefficient during model assembly")
            expr = Expr.mul(Matrix.dense(L), z)
            return expr if recession else Expr.add(expr,b)

        def psd(pair, n):
            model.constraint(Expr.reshape(affine(pair),n,n), Domain.inPSDCone(n))

        for c in self.constraints:
            cone, a = c["cone"], c["affine"]
            kind = cone["type"]
            if kind == "positive_semidefinite":
                psd(self.matrix_map(c), cone["matrix_dim"])
                continue
            if kind == "nonnegative":
                model.constraint(affine(self.vector_map(a)), Domain.greaterThan(0.))
                continue
            keys = {"second_order":("t","u"), "power":("v","w"),
                    "exponential":("a","b","c")}[kind]
            blocks = [self.vector_map(a[key]) for key in keys]
            F = affine((np.vstack([L for L,b in blocks]),
                        np.concatenate([b for L,b in blocks])))
            if kind == "second_order":
                model.constraint(F, Domain.inQCone())
            elif kind == "power":
                weights = [float(v) for v in cone["weights"]]
                # With a single weight v >= ||w|| is exactly an SOC.
                model.constraint(F, Domain.inQCone() if len(weights)==1
                                 else Domain.inPPowerCone(weights))
            else:
                # Fusion primal exponential order: a >= b exp(c/b).
                model.constraint(F, Domain.inPExpCone())
        if self.sdp:
            psd(self.schur_map(), self.K+1)
        model.objective(ObjectiveSense.Minimize, Expr.constTerm(0.0))
        selector = None
        if recession:
            selector = model.parameter("signed_coordinate", self.n)
            model.constraint(Expr.dot(selector,z), Domain.equalsTo(1.0))
        return z, selector


def solve_feasibility(model, z):
    """Treat ambiguous or missing certificates conservatively."""
    from mosek.fusion import ProblemStatus, SolutionStatus

    model.solve()
    ps = model.getProblemStatus()
    primal = model.getPrimalSolutionStatus()
    dual = model.getDualSolutionStatus()
    detail = f"{ps}, primal={primal}, dual={dual}"
    if ps == ProblemStatus.PrimalInfeasible and dual == SolutionStatus.Certificate:
        return "infeasible", None, detail
    if primal == SolutionStatus.Optimal:
        point = np.asarray(z.level(), dtype=float)
        if np.isfinite(point).all():
            return "feasible", point, detail
    return "unknown", None, detail


def check_boundedness(problem, original=None, *, sdp=False, verbose=False,
                      certificate_only=False):
    """Return a JSON-compatible dict. Errors such as missing licenses propagate."""
    region = FeasibleSet(problem, original, sdp)
    report = {"variables": "(x,X)" if region.lifted else "x",
              "dimension":region.n, "constraints":len(region.constraints),
              "sdp_link":bool(sdp), "direction_tests":0}
    if not region.lifted and _balanced_injective_map(problem):
        interior = check_full_dimensionality(problem)
        if interior["status"] == "FULL_DIMENSIONAL":
            return dict(report, status="BOUNDED", method="balanced_injective_map",
                        feasible_point={"x": interior["interior_point"]})
    if certificate_only:
        return dict(report, status="UNKNOWN", reason="Direct certificate inconclusive")

    from mosek.fusion import Model

    with Model("feasibility") as model:
        if verbose:
            model.setLogHandler(sys.stderr)
        z,_ = region.build(model)
        status, point, detail = solve_feasibility(model,z)
    if status == "infeasible":
        return dict(report,status="EMPTY",reason=detail)
    if status != "feasible":
        return dict(report,status="UNKNOWN",reason=detail)
    report["feasible_point"] = region.decode(point)
    unresolved = []
    with Model("recession") as model:
        if verbose:
            model.setLogHandler(sys.stderr)
        d,selector = region.build(model,recession=True)
        for k in range(region.n):
            for sign in (1,-1):
                e = np.zeros(region.n)
                e[k] = sign
                selector.setValue(e)
                report["direction_tests"] += 1
                status, ray, detail = solve_feasibility(model,d)
                if status == "feasible" and abs(ray[k]-sign) <= 1e-6:
                    return dict(report,status="UNBOUNDED",
                                recession_direction=region.decode(ray))
                if status != "infeasible":
                    unresolved.append({"coordinate":k+1,"sign":sign,"detail":detail})
    if unresolved:
        return dict(report,status="UNKNOWN",unresolved=unresolved)
    return dict(report,status="BOUNDED")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input",type=Path)
    parser.add_argument("--original",type=Path,help="Add original constraints for lifted input")
    parser.add_argument("--sdp",action="store_true",help="Include the lifted Schur PSD link")
    parser.add_argument("--verbose",action="store_true",help="Show solver log on stderr")
    args = parser.parse_args()
    try:
        result = check_boundedness(load_problem(args.input),
                                   load_problem(args.original) if args.original else None,
                                   sdp=args.sdp,verbose=args.verbose)
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(result,indent=2,allow_nan=False))
    return {"BOUNDED":0,"UNBOUNDED":1,"EMPTY":3,"UNKNOWN":4}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
