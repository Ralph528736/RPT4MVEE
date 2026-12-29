"""Certify full dimensionality of a version 2 conic problem by strict feasibility.

    python check_full_dimensionality.py problem.json
    python check_full_dimensionality.py problem.json --point 1 0 -2

The default witness is the origin. If every affine image is in the interior
of its cone, continuity and finiteness give a common open ball around the
witness. Failure is inconclusive, even for a feasible witness, since an
affine map can lie entirely in a cone face.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from validate_conic_json import as_pencil, load_problem, validate_problem


def _strictly_inside(constraint, x, tol):
    cone, f = constraint["cone"], constraint["affine"]
    kind = cone["type"]

    def value(block):
        y = np.asarray(block["A"], dtype=float) @ x + block["b"]
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite affine image")
        return y

    if kind == "nonnegative":
        return np.min(value(f)) > tol
    if kind == "second_order":
        return value(f["t"])[0] > np.linalg.norm(value(f["u"])) + tol
    if kind == "power":
        v, w = value(f["v"]), value(f["w"])
        if np.min(v) <= tol:
            return False
        # Compare in log space to avoid products of fractional powers.
        return np.dot(cone["weights"], np.log(v)) > np.log(np.linalg.norm(w) + tol)
    if kind == "exponential":
        a, b, c = (value(f[key])[0] for key in ("a", "b", "c"))
        # The repository uses a >= b exp(c/b), in MOSEK order.
        return a > tol and b > tol and np.log(a) - np.log(b) > c / b + tol
    if kind == "positive_semidefinite":
        A = np.asarray(as_pencil(cone, f)["A"], dtype=float)
        M = A[0] + np.tensordot(x, A[1:], axes=1)
        return np.isfinite(M).all() and np.linalg.eigvalsh(M)[0] > tol
    raise ValueError(f"Unknown cone {kind}")


def check_full_dimensionality(problem, point=None, *, tol=1e-9):
    """Return FULL_DIMENSIONAL with a witness, or UNKNOWN, to numerical tolerance."""
    validate_problem(problem)
    K = problem["K"]
    x = np.zeros(K) if point is None else np.asarray(point, dtype=float)
    if x.shape != (K,) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite point of dimension {K}")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    failed = [c["id"] for c in problem["constraints"] if not _strictly_inside(c, x, tol)]
    if failed:
        return {"status": "UNKNOWN", "not_strict_at_point": failed}
    return {"status": "FULL_DIMENSIONAL", "interior_point": x.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--point", type=float, nargs="+")
    args = parser.parse_args()
    try:
        result = check_full_dimensionality(load_problem(args.input), args.point)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "FULL_DIMENSIONAL" else 4


if __name__ == "__main__":
    raise SystemExit(main())
