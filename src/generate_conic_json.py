"""Generate a compact, full-dimensional affine-conic problem using NumPy.

    python -m src.generate_conic_json 5 10
    python -m src.generate_conic_json 5 10 --counts 2 3 1 4 0 --seed 42

Files go to jsons/original unless --output-dir is supplied.

Counts are numbers of cone blocks in linear, quadratic, power, exponential,
semidefinite order. A nonnegative block may hold several scalar inequalities
when necessary. Only exponential cones have fixed output dimension. If all
I blocks are exponential, K must be less than 3I. Otherwise the stacked map
either has a kernel or is onto, and a nonempty preimage is unbounded.

All instances contain the origin strictly. The version 2 schema requires an
objective, so the example's maximization sense is used with A=I and b=0.
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import JSON_DIR
from src.checks.check_boundedness import check_boundedness
from src.checks.check_full_dimensionality import check_full_dimensionality
from src.checks.validate_conic_json import validate_problem

DEFAULT_OUTPUT_DIR = JSON_DIR / "original"


def _choose_counts(K, I, counts, rng):
    if type(K) is not int or K < 1 or type(I) is not int or I < 1:
        raise ValueError("K and I must be positive integers")
    if counts is None:
        # Assign each block independently, conditioning on a possible split.
        while True:
            counts = rng.multinomial(I, [0.2] * 5).tolist()
            if counts[3] < I or K < 3 * I:
                return counts
    if len(counts) != 5 or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Provide five nonnegative integer cone counts")
    if sum(counts) != I:
        raise ValueError(f"Cone counts must sum to I={I}")
    if counts[3] == I and K >= 3 * I:
        raise ValueError("Exponential-only problems require K < 3*I for boundedness")
    return counts


def _constraints(K, counts, rng):
    linear, quadratic, power, exponential, psd = counts
    # One row relation enforces boundedness. Reserve at least K+1 output
    # coordinates, expanding norm or matrix blocks before linear blocks.
    flexible = quadratic + power + psd
    needed = K + 1 - 3 * exponential
    linear_rows = max(linear, needed) if linear and not flexible else linear
    d = max(3, math.ceil((needed - linear_rows) / max(1, flexible)))
    n = math.ceil((math.sqrt(8 * d + 1) - 1) / 2)  # n(n+1)/2 >= d

    # Cyclic differences sum to zero exactly. Assign these rows to the
    # coordinates of the positive functionals in check_boundedness.py.
    size = linear_rows + quadratic + 2 * power + 3 * exponential + n * psd
    raw = rng.integers(-10, 11, size=(size, K))
    balanced = iter(raw - np.roll(raw, 1, axis=0))

    def leaf(A, b):
        return {"output_dim": len(b), "A": np.asarray(A).tolist(), "b": np.asarray(b).tolist()}

    def positive(m):
        return leaf([next(balanced) for _ in range(m)], rng.integers(4, 13, size=m))

    def norm_block(m):
        return leaf(rng.integers(-10, 11, size=(m, K)), rng.uniform(-1, 1, size=m))

    def blocks(**parts):
        return {"output_dim": sum(v["output_dim"] for v in parts.values()), **parts}

    constraints = []

    def add(kind, affine, **options):
        constraints.append({"id": f"{kind}_{len(constraints) + 1}",
                            "cone": {"type": kind, **options}, "affine": affine})

    for i in range(linear):
        rows = linear_rows // linear + int(i < linear_rows % linear)
        add("nonnegative", positive(rows))

    for _ in range(quadratic):
        u = norm_block(d - 1)
        t = leaf([next(balanced)], [math.sqrt(d - 1) * rng.uniform(4, 12)])
        add("second_order", blocks(t=t, u=u))

    for _ in range(power):
        m = d - 2
        alpha = int(rng.integers(2, 15)) / 16
        v = leaf([next(balanced), next(balanced)], math.sqrt(m) * rng.uniform(4, 12, size=2))
        add("power", blocks(v=v, w=norm_block(m)), weights=[alpha, 1 - alpha], norm_dim=m)

    for _ in range(exponential):
        # The functional a+b-c has a minus sign on the third row.
        b = int(rng.integers(3, 9))
        add("exponential", blocks(
            a=leaf([next(balanced)], [b + int(rng.integers(2, 8))]),
            b=leaf([next(balanced)], [b]),
            c=leaf([-next(balanced)], [int(rng.integers(-3, 2))])))

    for _ in range(psd):
        upper = np.triu(rng.integers(-6, 7, size=(K + 1, n, n)), 1)
        A = upper + upper.transpose(0, 2, 1)
        # Strict diagonal dominance with positive diagonal makes A[0] PD.
        np.fill_diagonal(A[0], np.abs(A[0]).sum(axis=1) + rng.integers(4, 13, size=n))
        for i in range(n):
            A[1:, i, i] = next(balanced)
        add("positive_semidefinite", {"output_dim": n * (n + 1) // 2, "A": A.tolist()},
            matrix_dim=n)
    return constraints


def generate_problem(K, I, counts=None, *, seed=None):
    """Return a validated, bounded, full-dimensional v2 document, without writing it."""
    rng = np.random.default_rng(seed)
    counts = _choose_counts(K, I, counts, rng)
    split = "".join(f"{letter}{count}" for letter, count in zip("lqpes", counts))
    problem = {
        "format": "affine-conic-problem", "version": 2,
        "name": f"K{K}I{I}_{split}", "K": K,
        "objective": {"type": "least_squares", "sense": "max",
                      "A": np.eye(K, dtype=int).tolist(), "b": [0] * K},
    }
    # A random integer draw can be rank deficient. Keep the requested split
    # fixed across retries and accept only affirmative certificates.
    for _ in range(20):
        problem["constraints"] = _constraints(K, counts, rng)
        validate_problem(problem)
        if check_full_dimensionality(problem)["status"] != "FULL_DIMENSIONAL":
            continue
        if check_boundedness(problem, certificate_only=True)["status"] == "BOUNDED":
            return problem
    raise RuntimeError("Could not certify full dimensionality and boundedness in 20 draws")


def generate_file(K, I, counts=None, *, seed=None, output_dir=DEFAULT_OUTPUT_DIR):
    """Save only a checked problem. Never overwrite another run in the same second."""
    problem = generate_problem(K, I, counts, seed=seed)
    data = json.dumps(problem, indent=2, allow_nan=False) + "\n"
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{problem['name']}_{datetime.now():%Y%m%d%H%M%S}"
    index = 0
    while True:
        suffix = f"_{index}" if index else ""
        path = directory / f"{stem}{suffix}.json"
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(data)
            return path
        except FileExistsError:
            index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("K", type=int, help="number of variables")
    parser.add_argument("I", type=int, help="number of cone constraints")
    parser.add_argument("--counts", type=int, nargs=5, metavar=("L", "Q", "P", "E", "S"),
                        help="cone counts in the order shown above (default: random)")
    parser.add_argument("--seed", type=int, help="nonnegative seed for repeatable generation")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        path = generate_file(args.K, args.I, args.counts, seed=args.seed, output_dir=args.output_dir)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"VALID, BOUNDED, FULL_DIMENSIONAL: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
