"""Run with python -m unittest -v src.tests.test_generate_conic_json."""

import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import generate_conic_json
from src.checks.check_boundedness import check_boundedness
from src.checks.check_full_dimensionality import check_full_dimensionality
from src.checks.validate_conic_json import (
    load_problem,
    validate_json,
    validate_problem,
)
from src.generate_conic_json import generate_file, generate_problem

KINDS = ("nonnegative", "second_order", "power", "exponential", "positive_semidefinite")


class GeneratorTests(unittest.TestCase):
    def test_file_round_trip(self):
        counts = (2, 3, 1, 4, 0)
        with TemporaryDirectory() as directory:
            path = generate_file(5, 10, counts, seed=42, output_dir=directory)
            self.assertRegex(path.name, r"^K5I10_l2q3p1e4s0_\d{14}\.json$")
            self.assertTrue(validate_json(path))
            problem = load_problem(path)
            actual = Counter(c["cone"]["type"] for c in problem["constraints"])
            self.assertEqual([actual[k] for k in KINDS], list(counts))
            self.assertEqual(problem["objective"], {
                "type": "least_squares", "sense": "max",
                "A": np.eye(5).tolist(), "b": [0] * 5})
            self.assertEqual(check_boundedness(problem)["status"], "BOUNDED")
            self.assertEqual(check_full_dimensionality(problem)["status"], "FULL_DIMENSIONAL")
            other = generate_file(5, 10, counts, seed=43, output_dir=directory)
            self.assertNotEqual(path, other)
            self.assertEqual(problem, load_problem(path))

    def test_random_counts_and_repeatability(self):
        for K, I in ((1, 1), (12, 1), (4, 9), (24, 5)):
            problem = generate_problem(K, I, seed=23)
            self.assertEqual(problem, generate_problem(K, I, seed=23))
            self.assertEqual(len(problem["constraints"]), I)
            self.assertTrue(validate_problem(problem))

    def test_single_family_and_dimension_limits(self):
        for i, kind in enumerate(KINDS):
            for I in (1, 3):
                counts = [0] * 5
                counts[i] = I
                K = 3 * I - 1 if kind == "exponential" else 14
                with self.subTest(kind=kind, I=I):
                    problem = generate_problem(K, I, counts, seed=100)
                    self.assertEqual([c["cone"]["type"] for c in problem["constraints"]],
                                     [kind] * I)
                    self.assertEqual(check_boundedness(problem)["status"], "BOUNDED")
                    for x in np.eye(K) * 0.001:
                        self.assertEqual(check_full_dimensionality(problem, x)["status"],
                                         "FULL_DIMENSIONAL")

    def test_invalid_inputs(self):
        for args in [(0, 3), (2, -1), (1, 3, [0]), (2, 1, [1, 1, 0, 0, 0]),
                     (2, 1, [2, 0, -1, 0, 0]), (6, 2, [0, 0, 0, 2, 0])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                generate_problem(*args)

    def test_boundary_witness_is_inconclusive_for_every_cone(self):
        problem = generate_problem(4, 5, [1] * 5, seed=42)
        linear, soc, power, exp, psd = [c["affine"] for c in problem["constraints"]]
        linear["b"] = [0]
        soc["t"]["b"] = [0]
        soc["u"]["b"] = [0] * soc["u"]["output_dim"]
        power["v"]["b"] = [1, 1]
        power["w"]["b"] = [1]
        exp["a"]["b"], exp["b"]["b"], exp["c"]["b"] = [1], [1], [0]
        psd["A"][0] = [[1, 0], [0, 0]]
        result = check_full_dimensionality(problem)
        self.assertEqual(result["status"], "UNKNOWN")
        self.assertEqual(len(result["not_strict_at_point"]), 5)

    def test_unbounded_maps_are_never_certified(self):
        problem = generate_problem(2, 1, [1, 0, 0, 0, 0], seed=2)
        # A balanced map with a kernel, then an injective map admitting rays.
        for rows in ([[1, 0], [-1, 0], [0, 0]], [[1, 0], [0, 1], [1, 1]]):
            problem["constraints"][0]["affine"]["A"] = rows
            result = check_boundedness(problem, certificate_only=True)
            self.assertEqual(result["status"], "UNKNOWN")

    def test_inconclusive_checks_leave_no_files(self):
        for check in ("check_boundedness", "check_full_dimensionality"):
            with TemporaryDirectory() as directory, patch.object(
                generate_conic_json, check, return_value={"status": "UNKNOWN"}
            ):
                with self.assertRaises(RuntimeError):
                    generate_file(5, 3, seed=12, output_dir=directory)
                self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
