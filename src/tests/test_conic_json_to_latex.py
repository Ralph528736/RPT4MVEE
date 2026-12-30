"""Check automatic output paths for the LaTeX converter."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import JSON_DIR
from tex import conic_json_to_latex as converter


class LatexOutputTests(unittest.TestCase):
    def test_same_filename_in_both_formulations(self):
        """Keep the input stem and route by format, even outside jsons/."""
        original = JSON_DIR / "original" / "conic_x_notation.json"
        lifted = JSON_DIR / "lifted" / "conic_xX_notation.json"
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "problem.v2.json"
            tex = Path(tmp) / "tex"
            for fixture, extra in [
                (original, []),
                (lifted, ["--original", str(original)]),
            ]:
                source.write_bytes(fixture.read_bytes())
                argv = ["conic_json_to_latex", str(source), *extra]
                with (
                    patch.object(converter, "TEX_DIR", tex),
                    patch.object(sys, "argv", argv),
                    patch("builtins.print"),
                ):
                    converter.main()

            for folder in ("original", "lifted"):
                output = tex / folder / "problem.v2.tex"
                self.assertIn(r"\begingroup", output.read_text(encoding="utf-8"))
