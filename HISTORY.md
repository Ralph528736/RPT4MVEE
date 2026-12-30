# History

## Unreleased

_No unreleased changes yet._

## 0.2.2 — 2026-12-30

### Added

- Ten example problems in `jsons/original/` cover all five supported cone
  types in two to five variables.
- A regression test checks that original and lifted inputs with the same
  filename produce separate LaTeX files.

### Changed

- The LaTeX converter moved from `src.latex.conic_json_to_latex` to
  `tex.conic_json_to_latex`. Run it without the former output argument.
  It replaces the input filename's extension with `.tex`, saves the file in
  `tex/original/` or `tex/lifted/` according to the JSON format, and prints
  the output path.

## 0.2.1 — 2026-12-29

### Changed

- The requirements generator keeps the first three lines of `requirements.txt`
  and rebuilds the rest as one alphabetically sorted dependency list.
  It takes runtime and development requirements from `pyproject.toml` and
  derives version ranges for other packages from the project's `.venv`.

## 0.2.0 — 2026-12-29

### Added

- Regression tests compare generated RPT constraints with the bundled
  lifted JSON and check how LaTeX renders the example expression objective
  in both formulations.

### Changed

- The generator now saves problems in `jsons/original/` by default.
  Use `--output-dir` to choose another directory.
- Command examples now use the repository root and the current JSON paths.

### Fixed

- Corrected imports after the source files moved into subdirectories.
  The command-line tools work as modules and as standalone scripts,
  including when validating and rendering symbolic objectives.
- Restored test discovery from the repository root and corrected the
  example path and mock targets in the regression tests.
- The LaTeX test now checks the number of constraints independently of
  the wording around the count.

## 0.1.0 — 2026-12-29

### Added

- Python tools for generating affine-conic problems in JSON and checking
  their structure, boundedness and full dimensionality.
- Lifted RPT constraints for all 15 pairings of linear, quadratic, power,
  exponential and semidefinite cones.
- Support for symbolic objective functions and LaTeX output for original
  and lifted formulations.
- Example JSON files for both formulations and several objective functions,
  regression tests for problem generation and RPT products, and an archive
  of earlier implementations.
- Project documentation, Python dependency and Ruff settings, and Git rules
  for ignored files and line endings.
- Git hooks that check release versions before commits and pushes, refresh
  `requirements.txt` and update the README version, date and repository tree.
