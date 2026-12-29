# History

## Unreleased

_No unreleased changes yet._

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
