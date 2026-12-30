# RPT for MVEE

**Version:** 0.2.2

**Last updated:** 2026-12-30

Explain in short what it does, to which paper it is connected, authors, etcetera...

Describe the functionality of the github repo. What does it do, what problems does it solve.

We are always happy to improve the github repo. If you find any bugs or have suggestions for improvements, please email to: r.oomen@uva.nl

Changes are summarized per version in [`HISTORY.md`](HISTORY.md).

## Contents

- [Repo structure](#repo-structure)
- [Testing and Own Usage](#testing-and-own-usage)

## Repo structure

```text
RPT4MVEE/
|-- .gitattributes                                # Normalize text in Git and use platform defaults for ordinary documents.
|-- .gitignore
|-- github_update.txt                             # Local release instructions.
|-- HISTORY.md                                    # History
|-- pyproject.toml
|-- README.md                                     # RPT for MVEE
|-- requirements.txt                              # Python dependencies.
|-- .githooks/
|   |-- pre-commit                                # Run RPT4MVEE release checks and refresh generated files.
|   |-- pre-commit.ps1                            # Check the staged release before updating requirements and the README.
|   |-- pre-push                                  # Forward the remote name and Git's reference updates to the version check.
|   `-- pre-push.ps1                              # Check committed versions against the remote branch tips provided by Git.
|-- jsons/
|   |-- objective_options.json
|   |-- lifted/
|   |   `-- conic_xX_notation.json
|   `-- original/
|       |-- conic_x_notation.json
|       |-- example1.json
|       |-- example10.json
|       |-- example2.json
|       |-- example3.json
|       |-- example4.json
|       |-- example5.json
|       |-- example6.json
|       |-- example7.json
|       |-- example8.json
|       |-- example9.json
|       `-- K5I10_l2q3p1e4s0_20261229112249.json
|-- legacy/
|   |-- conic_json_to_latex_vold.py               # Render original or lifted conic JSON into LaTeX.
|   |-- conic_psd_update.zip
|   |-- conic_x_problem_notation_vold.json
|   |-- rpt_products_vold.py                      # Generate lifted RPT constraints for all 15 cone pairs (basic variants and specified matrix alternatives).
|   |-- test_psd_vold.py                          # Run python -m unittest -v test_psd from the extracted directory.
|   |-- test_rpt_products_vold.py                 # Numerical regression tests for all basic cases and matrix alternatives.
|   `-- validate_conic_json_vold.py               # Structural validator for original and lifted conic JSON.
|-- scripts/
|   |-- check_push_version.py                     # Require a higher RPT4MVEE release version on branch pushes.
|   |-- check_version_history.py                  # Validate the RPT4MVEE version and latest HISTORY.md release.
|   |-- release.py                                # Read RPT4MVEE release metadata from the working tree, index or a commit.
|   |-- update_repo_structure.py                  # Update the README release details and repository tree from staged files.
|   `-- update_requirements.py                    # Refresh requirements from staged project metadata and the local venv.
|-- src/
|   |-- __init__.py                               # Conic problem generation, validation and RPT tools.
|   |-- generate_conic_json.py                    # Generate a compact, full-dimensional affine-conic problem using NumPy.
|   |-- checks/
|   |   |-- check_boundedness.py                  # Check feasible-set boundedness with a direct certificate or MOSEK Fusion.
|   |   |-- check_full_dimensionality.py          # Certify full dimensionality of a version 2 conic problem by strict feasibility.
|   |   `-- validate_conic_json.py                # Structural validator for original and lifted conic JSON.
|   |-- helpers/
|   |   `-- objective_functions.py                # Restricted mathematical expressions for conic objective functions.
|   |-- rpt/
|   |   `-- rpt_products.py                       # Generate lifted RPT constraints for all 15 cone pairs (basic variants and specified matrix alternatives).
|   `-- tests/
|       |-- __init__.py                           # Regression tests for the conic problem tools.
|       |-- test_conic_json_to_latex.py           # Check automatic output paths for the LaTeX converter.
|       |-- test_generate_conic_json.py           # Run with python -m unittest -v src.tests.test_generate_conic_json.
|       `-- test_rpt_products.py                  # RPT and symmetric-matrix regression tests for the five-cone example.
`-- tex/
    |-- __init__.py                               # LaTeX tools for conic problems.
    `-- conic_json_to_latex.py                    # Render original or lifted conic JSON into LaTeX.
```

The folders such as `.venv` and `__pycache__` are machine specific. They do not belong in Git and are excluded via `.gitignore`.

## Testing and Own Usage

### Testing

Describe here how to test an approximation or exact method. 

### Own Usage

#### Convert conic JSON to LaTeX

Run these commands in PowerShell from the repository root.

```powershell
$original = "jsons/original/conic_x_notation.json"
$lifted = "jsons/lifted/conic_xX_notation.json"
python -m tex.conic_json_to_latex $original
python -m tex.conic_json_to_latex $lifted --original $original
```

The converter saves `tex/original/conic_x_notation.tex` and
`tex/lifted/conic_xX_notation.tex`. It keeps the input filename and replaces
the extension with `.tex`. The JSON format determines the output folder.
For lifted inputs without an objective, supply the original problem with
`--original`.

Run `python tex/conic_json_to_latex.py --help` for all display options.

---
