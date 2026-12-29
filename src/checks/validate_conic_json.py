"""Structural validator for original and lifted conic JSON.

Only expression objectives require SymPy. Run from the repository root.

    python -m src.checks.validate_conic_json jsons/original/conic_x_notation.json
    python -m src.checks.validate_conic_json jsons/lifted/conic_xX_notation.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class ValidationError(ValueError):
    """The input does not conform to the problem schema."""


def require(condition, path, message):
    if not condition:
        raise ValidationError(f'{path}: {message}')


def check_fields(obj, required, path, optional=()):
    require(isinstance(obj, dict), path, 'expected an object')
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    require(not missing, path, f'missing fields: {sorted(missing)}')
    require(not extra, path, f'unexpected fields: {sorted(extra)}')


def check_positive_integer(value, path):
    require(type(value) is int and value > 0, path, 'expected a positive integer')
    return value


def check_finite_number(value, path):
    require(type(value) in (int, float), path, 'expected a real number (not a boolean)')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    require(finite, path, 'expected a finite, float-representable number')


def check_vector(value, length, path):
    require(isinstance(value, list), path, 'expected an array')
    require(len(value) == length, path, f'expected {length} entries, got {len(value)}')
    for i, entry in enumerate(value):
        check_finite_number(entry, f'{path}[{i}]')


def check_output_dim(value, path):
    return check_positive_integer(value, path)


def check_matrix_A(A, d, K, path):
    require(isinstance(A, list), path, 'expected a matrix')
    require(len(A) == d, path, f'expected {d} rows, got {len(A)}')
    for i, row in enumerate(A):
        check_vector(row, K, f'{path}[{i}]')


def check_vector_b(b, d, path):
    check_vector(b, d, path)


def check_latex_metadata(data, allowed, path):
    """Optional raw LaTeX names; never used as numerical coefficients."""
    if 'latex' not in data:
        return
    notation = data['latex']
    check_fields(notation, (), path + '.latex', allowed)
    for key, value in notation.items():
        require(isinstance(value, str) and bool(value.strip()),
                f'{path}.latex.{key}', 'expected a nonempty LaTeX string')


def check_affine_map(affine, K, path, expected_dim=None):
    check_fields(affine, ('output_dim', 'A', 'b'), path, ('latex',))
    check_latex_metadata(affine, ('A', 'b'), path)
    d = check_output_dim(affine['output_dim'], path + '.output_dim')
    if expected_dim is not None:
        require(d == expected_dim, path + '.output_dim', f'expected {expected_dim}, got {d}')
    check_matrix_A(affine['A'], d, K, path + '.A')
    check_vector_b(affine['b'], d, path + '.b')
    return d


def check_block_affine(affine, K, path, blocks):
    check_fields(affine, ('output_dim', *blocks), path)
    d = check_output_dim(affine['output_dim'], path + '.output_dim')
    total = sum(check_affine_map(affine[name], K, f'{path}.{name}', expected)
                for name, expected in blocks.items())
    require(d == total, path + '.output_dim', f'expected sum of block dimensions {total}, got {d}')


def check_linear_cone(cone, affine, K, path):
    check_fields(cone, ('type',), path + '.cone')
    check_affine_map(affine, K, path + '.affine')


def check_quadratic_cone(cone, affine, K, path):
    check_fields(cone, ('type',), path + '.cone')
    check_block_affine(affine, K, path + '.affine', {'t': 1, 'u': None})


def check_power_weights(weights, path):
    require(isinstance(weights, list) and len(weights) > 0, path, 'expected a nonempty array')
    for i, weight in enumerate(weights):
        check_finite_number(weight, f'{path}[{i}]')
        require(0 < weight <= 1, f'{path}[{i}]', 'expected a weight in (0, 1]')
    require(math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12),
            path, 'weights must sum to 1 (absolute tolerance 1e-12)')
    return len(weights)


def check_power_cone(cone, affine, K, path):
    check_fields(cone, ('type', 'weights', 'norm_dim'), path + '.cone')
    m = check_power_weights(cone['weights'], path + '.cone.weights')
    n = check_positive_integer(cone['norm_dim'], path + '.cone.norm_dim')
    check_block_affine(affine, K, path + '.affine', {'v': m, 'w': n})


def check_exponential_cone(cone, affine, K, path):
    check_fields(cone, ('type',), path + '.cone')
    check_block_affine(affine, K, path + '.affine', {'a': 1, 'b': 1, 'c': 1})


def check_symmetric(M, n, path):
    check_matrix_A(M, n, n, path)
    for i in range(n):
        for j in range(i):
            require(M[i][j] == M[j][i], f'{path}[{i}][{j}]',
                    f'expected symmetry with [{j}][{i}]')


def check_pencil(cone, affine, K, path, *, lifted=False):
    """A[0] + sum A[k] x_k + sum B_ij X_ij, one term per i <= j."""
    check_fields(cone, ('type', 'matrix_dim'), path + '.cone')
    n = check_positive_integer(cone['matrix_dim'], path + '.cone.matrix_dim')
    p = path + '.affine'
    optional = ('latex', 'X_terms') if lifted else ('latex',)
    check_fields(affine, ('output_dim', 'A'), p, optional)
    d = check_output_dim(affine['output_dim'], p + '.output_dim')
    require(d == n*(n+1)//2, p + '.output_dim', 'expected dimension n(n+1)/2')
    A = affine['A']
    require(isinstance(A, list) and len(A) == K+1, p + '.A',
            f'expected {K+1} matrices including A[0]')
    check_latex_metadata(affine, tuple(f'A{k}' for k in range(K+1)), p)
    for k, M in enumerate(A):
        check_symmetric(M, n, f'{p}.A[{k}]')
    terms = affine.get('X_terms', [])
    require(isinstance(terms, list), p + '.X_terms', 'expected an array')
    seen = set()
    for r, term in enumerate(terms):
        q = f'{p}.X_terms[{r}]'
        check_fields(term, ('i','j','B'), q, ('latex',))
        check_latex_metadata(term, ('B',), q)
        i = check_positive_integer(term['i'], q+'.i')
        j = check_positive_integer(term['j'], q+'.j')
        require(i <= j <= K, q, 'expected 1 <= i <= j <= K')
        require((i,j) not in seen, q, 'duplicate X coordinate')
        seen.add((i,j))
        check_symmetric(term['B'], n, q+'.B')


def as_pencil(cone, affine):
    """Convert validated legacy upper-triangle data without off-diagonal scaling."""
    if 'packing' not in cone:
        return affine
    n = cone['matrix_dim']
    K = len(affine['A'][0])
    def unpack(v):
        def entry(i,j):
            a,b = sorted((i,j))
            return v[b*(b+1)//2+a]
        return [[entry(i,j) for j in range(n)] for i in range(n)]
    result = {'output_dim': affine['output_dim'],
              'A': [unpack(affine['b'])] + [unpack(col) for col in zip(*affine['A'])]}
    if 'X_terms' in affine:
        result['X_terms'] = []
        for i in range(K):
            for j in range(i,K):
                v = [0]*affine['output_dim']
                for term in affine['X_terms']:
                    R = term['post']
                    for k,row in enumerate(term['pre']):
                        v[k] += row[i]*R[j][0]
                        if i != j:
                            v[k] += row[j]*R[i][0]
                if any(v):
                    result['X_terms'].append({'i':i+1, 'j':j+1, 'B':unpack(v)})
    return result


def check_semidefinite_cone(cone, affine, K, path):
    if 'packing' not in cone:
        return check_pencil(cone, affine, K, path)
    check_fields(cone, ('type', 'matrix_dim', 'packing'), path + '.cone')
    n = check_positive_integer(cone['matrix_dim'], path + '.cone.matrix_dim')
    require(cone['packing'] == 'upper_triangle_column_major', path + '.cone.packing',
            'unsupported packing; expected upper_triangle_column_major')
    check_affine_map(affine, K, path + '.affine', n * (n + 1) // 2)


CONE_CHECKS = {
    'nonnegative': check_linear_cone,
    'second_order': check_quadratic_cone,
    'power': check_power_cone,
    'exponential': check_exponential_cone,
    'positive_semidefinite': check_semidefinite_cone,
}


def check_problem_structure(problem):
    check_fields(problem, ('format', 'version', 'K', 'objective', 'constraints'), '$', ('name',))
    require(problem['format'] == 'affine-conic-problem', '$.format', 'unsupported format')
    require(type(problem['version']) is int and problem['version'] == 2, '$.version', 'expected version 2')
    if 'name' in problem:
        require(isinstance(problem['name'], str), '$.name', 'expected a string')


def check_K(K):
    return check_positive_integer(K, '$.K')


def check_objective(objective, K):
    path = '$.objective'
    require(isinstance(objective, dict), path, 'expected an object')
    kind = objective.get('type')
    require(kind in ('affine', 'least_squares', 'quadratic', 'expression'),
            path + '.type', 'expected affine, least_squares, quadratic or expression')
    if kind == 'expression':
        check_fields(objective, ('type', 'sense', 'expression'), path,
                     ('lifted_expression',))
        require(objective['sense'] in ('min', 'max'), path + '.sense', 'expected min or max')
        try:
            from src.helpers.objective_functions import (
                validate_expression_objective,
            )

            validate_expression_objective(objective, K)
        except ImportError as exc:
            raise ValidationError(
                path + ': expression objectives require SymPy'
            ) from exc
        except ValueError as exc:
            raise ValidationError(path + ': ' + str(exc)) from exc
        return
    keys = {'affine': ('c', 'constant'), 'least_squares': ('A', 'b'),
            'quadratic': ('Q', 'c', 'constant')}[kind]
    check_fields(objective, ('type', 'sense', *keys), path, ('latex',))
    check_latex_metadata(objective, keys, path)
    require(objective['sense'] in ('min', 'max'), path + '.sense', 'expected min or max')
    if kind in ('affine', 'quadratic'):
        check_vector(objective['c'], K, path + '.c')
        check_finite_number(objective['constant'], path + '.constant')
        if kind == 'quadratic':
            check_matrix_A(objective['Q'], K, K, path + '.Q')
            # Q need not be symmetric: only its symmetric part affects x^T Q x.
    else:
        A = objective['A']
        require(isinstance(A, list) and len(A) > 0, path + '.A',
                'expected a nonempty matrix')
        check_matrix_A(A, len(A), K, path + '.A')
        check_vector_b(objective['b'], len(A), path + '.b')


def check_unique_constraint_ids(constraints):
    seen = set()
    for i, constraint in enumerate(constraints):
        identifier = constraint['id']
        require(identifier not in seen, f'$.constraints[{i}].id', f'duplicate ID {identifier!r}')
        seen.add(identifier)


def check_constraints(constraints, K):
    require(isinstance(constraints, list), '$.constraints', 'expected an array')
    for i, constraint in enumerate(constraints):
        path = f'$.constraints[{i}]'
        check_fields(constraint, ('id', 'cone', 'affine'), path)
        identifier = constraint['id']
        require(isinstance(identifier, str) and bool(identifier.strip()), path + '.id', 'expected a nonempty string')
        cone = constraint['cone']
        require(isinstance(cone, dict), path + '.cone', 'expected an object')
        kind = cone.get('type')
        require(isinstance(kind, str) and kind in CONE_CHECKS, path + '.cone.type', 'unsupported or missing cone type')
        CONE_CHECKS[kind](cone, constraint['affine'], K, path)
    check_unique_constraint_ids(constraints)


def validate_problem(problem):
    """Return True on success; raise ValidationError at the first irregularity."""
    check_problem_structure(problem)
    K = check_K(problem['K'])
    check_objective(problem['objective'], K)
    check_constraints(problem['constraints'], K)
    return True


def check_lifted_map(affine, K, path):
    """Validate an affine leaf and its P X R terms; return original-style leaf."""
    check_fields(affine, ('output_dim', 'A', 'b'), path, ('latex', 'X_terms'))
    base = {key: value for key, value in affine.items() if key != 'X_terms'}
    d = check_affine_map(base, K, path)
    terms = affine.get('X_terms', [])
    require(isinstance(terms, list), path + '.X_terms', 'expected an array')
    for j, term in enumerate(terms):
        p = f'{path}.X_terms[{j}]'
        check_fields(term, ('pre', 'post'), p, ('latex',))
        check_latex_metadata(term, ('pre', 'post'), p)
        check_matrix_A(term['pre'], d, K, p + '.pre')
        check_matrix_A(term['post'], K, 1, p + '.post')
    return base


def check_lifted_constraints(constraints, K):
    """Reuse original cone checks after validating each lifted leaf."""
    require(isinstance(constraints, list), '$.constraints', 'expected an array')
    base = []
    blocks = {'second_order': ('t', 'u'), 'power': ('v', 'w'),
              'exponential': ('a', 'b', 'c')}
    for i, constraint in enumerate(constraints):
        path = f'$.constraints[{i}]'
        check_fields(constraint, ('id', 'cone', 'affine'), path)
        cone = constraint['cone']
        require(isinstance(cone, dict), path + '.cone', 'expected an object')
        kind = cone.get('type')
        require(isinstance(kind, str) and kind in CONE_CHECKS,
                path + '.cone.type', 'unsupported or missing cone type')
        a = constraint['affine']
        p = path + '.affine'
        if kind == 'positive_semidefinite' and 'packing' not in cone:
            check_pencil(cone, a, K, path, lifted=True)
            reduced = {key:value for key,value in a.items() if key != 'X_terms'}
        elif kind in blocks:
            check_fields(a, ('output_dim', *blocks[kind]), p)
            reduced = {'output_dim': a['output_dim']}
            for key in blocks[kind]:
                reduced[key] = check_lifted_map(a[key], K, p + '.' + key)
        else:
            reduced = check_lifted_map(a, K, p)
        base.append({**constraint, 'affine': reduced})
    check_constraints(base, K)


def validate_lifted_problem(problem):
    """Validate a lifted v1 collection; objective may come from a companion."""
    check_fields(problem, ('format', 'version', 'K', 'lift', 'constraints'),
                 '$', ('name', 'objective'))
    require(problem['format'] == 'lifted-affine-conic-constraints',
            '$.format', 'unsupported lifted format')
    require(type(problem['version']) is int and problem['version'] == 1,
            '$.version', 'expected lifted version 1')
    K = check_K(problem['K'])
    lift = problem['lift']
    check_fields(lift, ('variable', 'shape', 'symmetric', 'original_expression'),
                 '$.lift')
    require(lift['variable'] == 'X', '$.lift.variable', 'expected X')
    require(isinstance(lift['shape'], list) and len(lift['shape']) == 2
            and all(type(n) is int and n == K for n in lift['shape']),
            '$.lift.shape', f'expected [{K}, {K}]')
    require(lift['symmetric'] is True, '$.lift.symmetric', 'expected true')
    require(isinstance(lift['original_expression'], str)
            and bool(lift['original_expression'].strip()),
            '$.lift.original_expression', 'expected a nonempty string')
    if 'name' in problem:
        require(isinstance(problem['name'], str), '$.name', 'expected a string')
    if 'objective' in problem:
        check_objective(problem['objective'], K)
    check_lifted_constraints(problem['constraints'], K)
    return True


def validate_document(problem):
    """Dispatch by format. validate_problem remains the original v2 API."""
    if isinstance(problem, dict) and problem.get('format') == 'lifted-affine-conic-constraints':
        return validate_lifted_problem(problem)
    return validate_problem(problem)


def reject_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, 'JSON', f'duplicate object key {key!r}')
        obj[key] = value
    return obj


def reject_nonfinite_constant(token):
    raise ValidationError(f'JSON: invalid numeric constant {token}')


def load_problem(filename):
    try:
        with open(filename, encoding='utf-8') as file:
            return json.load(file, object_pairs_hook=reject_duplicate_keys,
                             parse_constant=reject_nonfinite_constant)
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f'{filename}: {exc}') from exc


def validate_json(filename):
    """Load and validate a JSON file; return True or raise ValidationError."""
    return validate_document(load_problem(filename))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('filename', type=Path)
    args = parser.parse_args()
    try:
        validate_json(args.filename)
    except ValidationError as exc:
        print(f'INVALID: {exc}')
        return 1
    print('VALID: all structural and dimensional checks passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
