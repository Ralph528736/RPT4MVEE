"""Generate lifted RPT constraints for all 15 cone pairs (basic variants and specified matrix alternatives).

Input: affine-conic-problem version 2 (see src.checks.validate_conic_json).

For PSD outputs, affine.A stores [A0,...,AK] and affine.X_terms stores
{i,j,B} for the term B X_ij, with 1 <= i <= j <= K. All matrices are
symmetric. Zero B matrices are omitted.

For vector outputs, each output constraint has the original id/cone/affine structure, except
that each affine leaf has an additional X_terms field. For column vectors
x and b, its meaning is

    g(x, X) = A @ x + sum(P @ X @ R for (P, R) in X_terms) + b,

where X is a symmetric K-by-K matrix, P has shape (d, K) and R has
shape (K, 1). At X = x x^T this equals the original product exactly
(up to floating-point rounding). X is not constrained to equal x x^T
by this module.

Only expression objectives require SymPy. Run from the repository root
with PowerShell. Omit the output path to print the JSON to stdout.

    $original = "jsons/original/conic_x_notation.json"
    python -m src.rpt.rpt_products $original jsons/lifted/products.json
"""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.checks.validate_conic_json import (
    ValidationError,
    as_pencil,
    check_affine_map,
    check_constraints,
    check_finite_number,
    check_K,
    check_pencil,
    load_problem,
    require,
    validate_problem,
)

LINEAR = "nonnegative"
QUADRATIC = "second_order"
POWER = "power"
EXPONENTIAL = "exponential"
SEMIDEFINITE = "positive_semidefinite"


# ---------------------------------------------------------------------
# Common algebra (independent of cone type)
# ---------------------------------------------------------------------

def affine_row(affine, i):
    """Extract component i (zero-based) of an ordinary affine map."""
    if not 0 <= i < affine["output_dim"]:
        raise IndexError("affine component index out of range")
    return {
        "output_dim": 1,
        "A": [list(affine["A"][i])],
        "b": [affine["b"][i]],
    }


def multiply_affine_by_scalar(ell, f, K):
    """Lift ell(x) * f(x), for ell(x) = r^T x + s and f(x) = A x + b.

    Returns the affine leaf:
        (s*A + b*r^T) x + A X r + s*b.
    The original coefficients are not modified.
    """
    check_K(K)
    check_affine_map(ell, K, "ell", expected_dim=1)
    d = check_affine_map(f, K, "f")
    r, s = ell["A"][0], ell["b"][0]
    A, b = f["A"], f["b"]

    A_x = [
        [s * A[i][j] + b[i] * r[j] for j in range(K)]
        for i in range(d)
    ]
    b_new = [s * value for value in b]

    # Fail explicitly rather than export invalid infinite coefficients
    # after floating-point overflow.
    check_affine_map(
        {"output_dim": d, "A": A_x, "b": b_new}, K, "product"
    )

    return {
        "output_dim": d,
        "A": A_x,
        "b": b_new,
        "X_terms": [
            {
                "pre": [list(row) for row in A],
                "post": [[value] for value in r],
            }
        ],
    }


def multiply_block_affine_by_scalar(ell, affine, blocks, K):
    """Scale each named block independently, retaining block boundaries."""
    result = {
        name: multiply_affine_by_scalar(ell, affine[name], K)
        for name in blocks
    }
    return {
        "output_dim": sum(block["output_dim"] for block in result.values()),
        **result,
    }


# ---------------------------------------------------------------------
# Shared constraint helpers
# ---------------------------------------------------------------------

def _check_pair(first, second, K, second_type):
    """Check original v2 constraints independently, allowing self-products."""
    check_K(K)
    check_constraints([first], K)
    check_constraints([second], K)
    require(first["cone"]["type"] == LINEAR, "first.cone.type",
            "expected nonnegative")
    require(second["cone"]["type"] == second_type, "second.cone.type",
            f"expected {second_type}")


def _linear_rows(constraint):
    """The PDF uses scalar ell; a vector L cone gives one ell per row."""
    affine = constraint["affine"]
    for i in range(affine["output_dim"]):
        yield i, affine_row(affine, i)


def _constraint(case, first, second, i, suffix, cone, affine):
    """Create an independent JSON-compatible constraint with a stable ID."""
    left = quote(first["id"], safe="")
    right = quote(second["id"], safe="")
    return {
        "id": f"rpt/{case}/{left}/{right}/ell_{i + 1}/{suffix}",
        "cone": deepcopy(cone),
        "affine": affine,
    }


# ---------------------------------------------------------------------
# Table 1: a separate function for each requested case
# Every function returns a list of new constraints, even for one product.
# ---------------------------------------------------------------------

def multiply_case_1(first, second, K):
    """L x L: ell_1 * ell_2 in R_+, for all component pairs."""
    _check_pair(first, second, K, LINEAR)
    result = []
    for i, ell in _linear_rows(first):
        for j, other in _linear_rows(second):
            result.append(_constraint(
                "1", first, second, i, f"ell_{j + 1}",
                {"type": LINEAR},
                multiply_affine_by_scalar(ell, other, K),
            ))
    return result


def multiply_case_2(first, second, K):
    """L x Q: (ell*t, ell*u) in the original second-order cone."""
    _check_pair(first, second, K, QUADRATIC)
    return [
        _constraint(
            "2", first, second, i, "q", second["cone"],
            multiply_block_affine_by_scalar(
                ell, second["affine"], ("t", "u"), K
            ),
        )
        for i, ell in _linear_rows(first)
    ]


def multiply_case_3i(first, second, K):
    """L x P, Case (i): m scalar L constraints and one P per ell.

    The power weights and norm dimension are unchanged.
    """
    _check_pair(first, second, K, POWER)
    p = second["affine"]
    m = p["v"]["output_dim"]
    result = []
    for i, ell in _linear_rows(first):
        for j in range(m):
            result.append(_constraint(
                "3i", first, second, i, f"v_{j + 1}",
                {"type": LINEAR},
                multiply_affine_by_scalar(ell, affine_row(p["v"], j), K),
            ))
        result.append(_constraint(
            "3i", first, second, i, "p", second["cone"],
            multiply_block_affine_by_scalar(ell, p, ("v", "w"), K),
        ))
    return result


def multiply_case_4(first, second, K):
    """L x E: ell*b in R_+ and (ell*a, ell*b, ell*c) in E."""
    _check_pair(first, second, K, EXPONENTIAL)
    e = second["affine"]
    result = []
    for i, ell in _linear_rows(first):
        result.append(_constraint(
            "4", first, second, i, "b", {"type": LINEAR},
            multiply_affine_by_scalar(ell, e["b"], K),
        ))
        result.append(_constraint(
            "4", first, second, i, "e", second["cone"],
            multiply_block_affine_by_scalar(ell, e, ("a", "b", "c"), K),
        ))
    return result


def multiply_case_5(first, second, K):
    """L x S: scale the full symmetric pencil."""
    _check_pair(first, second, K, SEMIDEFINITE)
    return [_constraint("5", first, second, i, "S", *_scaled(ell, second, K))
            for i, ell in _linear_rows(first)]


# General products and matrix packing for Cases 6–15.
def concatenate_lifted(maps, K):
    """Stack lifted maps, padding each pre-matrix with zero rows."""
    d = sum(f['output_dim'] for f in maps)
    result = {'output_dim': d, 'A': [], 'b': [], 'X_terms': []}
    offset = 0
    for f in maps:
        n = f['output_dim']
        result['A'].extend(deepcopy(f['A']))
        result['b'].extend(f['b'])
        for term in f['X_terms']:
            result['X_terms'].append({
                'pre': [[0]*K for _ in range(offset)] + deepcopy(term['pre'])
                       + [[0]*K for _ in range(d-offset-n)],
                'post': deepcopy(term['post'])})
        offset += n
    return result


def add_lifted(f, g, K):
    """Add two lifted maps with identical output dimension."""
    d = f['output_dim']
    require(d == g['output_dim'], 'sum', 'output dimensions differ')
    result = {'output_dim': d,
              'A': [[a+b for a,b in zip(r,s)] for r,s in zip(f['A'],g['A'])],
              'b': [a+b for a,b in zip(f['b'],g['b'])],
              'X_terms': deepcopy(f['X_terms'] + g['X_terms'])}
    check_affine_map({k:result[k] for k in ('output_dim','A','b')}, K, 'sum')
    return result


def kronecker_affine(f, g, K):
    """Vector Kronecker product, first factor index outermost."""
    check_affine_map(f,K,'f'); check_affine_map(g,K,'g')
    return concatenate_lifted([multiply_affine_by_scalar(affine_row(f,i),g,K)
                               for i in range(f['output_dim'])], K)


def hadamard_affine(f, g, K):
    require(f['output_dim']==g['output_dim'], 'Hadamard', 'dimensions differ')
    return concatenate_lifted([multiply_affine_by_scalar(affine_row(f,i),affine_row(g,i),K)
                               for i in range(f['output_dim'])], K)


def _blocks(**blocks):
    return {'output_dim':sum(f['output_dim'] for f in blocks.values()), **blocks}


def _soc(t,u):
    return {'type':QUADRATIC}, _blocks(t=t,u=u)


def _power(v,w,weights):
    return {'type':POWER,'weights':list(weights),'norm_dim':w['output_dim']}, _blocks(v=v,w=w)


def _psd_product(n, K, factors):
    """Build symmetric matrix coefficients directly from scalar entry pairs.

    factors(i,j) gives two scalar affine maps whose product is entry (i,j).
    For p < q, x_p*x_q and x_q*x_p both contribute to the same X_pq.
    """
    def zeros():
        return [[0]*n for _ in range(n)]
    A = [zeros() for _ in range(K+1)]
    B = {}
    for j in range(n):
        for i in range(j+1):
            left, right = factors(i, j)
            u, v = left['A'][0], right['A'][0]
            a, b = left['b'][0], right['b'][0]
            A[0][i][j] = A[0][j][i] = a*b
            for p in range(K):
                A[p+1][i][j] = A[p+1][j][i] = a*v[p] + b*u[p]
                for q in range(p, K):
                    value = u[p]*v[q]
                    if p != q:
                        value += u[q]*v[p]
                    if value:
                        if (p,q) not in B:
                            B[p,q] = zeros()
                        B[p,q][i][j] = B[p,q][j][i] = value
    cone = {'type': SEMIDEFINITE, 'matrix_dim': n}
    affine = {'output_dim': n*(n+1)//2, 'A': A,
              'X_terms': [{'i':p+1, 'j':q+1, 'B':B[p,q]} for p,q in sorted(B)]}
    check_pencil(cone, affine, K, 'product', lifted=True)
    return cone, affine


def _pair(first,second,K,left,right):
    check_K(K); check_constraints([first],K); check_constraints([second],K)
    require(first['cone']['type']==left,'first.cone.type',f'expected {left}')
    require(second['cone']['type']==right,'second.cone.type',f'expected {right}')
    return first['affine'],second['affine']


def _out(case,first,second,suffix,cone,affine):
    return {'id':f"rpt/{case}/{quote(first['id'],safe='')}/{quote(second['id'],safe='')}/{suffix}",
            'cone':deepcopy(cone),'affine':affine}


def _scaled(s, constraint, K):
    cone=constraint['cone']; f=constraint['affine']
    if cone['type'] == SEMIDEFINITE:
        entries = _matrix(constraint, K)
        return _psd_product(len(entries), K, lambda i,j: (s, entries[i][j]))
    blocks={QUADRATIC:('t','u'),POWER:('v','w'),EXPONENTIAL:('a','b','c')}
    return cone, (multiply_block_affine_by_scalar(s,f,blocks[cone['type']],K)
                  if cone['type'] in blocks else multiply_affine_by_scalar(s,f,K))


def _qq(q,r,K):
    return _soc(multiply_affine_by_scalar(q['t'],r['t'],K),kronecker_affine(q['u'],r['u'],K))


def _qp(q,p,weights,K):
    return _power(multiply_affine_by_scalar(q['t'],p['v'],K),kronecker_affine(q['u'],p['w'],K),weights)


def _matrix(constraint,K):
    """Unpack PSD or construct the SOC arrow matrix M(q)."""
    f=constraint['affine']
    if constraint['cone']['type']==SEMIDEFINITE:
        n=constraint['cone']['matrix_dim']
        A = as_pencil(constraint['cone'], f)['A']
        def entry(i, j):
            return {'output_dim': 1, 'b': [A[0][i][j]],
                    'A': [[M[i][j] for M in A[1:]]]}
        return [[entry(i,j) for j in range(n)] for i in range(n)]
    n=f['output_dim']; zero={'output_dim':1,'A':[[0]*K],'b':[0]}
    return [[f['t'] if i==j else affine_row(f['u'],max(i,j)-1) if min(i,j)==0 else zero
             for j in range(n)] for i in range(n)]


def _matrix_kron(a,b,K):
    m = len(b)
    return _psd_product(len(a)*m, K,
                        lambda i,j: (a[i//m][j//m], b[i%m][j%m]))


def _matrix_hadamard(a,b,K):
    require(len(a)==len(b), 'matrix Hadamard', 'matrix orders differ')
    return _psd_product(len(a), K, lambda i,j: (a[i][j], b[i][j]))


def multiply_case_6i(first,second,K):
    q,r=_pair(first,second,K,QUADRATIC,QUADRATIC)
    return [_out('6i',first,second,s,*p) for s,p in [('t1q2',_scaled(q['t'],second,K)),('t2q1',_scaled(r['t'],first,K)),('q1q2',_qq(q,r,K))]]


def multiply_case_6ii(first,second,K):
    _pair(first,second,K,QUADRATIC,QUADRATIC)
    return [_out('6ii',first,second,'kron',*_matrix_kron(_matrix(first,K),_matrix(second,K),K))]


def multiply_case_6iii(first,second,K):
    q,r=_pair(first,second,K,QUADRATIC,QUADRATIC)
    L=max(q['u']['output_dim'],r['u']['output_dim'])
    def pad(u):
        n=L-u['output_dim']; return {'output_dim':L,'A':deepcopy(u['A'])+[[0]*K for _ in range(n)],'b':u['b']+[0]*n}
    # Hadamard product of arrow matrices is itself an arrow matrix.
    return [_out('6iii',first,second,'hadamard',*_soc(multiply_affine_by_scalar(q['t'],r['t'],K),hadamard_affine(pad(q['u']),pad(r['u']),K)))]


def multiply_case_7i(first,second,K):
    q,p=_pair(first,second,K,QUADRATIC,POWER)
    products=[(f'v{i+1}q',_scaled(affine_row(p['v'],i),first,K)) for i in range(p['v']['output_dim'])]
    products += [('tp',_scaled(q['t'],second,K)),('qp',_qp(q,p,second['cone']['weights'],K))]
    return [_out('7i',first,second,s,*v) for s,v in products]


def multiply_case_8i(first,second,K):
    q,e=_pair(first,second,K,QUADRATIC,EXPONENTIAL)
    return [_out('8i',first,second,s,*v) for s,v in [('bq',_scaled(e['b'],first,K)),('aq',_scaled(e['a'],first,K)),('te',_scaled(q['t'],second,K))]]


def multiply_case_9(first,second,K):
    _pair(first,second,K,QUADRATIC,SEMIDEFINITE)
    return [_out('9',first,second,'kron',*_matrix_kron(_matrix(first,K),_matrix(second,K),K))]


def multiply_case_10i(first,second,K):
    p,q=_pair(first,second,K,POWER,POWER)
    v=[affine_row(p['v'],i) for i in range(p['v']['output_dim'])]; w=[affine_row(q['v'],j) for j in range(q['v']['output_dim'])]
    products=[(f'v{i+1}v{j+1}',({'type':LINEAR},multiply_affine_by_scalar(a,b,K))) for i,a in enumerate(v) for j,b in enumerate(w)]
    products += [(f'v1_{i+1}p2',_scaled(a,second,K)) for i,a in enumerate(v)] + [(f'v2_{j+1}p1',_scaled(b,first,K)) for j,b in enumerate(w)]
    weights=[a*b for a in first['cone']['weights'] for b in second['cone']['weights']]
    products += [('p1p2',_power(kronecker_affine(p['v'],q['v'],K),kronecker_affine(p['w'],q['w'],K),weights))]
    return [_out('10i',first,second,s,*a) for s,a in products]


def multiply_case_11i(first,second,K):
    p,e=_pair(first,second,K,POWER,EXPONENTIAL)
    products=[]
    for i in range(p['v']['output_dim']):
        v=affine_row(p['v'],i)
        products += [(f'v{i+1}b',({'type':LINEAR},multiply_affine_by_scalar(v,e['b'],K))),(f'v{i+1}e',_scaled(v,second,K))]
    products += [('bp',_scaled(e['b'],first,K)),('ap',_scaled(e['a'],first,K))]
    return [_out('11i',first,second,s,*a) for s,a in products]


def multiply_case_12(first,second,K):
    p,_=_pair(first,second,K,POWER,SEMIDEFINITE)
    return [_out('12',first,second,f'v{i+1}S',*_scaled(affine_row(p['v'],i),second,K)) for i in range(p['v']['output_dim'])]


def multiply_case_13i(first,second,K):
    e,f=_pair(first,second,K,EXPONENTIAL,EXPONENTIAL)
    mul=lambda a,b:multiply_affine_by_scalar(a,b,K)
    products=[('b1b2',({'type':LINEAR},mul(e['b'],f['b'])))]
    products += [(s,_scaled(a,c,K)) for s,a,c in [('b1e2',e['b'],second),('b2e1',f['b'],first),('a1e2',e['a'],second),('a2e1',f['a'],first)]]
    products += [('e1e2',({'type':EXPONENTIAL},_blocks(a=mul(e['a'],f['a']),b=mul(e['b'],f['b']),c=add_lifted(mul(f['b'],e['c']),mul(e['b'],f['c']),K))))]
    return [_out('13i',first,second,s,*a) for s,a in products]


def multiply_case_14i(first,second,K):
    e,_=_pair(first,second,K,EXPONENTIAL,SEMIDEFINITE)
    return [_out('14i',first,second,s+'S',*_scaled(e[s],second,K)) for s in ('b','a')]


def multiply_case_15i(first,second,K):
    _pair(first,second,K,SEMIDEFINITE,SEMIDEFINITE)
    return [_out('15i',first,second,'kron',*_matrix_kron(_matrix(first,K),_matrix(second,K),K))]


def multiply_case_15ii(first,second,K):
    _pair(first,second,K,SEMIDEFINITE,SEMIDEFINITE)
    return [_out('15ii',first,second,'hadamard',*_matrix_hadamard(_matrix(first,K),_matrix(second,K),K))]


CONE_ORDER=(LINEAR,QUADRATIC,POWER,EXPONENTIAL,SEMIDEFINITE)
CASE_FUNCTIONS={
    (LINEAR,LINEAR):multiply_case_1,(LINEAR,QUADRATIC):multiply_case_2,
    (LINEAR,POWER):multiply_case_3i,(LINEAR,EXPONENTIAL):multiply_case_4,(LINEAR,SEMIDEFINITE):multiply_case_5,
    (QUADRATIC,QUADRATIC):multiply_case_6i,(QUADRATIC,POWER):multiply_case_7i,
    (QUADRATIC,EXPONENTIAL):multiply_case_8i,(QUADRATIC,SEMIDEFINITE):multiply_case_9,
    (POWER,POWER):multiply_case_10i,(POWER,EXPONENTIAL):multiply_case_11i,(POWER,SEMIDEFINITE):multiply_case_12,
    (EXPONENTIAL,EXPONENTIAL):multiply_case_13i,(EXPONENTIAL,SEMIDEFINITE):multiply_case_14i,
    (SEMIDEFINITE,SEMIDEFINITE):multiply_case_15i}


def multiply_constraints(first,second,K,*,include_alternatives=True):
    """Orient either input order; optionally add fully specified alternatives."""
    check_constraints([first],K); check_constraints([second],K)
    a,b=first['cone']['type'],second['cone']['type']
    if CONE_ORDER.index(a)>CONE_ORDER.index(b):
        first,second,a,b=second,first,b,a
    result=CASE_FUNCTIONS[a,b](first,second,K)
    if include_alternatives and a==b==QUADRATIC:
        result+=multiply_case_6ii(first,second,K)+multiply_case_6iii(first,second,K)
    if include_alternatives and a==b==SEMIDEFINITE and first['cone']['matrix_dim']==second['cone']['matrix_dim']:
        result+=multiply_case_15ii(first,second,K)
    return result


def generate_rpt_constraints(problem,*,include_self=True,include_alternatives=True):
    validate_problem(problem); K=problem['K']; constraints=problem['constraints']; result=[]
    for i,first in enumerate(constraints):
        for j in range(i if include_self else i+1,len(constraints)):
            second=constraints[j]
            if i==j and first['cone']['type']==LINEAR:
                for p,ell in _linear_rows(first):
                    for q,other in _linear_rows(second):
                        if q>=p:
                            result.append(_constraint('1',first,second,p,f'ell_{q+1}',{'type':LINEAR},multiply_affine_by_scalar(ell,other,K)))
            else:
                result.extend(multiply_constraints(first,second,K,include_alternatives=include_alternatives))
    return result


def make_rpt_document(problem, *, include_self=True, include_alternatives=True):
    """Create a JSON-ready constraint collection (not a complete model)."""
    constraints = generate_rpt_constraints(problem, include_self=include_self, include_alternatives=include_alternatives)
    K = problem["K"]
    return {
        "format": "lifted-affine-conic-constraints",
        "version": 1,
        "K": K,
        "lift": {
            "variable": "X",
            "shape": [K, K],
            "symmetric": True,
            "original_expression": "x x^T",
        },
        "constraints": constraints,
    }


# ---------------------------------------------------------------------
# Evaluation utility: useful for testing the algebra, not for solving.
# ---------------------------------------------------------------------

def evaluate_lifted_affine(affine, x, X):
    """Evaluate one lifted affine leaf at supplied x and X, returning a list.

    Assumes an output leaf from this module and an appropriately sized X.
    In particular, X need not be x x^T.
    """
    K = len(x)
    d = affine["output_dim"]
    require(len(X) == K and all(len(row) == K for row in X),
            "X", f"expected shape ({K}, {K})")
    if "b" not in affine:
        A = affine["A"]
        n = len(A[0])
        require(len(A) == K+1, "A", "expected K+1 matrices")
        result = [[A[0][i][j] + sum(A[k+1][i][j]*x[k] for k in range(K))
                   for j in range(n)] for i in range(n)]
        for term in affine.get("X_terms", []):
            value = X[term["i"]-1][term["j"]-1]
            for i in range(n):
                for j in range(n):
                    result[i][j] += term["B"][i][j] * value
        return result
    result = [
        affine["b"][i] + sum(affine["A"][i][j] * x[j] for j in range(K))
        for i in range(d)
    ]
    for term in affine["X_terms"]:
        P, R = term["pre"], term["post"]
        XR = [sum(X[j][k] * R[k][0] for k in range(K)) for j in range(K)]
        for i in range(d):
            result[i] += sum(P[i][j] * XR[j] for j in range(K))
    for i, value in enumerate(result):
        check_finite_number(value, f"g[{i}]")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="version 2 problem JSON")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output JSON path; defaults to stdout")
    parser.add_argument("--exclude-self", action="store_true",
                        help="exclude all self-pairings")
    parser.add_argument("--basic-only", action="store_true", help="omit 6(ii), 6(iii), 15(ii)")
    args = parser.parse_args()
    if args.output is not None and args.input.resolve() == args.output.resolve():
        parser.error("output must not overwrite the original input")
    try:
        problem = load_problem(args.input)
        doc = make_rpt_document(problem, include_self=not args.exclude_self, include_alternatives=not args.basic_only)
        serialized = json.dumps(doc, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(serialized, end="")
        else:
            args.output.write_text(serialized, encoding="utf-8")
            print(f"Generated {len(doc['constraints'])} RPT constraints.")
    except (ValidationError, OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
