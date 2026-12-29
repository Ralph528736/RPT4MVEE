"""RPT and symmetric-matrix regression tests for the five-cone example.

Run from the repository root with PowerShell.

    python -m unittest -v src.tests.test_rpt_products
"""
import sys
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import JSON_DIR
from src.checks.validate_conic_json import (
    ValidationError,
    load_problem,
    validate_document,
)
from src.latex.conic_json_to_latex import render
from src.rpt import rpt_products as r

EXAMPLE = JSON_DIR / "original" / "conic_x_notation.json"
LIFTED = JSON_DIR / "lifted" / "conic_xX_notation.json"
BLOCKS = {"second_order": ("t", "u"), "power": ("v", "w"),
          "exponential": ("a", "b", "c")}


def original(c, x):
    """Independent evaluation, including A[0] + sum_k A[k] x_k."""
    f = c["affine"]
    kind = c["cone"]["type"]
    if kind == "positive_semidefinite":
        A = np.asarray(f["A"])
        return A[0] + np.tensordot(x, A[1:], axes=1)

    def ev(a):
        return np.asarray(a["A"]) @ x + np.asarray(a["b"])

    if kind in BLOCKS:
        return {key: ev(f[key]) for key in BLOCKS[kind]}
    return ev(f)


def flat(f):
    return np.concatenate(list(f.values())) if isinstance(f, dict) else f


def arrow(q):
    t, u = q["t"][0], q["u"]
    a = np.eye(len(u) + 1) * t
    a[0, 1:] = a[1:, 0] = u
    return a


def expected(i,j,a,b):
    if i==0:
        l=a[0]
        if j==2: return [l*v for v in b['v']]+[l*flat(b)]
        if j==3: return [l*b['b'],l*flat(b)]
        return [l*flat(b)]
    if i==1:
        t,u=a['t'][0],a['u']
        if j==1:
            s,v=b['t'][0],b['u']; L=max(len(u),len(v)); up=np.pad(u,(0,L-len(u))); vp=np.pad(v,(0,L-len(v)))
            return [t*flat(b),s*flat(a),np.r_[t*s,np.kron(u,v)],np.kron(arrow(a),arrow(b)),np.r_[t*s,up*vp]]
        if j==2: return [v*flat(a) for v in b['v']]+[t*flat(b),np.r_[t*b['v'],np.kron(u,b['w'])]]
        if j==3: return [b['b'][0]*flat(a),b['a'][0]*flat(a),t*flat(b)]
        return [np.kron(arrow(a),b)]
    if i==2:
        v,w=a['v'],a['w']
        if j==2: return [p*q for p in v for q in b['v']]+[p*flat(b) for p in v]+[q*flat(a) for q in b['v']]+[np.r_[np.kron(v,b['v']),np.kron(w,b['w'])]]
        if j==3: return [z for p in v for z in (p*b['b'],p*flat(b))]+[b['b'][0]*flat(a),b['a'][0]*flat(a)]
        return [p*b for p in v]
    if i==3:
        if j==3:
            A,B,C=flat(a); D,E,F=flat(b)
            return [B*E,B*flat(b),E*flat(a),A*flat(b),D*flat(a),np.array([A*D,B*E,E*C+B*F])]
        return [a['b'][0]*b,a['a'][0]*b]
    return [np.kron(a,b),a*b]


def evaluate(c, x, X):
    f = c["affine"]
    def ev(a):
        return np.asarray(r.evaluate_lifted_affine(a, x.tolist(), X.tolist()))
    keys = BLOCKS.get(c["cone"]["type"])
    return np.concatenate([ev(f[k]) for k in keys]) if keys else ev(f)


class AllCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = load_problem(EXAMPLE)
        validate_document(cls.problem)

    def test_lifted_example(self):
        """Check that the bundled lift matches the original example."""
        lifted = load_problem(LIFTED)
        validate_document(lifted)
        self.assertEqual(r.make_rpt_document(self.problem), lifted)

    @unittest.skipUnless(find_spec("sympy"), "Expression objectives need SymPy")
    def test_expression_example(self):
        """Validate and render the example objective in both formulations."""
        options = load_problem(JSON_DIR / "objective_options.json")
        problem = dict(
            self.problem, objective=options["objective_options"]["expression"]
        )
        self.assertIn(r"\sin", render(problem))
        lifted = render(load_problem(LIFTED), problem)
        self.assertIn("X_{1,2}", lifted.split(r"\text{s.t.}")[0])

    def test_all_pairs(self):
        order = (r.LINEAR, r.QUADRATIC, r.POWER, r.EXPONENTIAL, r.SEMIDEFINITE)
        by_kind = {c["cone"]["type"]: c for c in self.problem["constraints"]}
        cs = [by_kind[kind] for kind in order]
        K = self.problem["K"]
        rng = np.random.default_rng(42)
        for i, a in enumerate(cs):
            for j in range(i, len(cs)):
                b = cs[j]
                with self.subTest(pair=(order[i], order[j])):
                    out = r.multiply_constraints(a, b, K)
                    for x in rng.normal(size=(4, K)):
                        want = expected(i, j, original(a, x), original(b, x))
                        self.assertEqual(len(out), len(want))
                        for c, y in zip(out, want):
                            actual = evaluate(c, x, np.outer(x, x))
                            target = np.atleast_1d(y)
                            self.assertEqual(actual.shape, target.shape, c["id"])
                            np.testing.assert_allclose(actual, target, atol=1e-10,
                                                       rtol=1e-10, err_msg=c["id"])
                            if target.ndim == 2:
                                n = c["cone"]["matrix_dim"]
                                self.assertEqual(target.shape, (n, n))
                                d = n * (n + 1) // 2
                            else:
                                d = target.size
                            self.assertEqual(c["affine"]["output_dim"], d)

    def test_affinity_and_dimensions(self):
        K = self.problem["K"]
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(2, K))
        X, Y = rng.normal(size=(2, K, K))
        X, Y = X + X.T, Y + Y.T
        for c in r.generate_rpt_constraints(self.problem):
            with self.subTest(constraint=c["id"]):
                f = c["affine"]
                kind = c["cone"]["type"]
                if kind == r.SEMIDEFINITE:
                    n = c["cone"]["matrix_dim"]
                    self.assertEqual(np.shape(f["A"]), (K+1, n, n))
                    for term in f["X_terms"]:
                        self.assertTrue(1 <= term["i"] <= term["j"] <= K)
                        self.assertEqual(np.shape(term["B"]), (n, n))
                        np.testing.assert_array_equal(term["B"], np.asarray(term["B"]).T)
                else:
                    leaves = [f[k] for k in BLOCKS[kind]] if kind in BLOCKS else [f]
                    for leaf in leaves:
                        d = leaf["output_dim"]
                        self.assertEqual(np.shape(leaf["A"]), (d, K))
                        self.assertEqual(np.shape(leaf["b"]), (d,))
                        for term in leaf["X_terms"]:
                            self.assertEqual(np.shape(term["pre"]), (d, K))
                            self.assertEqual(np.shape(term["post"]), (K, 1))
                np.testing.assert_allclose(
                    evaluate(c, .3*x + .7*y, .3*X + .7*Y),
                    .3*evaluate(c, x, X) + .7*evaluate(c, y, Y),
                    atol=1e-10, rtol=1e-10)

    def test_counts(self):
        out=r.generate_rpt_constraints(self.problem)
        self.assertEqual(len(out),60); self.assertEqual(len({c['id'] for c in out}),60)
        self.assertEqual(len(r.generate_rpt_constraints(self.problem,include_alternatives=False)),57)
        self.assertEqual(len(r.generate_rpt_constraints(self.problem,include_self=False)),30)


class PencilTests(unittest.TestCase):
    def setUp(self):
        self.p = load_problem(EXAMPLE)
        self.s = self.p['constraints'][-1]
        self.x = [2,3,5]
        self.X = [[a*b for b in self.x] for a in self.x]

    def test_original(self):
        validate_document(self.p)
        self.assertEqual(r.evaluate_lifted_affine(self.s['affine'], self.x, self.X),
                         [[4,3,5],[3,5,2],[5,2,7]])

    def test_unequal_dimensions(self):
        # K = 2, n = 1. The coefficient of X12 is 2*5 + 3*4.
        a = {'id':'a','cone':{'type':'positive_semidefinite','matrix_dim':1},
             'affine':{'output_dim':1,'A':[[[1]],[[2]],[[3]]]}}
        b = deepcopy(a)
        b.update(id='b', affine={'output_dim':1,'A':[[[2]],[[4]],[[5]]]})
        products = r.multiply_constraints(a, b, 2)
        self.assertEqual(len(products), 2)
        for out in products:
            self.assertEqual(r.evaluate_lifted_affine(out['affine'],[0,0],[[0,1],[1,0]]),[[24]])

    def test_validation(self):
        for mutation in ('asymmetric','count','size','finite'):
            q = deepcopy(self.p)
            A = q['constraints'][-1]['affine']['A']
            if mutation == 'asymmetric': A[2][1][0] += 1
            if mutation == 'count': A.pop()
            if mutation == 'size': A[0].pop()
            if mutation == 'finite': A[0][0][0] = float('inf')
            with self.assertRaises(ValidationError):
                validate_document(q)

    def test_all_products(self):
        out = r.make_rpt_document(self.p)
        validate_document(out)
        self.assertEqual(len(out['constraints']),60)
        psds = [c for c in out['constraints'] if c['cone']['type']=='positive_semidefinite']
        self.assertEqual(len(psds),10)
        for c in psds:
            self.assertNotIn('packing', c['cone'])
            self.assertEqual(len(c['affine']['A']),4)
        psds[0]['affine']['X_terms'][0]['B'][0][1] += 1
        with self.assertRaises(ValidationError):
            validate_document(out)

    def test_render(self):
        self.s['affine']['latex'] = {'A0':'D'}
        for mode in ('numeric','mixed','symbolic'):
            tex = render(self.p, display_mode=mode, define_symbols=True)
            self.assertNotIn('smat',tex)
            self.assertIn('x_{3}',tex)
            if mode != 'numeric': self.assertIn('D = ',tex)
        out = r.make_rpt_document(self.p)
        tex = render(out, self.p, display_mode='symbolic')
        self.assertIn('X_{1,2}',tex)
        self.assertIn("$J=65$", tex)
        self.assertEqual(tex.count("% Constraint "), 65)


if __name__ == "__main__":
    unittest.main()
