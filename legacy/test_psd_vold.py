"""Run python -m unittest -v test_psd from the extracted directory.

python -m unittest -v test_psd
"""
import unittest
from copy import deepcopy
from pathlib import Path
from old.validate_conic_json_vold import load_problem, validate_document, ValidationError
from old.conic_json_to_latex_vold import render
from rpt_products import evaluate_lifted_affine, make_rpt_document, multiply_constraints

class PencilTests(unittest.TestCase):
    def setUp(self):
        self.p = load_problem(Path(__file__).with_name('conic_x_problem_notation_v2.json'))
        self.s = self.p['constraints'][-1]
        self.x = [2,3,5]
        self.X = [[a*b for b in self.x] for a in self.x]

    def test_original(self):
        validate_document(self.p)
        self.assertEqual(evaluate_lifted_affine(self.s['affine'], self.x, self.X),
                         [[4,3,5],[3,5,2],[5,2,7]])

    def test_unequal_dimensions(self):
        # K = 2, n = 1. The coefficient of X12 is 2*5 + 3*4.
        a = {'id':'a','cone':{'type':'positive_semidefinite','matrix_dim':1},
             'affine':{'output_dim':1,'A':[[[1]],[[2]],[[3]]]}}
        b = deepcopy(a)
        b.update(id='b', affine={'output_dim':1,'A':[[[2]],[[4]],[[5]]]})
        for out in multiply_constraints(a,b,2):
            self.assertEqual(evaluate_lifted_affine(out['affine'],[0,0],[[0,1],[1,0]]),[[24]])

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
        out = make_rpt_document(self.p)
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
        out = make_rpt_document(self.p)
        tex = render(out, self.p, display_mode='symbolic')
        self.assertIn('X_{1,2}',tex)
        self.assertIn('Here $J=65$',tex)
