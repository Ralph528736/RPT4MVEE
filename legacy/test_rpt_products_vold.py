"""Numerical regression tests for all basic cases and matrix alternatives.
Run with python -m unittest test_rpt_products_all (NumPy needed for tests only).

python -m unittest test_rpt_products_all -v
"""
import unittest
from pathlib import Path
import numpy as np
import old.rpt_products_vold as r
from old.validate_conic_json import load_problem


def original(c,x):
    f=c['affine']
    def ev(a): return np.array(a['A'])@x+np.array(a['b'])
    return ev(f) if 'A' in f else {k:ev(v) for k,v in f.items() if k!='output_dim'}


def flat(f):
    return np.concatenate(list(f.values())) if isinstance(f,dict) else f


def pack(a):
    return np.array([a[i,j] for j in range(len(a)) for i in range(j+1)])


def unpack(v,n):
    a=np.zeros((n,n)); k=0
    for j in range(n):
        for i in range(j+1): a[i,j]=a[j,i]=v[k]; k+=1
    return a


def arrow(q):
    t,u=q['t'][0],q['u']; a=np.eye(len(u)+1)*t; a[0,1:]=a[1:,0]=u; return a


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
            return [t*flat(b),s*flat(a),np.r_[t*s,np.kron(u,v)],pack(np.kron(arrow(a),arrow(b))),np.r_[t*s,up*vp]]
        if j==2: return [v*flat(a) for v in b['v']]+[t*flat(b),np.r_[t*b['v'],np.kron(u,b['w'])]]
        if j==3: return [b['b'][0]*flat(a),b['a'][0]*flat(a),t*flat(b)]
        return [pack(np.kron(arrow(a),unpack(b,3)))]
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
    return [pack(np.kron(unpack(a,3),unpack(b,3))),a*b]


def evaluate(c,x,X):
    f=c['affine']; ev=lambda a: np.array(r.evaluate_lifted_affine(a,x.tolist(),X.tolist()))
    return ev(f) if 'A' in f else np.concatenate([ev(v) for k,v in f.items() if k!='output_dim'])


class AllCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem=load_problem(Path(__file__).with_name('conic_problem_notation_v2.json'))

    def test_all_pairs(self):
        cs=self.problem['constraints']; rng=np.random.default_rng(42)
        for i,a in enumerate(cs):
            for j in range(i,len(cs)):
                with self.subTest(pair=(i,j)):
                    b=cs[j]; out=r.multiply_constraints(a,b,3)
                    for x in rng.normal(size=(4,3)):
                        want=expected(i,j,original(a,x),original(b,x))
                        self.assertEqual(len(out),len(want))
                        for c,y in zip(out,want):
                            np.testing.assert_allclose(evaluate(c,x,np.outer(x,x)),np.atleast_1d(y),atol=1e-10)
                            self.assertEqual(c['affine']['output_dim'],np.size(y))

    def test_affinity_and_dimensions(self):
        rng=np.random.default_rng(3); x,y=rng.normal(size=(2,3)); X,Y=rng.normal(size=(2,3,3)); X=X+X.T; Y=Y+Y.T
        for c in r.generate_rpt_constraints(self.problem):
            f=c['affine']; leaves=[f] if 'A' in f else [v for k,v in f.items() if k!='output_dim']
            for a in leaves:
                d=a['output_dim']; self.assertEqual(np.shape(a['A']),(d,3)); self.assertEqual(np.shape(a['b']),(d,))
                for t in a['X_terms']:
                    self.assertEqual(np.shape(t['pre']),(d,3)); self.assertEqual(np.shape(t['post']),(3,1))
            np.testing.assert_allclose(evaluate(c,.3*x+.7*y,.3*X+.7*Y),.3*evaluate(c,x,X)+.7*evaluate(c,y,Y),atol=1e-10)

    def test_counts(self):
        out=r.generate_rpt_constraints(self.problem)
        self.assertEqual(len(out),60); self.assertEqual(len({c['id'] for c in out}),60)
        self.assertEqual(len(r.generate_rpt_constraints(self.problem,include_alternatives=False)),57)
        self.assertEqual(len(r.generate_rpt_constraints(self.problem,include_self=False)),30)

if __name__=='__main__': unittest.main()
