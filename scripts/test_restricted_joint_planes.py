"""Numerical recovery and trust-region checks for offline plane candidates."""
import unittest
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from fit_restricted_joint_planes import decode, gaps


class RestrictedPlaneTests(unittest.TestCase):
    def setUp(self):
        self.base=np.array([[-.52,.84,.15,-45.],[.60,.80,.09,-50.]])
        self.base/=np.linalg.norm(self.base[:,:3],axis=1)[:,None]
        self.pivots=[];self.bases=[]
        for p in self.base:
            c=np.array([0.,0.,400.]);c-=p[:3]*(p[:3]@c+p[3])
            self.pivots.append(c);self.bases.append(null_space(p[:3][None,:]))

    def test_identity_and_corner_bounds(self):
        np.testing.assert_allclose(decode(np.zeros(6),self.base,self.pivots,self.bases),self.base,atol=1e-12)
        for sign in (-1,1):
            ps=decode(np.full(6,sign),self.base,self.pivots,self.bases)
            for j,p in enumerate(ps):
                self.assertLessEqual(np.degrees(np.arccos(np.clip(p[:3]@self.base[j,:3],-1,1))),.10000001)
                displacement=(p[:3]-self.base[j,:3])@self.pivots[j]+p[3]-self.base[j,3]
                self.assertAlmostEqual(displacement,sign*.1,places=10)
                self.assertAlmostEqual(np.linalg.norm(p[:3]),1.,places=12)

    def test_recover_known_planes_from_incidence_and_crossings(self):
        truth_x=np.array([.18,-.23,.11,-.12,.21,-.09])
        truth=decode(truth_x,self.base,self.pivots,self.bases);clouds=[]
        rng=np.random.default_rng(8)
        for p,pivot in zip(truth,self.pivots):
            c=pivot-p[:3]*(p[:3]@pivot+p[3]);b=null_space(p[:3][None,:])
            clouds.append(c+rng.uniform(-60,60,(300,2))@b.T)
        A=truth[:,:3];origin=A.T@np.linalg.solve(A@A.T,-truth[:,3]);direction=np.cross(*A);direction/=np.linalg.norm(direction)
        points=origin+np.linspace(-50,50,20)[:,None]*direction
        rays=points/points[:,2,None]
        self.assertLess(np.max(abs(gaps(rays,truth))),1e-9)
        def residual(x):
            ps=decode(x,self.base,self.pivots,self.bases)
            return np.r_[*[c@p[:3]+p[3] for c,p in zip(clouds,ps)],gaps(rays,ps)]
        fit=least_squares(residual,np.zeros(6),bounds=(-np.ones(6),np.ones(6)),gtol=1e-12,ftol=1e-12,xtol=1e-12)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x,truth_x,rtol=0,atol=1e-7)


if __name__=='__main__':unittest.main()
