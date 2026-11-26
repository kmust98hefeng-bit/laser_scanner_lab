import unittest
import cv2,numpy as np
from laser_profile_quality import analyze_section,refine_quality,propagate_center_uncertainty


class AdaptiveQualityTests(unittest.TestCase):
    def test_width_and_curved_background(self):
        rng=np.random.default_rng(31);x=np.arange(-18,18.01,.5)
        for sigma in (.9,1.5,3.,4.5):
            y=35+.3*x+.045*x*x+90*np.exp(-.5*((x-.37)/sigma)**2)+rng.normal(0,.2,len(x))
            r=analyze_section(x,y)
            self.assertTrue(r['accepted'],r)
            self.assertLess(abs(r['offset_px']-.37),.06)
            self.assertGreater(r['u_center_proxy_px'],0)

    def test_multi_peak_low_snr_and_saturation(self):
        x=np.arange(-18,18.01,.5)
        y=25+80*np.exp(-.5*((x+2.5)/1.1)**2)+55*np.exp(-.5*((x-2.5)/1.1)**2)
        r=analyze_section(x,y)
        self.assertFalse(r['accepted']);self.assertTrue(set(r['reasons'])&{'multiple_peaks','profile_model_mismatch','asymmetric_profile'})
        r=analyze_section(x,30+7*np.exp(-.5*(x/2)**2))
        self.assertIn('low_contrast',r['reasons'])
        r=analyze_section(x,np.minimum(255,30+270*np.exp(-.5*(x/2)**2)))
        self.assertIn('saturated',r['reasons'])

    def test_curved_center_is_not_flattened(self):
        yy,xx=np.mgrid[:200,:220];center=80+.0015*(xx-100)**2
        im=np.rint(30+90*np.exp(-.5*((yy-center)/2.2)**2)).astype(np.uint8)
        x=np.arange(30,190,6);seeds=np.c_[x,80+.0015*(x-100)**2+.4]
        r=refine_quality(im,{'curve':seeds})['curve'];good=r['accepted'];uv=r['pixels'][good]
        self.assertGreater(good.mean(),.9)
        self.assertLess(np.quantile(abs(uv[:,1]-(80+.0015*(uv[:,0]-100)**2)),.95),.1)
        self.assertGreater(np.ptp(uv[:,1]),8)

    def test_conditional_xyz_covariance_matches_monte_carlo(self):
        rng=np.random.default_rng(8);K=np.array([[3500.,0,1200],[0,3500,1000],[0,0,1]]);D=np.array([-.05,.1,.001,0,0])
        plane=np.array([.6,.8,.1,-50.]);uv=np.array([[1350.,1100.]]);normal=np.array([[.8,.6]]);u=np.array([.04])
        r=propagate_center_uncertainty(uv,normal,u,K,D,plane)
        pixels=uv+rng.normal(0,u[0],(10000,1))*normal
        rays=cv2.undistortPoints(pixels[:,None,:],K,D).reshape(-1,2);rays=np.c_[rays,np.ones(len(rays))];xyz=rays*(-plane[3]/(rays@plane[:3]))[:,None]
        empirical=np.cov(xyz.T);np.testing.assert_allclose(empirical,r['covariance_xyz_conditional_mm2'][0],rtol=.04,atol=1e-8)


if __name__=='__main__':unittest.main()
