import unittest
import numpy as np
from laser_profile_refinement import fit_profile,refine_stripes


class ProfileTests(unittest.TestCase):
    def test_subpixel_center_with_background_and_noise(self):
        rng=np.random.default_rng(41);x=np.arange(-12,12.1,.5)
        for mu in (-2.7,.37,2.2):
            y=30+.3*x+70*np.exp(-.5*((x-mu)/3.4)**2)+rng.normal(0,.25,len(x))
            r=fit_profile(x,y)
            self.assertTrue(r['accepted'],r)
            self.assertLess(abs(r['offset_px']-mu),.06)

    def test_low_contrast_and_distorted_profiles_are_flagged(self):
        x=np.arange(-12,12.1,.5)
        r=fit_profile(x,30+12*np.exp(-.5*(x/3.4)**2))
        self.assertIn('low_contrast',r['reasons'])
        y=30+65*np.exp(-.5*((x+3)/2)**2)+55*np.exp(-.5*((x-4)/1.5)**2)
        r=fit_profile(x,y)
        self.assertFalse(r['accepted'])
        self.assertIn('non_gaussian_profile',r['reasons'])

    def test_saturation_rejected(self):
        x=np.arange(-12,12.1,.5);y=np.minimum(255,40+240*np.exp(-.5*(x/3.4)**2))
        self.assertIn('saturated',fit_profile(x,y)['reasons'])

    def test_refinement_preserves_curved_centerline(self):
        yy,xx=np.mgrid[:200,:220];line=100+1.2*np.sin(xx/35)
        image=np.rint(30+70*np.exp(-.5*((yy-line)/3.4)**2)).astype(np.uint8)
        x=np.arange(30,190,5);seeds=np.column_stack([x,np.full(len(x),100)])
        result=refine_stripes(image,{'test':seeds})['test']
        self.assertTrue(result['accepted'].all())
        self.assertLess(np.max(abs(result['pixels'][:,1]-(100+1.2*np.sin(x/35)))),.1)
        self.assertGreater(np.ptp(result['pixels'][:,1]),2)


if __name__=='__main__':unittest.main()
