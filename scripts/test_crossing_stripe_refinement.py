import unittest
import numpy as np
from crossing_stripe_refinement import patch_measurement,measured_intersection,separation_rule,closure_diagnostic


class CrossingTests(unittest.TestCase):
    def image(self,slopes=(.5,-.5),amplitudes=(80,70),widths=(1.5,2.5),noise=.2):
        y,x=np.mgrid[:101,:101];X=x-50;Y=y-50
        z=30+.05*X+.03*Y
        for j,(m,a,s) in enumerate(zip(slopes,amplitudes,widths)):
            z=z+a*(1+.1*X/25)*np.exp(-.5*((Y-(.35 if j==0 else -.25)-m*X-.0005*X*X)/(s*np.sqrt(1+m*m)))**2)
        return np.clip(z+np.random.default_rng(9).normal(0,noise,z.shape),0,255).astype(np.float32)
    def test_two_ridges_measured_including_intersection(self):
        r=patch_measurement(self.image(),[50.,50.],[0,0],[.5,-.5],[0,0],[1.5,2.5],[80,70])
        self.assertEqual(r['accepted'],[True,True],r['reasons'])
        np.testing.assert_allclose(np.array(r['pixels'])[:,1],[50.35,49.75],atol=.06)
        cross=measured_intersection(r);self.assertIsNotNone(cross)
        self.assertLess(np.linalg.norm(np.array(cross['pixel'])-[49.4,50.05018]),.1)
    def test_saturation_and_missing_branch_do_not_fill(self):
        for amps in ((220,210),(80,0)):
            r=patch_measurement(self.image(amplitudes=amps),[50.,50.],[0,0],[.5,-.5],[0,0],[1.5,2.5],[80,70])
            self.assertFalse(all(r['accepted']),r)
    def test_radiometric_knots_preserve_measured_centers(self):
        r=patch_measurement(self.image(),[50.,50.],[0,0],[.5,-.5],[0,0],[1.5,2.5],[80,70],amplitude_model='knots')
        self.assertEqual(r['accepted'],[True,True],r['reasons'])
        np.testing.assert_allclose(np.array(r['pixels'])[:,1],[50.35,49.75],atol=.06)
    def test_extra_stripe_and_saturation_still_rejected_with_knots(self):
        y,x=np.mgrid[:101,:101]
        for image in (self.image(amplitudes=(220,210)),self.image()+65*np.exp(-.5*((x-53)/1.5)**2)):
            r=patch_measurement(image,[50.,50.],[0,0],[.5,-.5],[0,0],[1.5,2.5],[80,70],amplitude_model='knots')
            self.assertFalse(all(r['accepted']),r)
    def test_acute_angle_rejected_and_width_rule_adapts(self):
        r=patch_measurement(self.image(slopes=(.5,.52)),[50.,50.],[0,0],[.5,.52],[0,0],[2,2],[80,70])
        self.assertEqual(r['accepted'],[False,False])
        self.assertGreater(separation_rule([.5,-.5],[3,3])['overlap_arm_extent_px'],separation_rule([.5,-.5],[1,1])['overlap_arm_extent_px'])
    def test_geometric_constraint_closes_by_construction_only(self):
        K=np.array([[1000.,0,500],[0,1000,400],[0,0,1]]);planes=[np.array([.5,.8,.1,-50.]),np.array([-.5,.8,.1,-49.])]
        r=closure_diagnostic([510.,450.],np.eye(2)*.01,K,np.zeros(5),planes)
        self.assertGreater(abs(r['free_signed_z_gap_mm']),1)
        self.assertLess(abs(r['hard_signed_z_gap_mm']),1e-8)
        self.assertFalse(r['constraint_used_in_pointcloud'])
        self.assertGreater(r['hard_constraint_required_pixel_shift'],r['soft_pixel_shift'])


if __name__=='__main__':unittest.main()
