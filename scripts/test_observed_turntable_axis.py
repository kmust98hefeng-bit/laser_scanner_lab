import copy
import unittest
import cv2
import numpy as np
from solve_observed_turntable_axis import fit_observed_axis


class ObservedAxisTests(unittest.TestCase):
    def setUp(self):
        self.axis=np.array([.02,.99,.1]);self.axis/=np.linalg.norm(self.axis)
        self.center=np.array([15.,22.,400.]);self.center-=self.axis*(self.axis@self.center)
        self.scale=2*np.pi/(200*131072)
        r0=cv2.Rodrigues(np.array([.2,-.3,.1]))[0];t0=np.array([30.,50.,350.])
        self.rows=[]
        for i in range(11):
            counts=-i*400000;motion=cv2.Rodrigues(self.axis*counts*self.scale)[0]
            self.rows.append({'frame_id':str(i),'role':'holdout' if i in (2,6,10) else 'fit',
                'motor_counts':counts,'rotation':motion@r0,
                'translation':self.center+motion@(t0-self.center)})

    def test_recovers_axis_and_encoder_scale(self):
        result=fit_observed_axis(self.rows)
        np.testing.assert_allclose(result['axis_camera'],self.axis,atol=1e-10)
        np.testing.assert_allclose(result['point_camera_mm'],self.center,atol=1e-8)
        self.assertAlmostEqual(result['encoder_angle_model']['motor_turns_per_optical_turn'],200,8)
        self.assertLess(max(r['translation_error_mm'] for r in result['frames']),1e-8)

    def test_heldout_translation_does_not_change_fit(self):
        first=fit_observed_axis(self.rows)
        changed=copy.deepcopy(self.rows);changed[6]['translation']+=np.array([10.,0.,0.])
        second=fit_observed_axis(changed)
        np.testing.assert_array_equal(first['point_camera_mm'],second['point_camera_mm'])
        self.assertAlmostEqual(second['frames'][6]['translation_error_mm'],10,8)

    def test_heldout_encoder_error_is_visible(self):
        first=fit_observed_axis(self.rows)
        changed=copy.deepcopy(self.rows);changed[6]['motor_counts']+=400000
        second=fit_observed_axis(changed)
        self.assertEqual(first['encoder_angle_model'],second['encoder_angle_model'])
        self.assertGreater(second['frames'][6]['rotation_error_deg'],5)

    def test_static_observations_rejected(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:r['rotation']=rows[0]['rotation']
        with self.assertRaises(ValueError):fit_observed_axis(rows)


if __name__=='__main__':unittest.main()
