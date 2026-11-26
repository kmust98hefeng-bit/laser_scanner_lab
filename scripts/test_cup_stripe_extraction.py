import unittest
import numpy as np
from cup_stripe_extraction import extract_curved_stripes


class Tests(unittest.TestCase):
    def test_curved_centers_are_measured_not_straightened(self):
        yy,xx=np.mgrid[:450,:600]
        positive=lambda x:70+.5*x+.00015*(x-300)**2
        negative=lambda x:360-.5*x+.0001*(x-300)**2
        image=35+100*np.exp(-.5*((yy-positive(xx))/(2.5*np.sqrt(1+.5**2)))**2)
        image+=100*np.exp(-.5*((yy-negative(xx))/(2.5*np.sqrt(1+.5**2)))**2)
        result=extract_curved_stripes(np.clip(image,0,255).astype(np.uint8),roi=[0,0,600,450])
        for label,fn in [('image_slope_positive',positive),('image_slope_negative',negative)]:
            points=result[label]['pixels'][result[label]['accepted']]
            self.assertGreater(len(points),50)
            self.assertLess(np.percentile(abs(points[:,1]-fn(points[:,0])),95),.2)
        p=result['image_slope_positive']['pixels']
        linear=np.polyfit(p[:,0],p[:,1],1)
        self.assertGreater(np.std(p[:,1]-np.polyval(linear,p[:,0])),2)

    def test_untextured_frame_is_not_a_fake_cloud(self):
        with self.assertRaises(ValueError):
            extract_curved_stripes(np.full((450,600),40,np.uint8),roi=[0,0,600,450])


if __name__=='__main__':unittest.main()
