"""Offline identity/coordinate/repeatability checks; no camera or calibration replay."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
from analyze_static_board_quality import load_verified_image,repeatability


class StaticAnalysisTests(unittest.TestCase):
    def fixture(self,directory):
        path=Path(directory)/'image.png';cv2.imwrite(str(path),np.full((16,20),80,np.uint8))
        window={'offset_px':[0,0],'size_px':[20,16],'max_size_px':[20,16]}
        row={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'step':0,'repeat':1,'role':'measurement','exposure_us':8000}
        meta={**{k:row[k] for k in ('step','repeat','role','exposure_us')},'image_sha256':row['sha256'],
              'camera':{'serial':'DB3020797'},'width':20,'height':16,'acquisition_window':window}
        self.write_meta(path,row,meta)
        return path,row,meta,window

    def write_meta(self,path,row,meta):
        payload=json.dumps(meta).encode();path.with_suffix('.json').write_bytes(payload)
        row['metadata_sha256']=hashlib.sha256(payload).hexdigest()

    def test_verified_full_frame_loads(self):
        with tempfile.TemporaryDirectory() as temp:
            _,row,_,window=self.fixture(temp)
            self.assertEqual(load_verified_image(row,window,[20,16]).shape,(16,20))

    def test_modified_sidecar_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path,row,meta,window=self.fixture(temp);meta['width']=19
            path.with_suffix('.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'sidecar'):load_verified_image(row,window,[20,16])

    def test_rejects_roi_wrong_shape_or_frame_association(self):
        for fault in ('roi','shape','association','missing_hash'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as temp:
                path,row,meta,window=self.fixture(temp)
                if fault=='roi':meta['acquisition_window']['offset_px']=[1,0]
                if fault=='association':meta['step']=1
                self.write_meta(path,row,meta)
                if fault=='missing_hash':row.pop('metadata_sha256')
                with self.assertRaises(ValueError):load_verified_image(row,window,[21,16] if fault=='shape' else [20,16])

    def test_single_image_has_no_repeatability_claim(self):
        result=repeatability(np.array([[1.,2.]]),np.array([True,True]))
        self.assertEqual(result,{'status':'unavailable','reason':'insufficient_repeats','n_frames':1})

    def test_repeats_measure_actual_variation(self):
        result=repeatability(np.array([[1.,2.],[3.,4.]]),np.array([True,True]))
        self.assertEqual(result['status'],'available');self.assertEqual(result['n_frames'],2)
        self.assertAlmostEqual(result['rms'],1.)

    def test_no_common_support_has_no_repeatability_claim(self):
        result=repeatability(np.array([[1.],[3.]]),np.array([False]))
        self.assertEqual(result['status'],'unavailable');self.assertEqual(result['reason'],'no_common_points')


if __name__=='__main__':unittest.main()
