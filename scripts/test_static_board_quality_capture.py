import hashlib,json,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import capture_static_board_quality as capture


class StaticCaptureCancellationTests(unittest.TestCase):
    def test_pre_cancel_never_loads_hardware(self):
        event=threading.Event();event.set()
        with tempfile.TemporaryDirectory() as temp,patch.object(capture,'ROOT',Path(temp)),patch.object(capture,'frozen_inputs',return_value={}),patch.object(capture,'load_sdk') as sdk:
            result=capture.main(['--scene-ready'],cancel_event=event)
            self.assertEqual(result['status'],'cancelled');sdk.assert_not_called()

    def run_mock_capture(self,temp,*,fault=None,cancel=True):
        event=threading.Event();nodes={'ExposureTime':8000.,'Gain':0.,'GammaEnable':True};writes=[]
        counts={'captures':0,'close':0,'finalize':0};events=[]
        window={'offset_px':[0,0],'size_px':[16,16],'max_size_px':[16,16]}
        if fault=='roi':window['offset_px']=[1,0]
        class Device:
            def MV_CC_SetFloatValue(self,k,v):nodes[k]=v;writes.append((k,v));return 0
            def MV_CC_SetBoolValue(self,k,v):
                if not (fault=='gamma' and v is True):nodes[k]=v
                writes.append((k,v));return 0
            def MV_CC_StopGrabbing(self):return 0
            def MV_CC_StartGrabbing(self):return 0
        class Camera:
            def __init__(self,*args):self.cam=Device();self.grabbing=True;self.opened=True;self.settings={};self.count=0;self.acquisition_window=window
            def __enter__(self):return self
            def close(self):
                counts['close']+=1;self.grabbing=False;self.opened=False
                return ['injected close failure'] if fault=='close' else []
            def capture(self,*args):
                self.count+=1;counts['captures']+=1
                return bytes([80])*256,{'width':16,'height':16,'frame_number':self.count,'acquisition_window':window}
        def finalize():counts['finalize']+=1;return 1 if fault=='finalize' else 0
        sdk=SimpleNamespace(MvCamera=SimpleNamespace(MV_CC_Initialize=lambda:0,MV_CC_Finalize=finalize))
        def progress(message):
            events.append(message)
            if cancel:event.set()
        with patch.object(capture,'ROOT',Path(temp)),patch.object(capture,'frozen_inputs',return_value={}),patch.object(capture,'load_sdk',return_value=sdk),patch.object(capture,'enumerate_devices',return_value=(None,[{'serial':'DB3020797','index':0}])),patch.object(capture,'TriggerCamera',Camera),patch.object(capture,'read_node',side_effect=lambda c,s,k,t:nodes.get(k,0)),patch.object(capture.time,'sleep'),patch('builtins.print'):
            result=capture.main(['--scene-ready','--sweep'],cancel_event=event,on_progress=progress)
        self.assertEqual(events[-1],{'phase':'finished','status':result['status'],'report_path':result['report_path']})
        report=json.loads(Path(result['report_path']).read_text())
        return result,report,nodes,writes,counts

    def test_between_frame_cancel_restores_exposure_and_gamma(self):
        with tempfile.TemporaryDirectory() as temp:
            result,report,nodes,writes,counts=self.run_mock_capture(temp)
            self.assertEqual(result['status'],'cancelled');self.assertEqual(len(report['frames']),1)
            self.assertEqual(nodes,{'ExposureTime':8000.,'Gain':0.,'GammaEnable':True})
            self.assertEqual(writes[-1],('GammaEnable',True))
            self.assertEqual(counts,{'captures':1,'close':1,'finalize':1})
            row=report['frames'][0]
            self.assertEqual(row['metadata_sha256'],hashlib.sha256(Path(row['path']).with_suffix('.json').read_bytes()).hexdigest())

    def test_cleanup_failure_overrides_cancel_and_success(self):
        for fault in ('close','finalize','gamma'):
            for cancel in (True,False):
                with self.subTest(fault=fault,cancel=cancel),tempfile.TemporaryDirectory() as temp:
                    result,report,_,_,counts=self.run_mock_capture(temp,fault=fault,cancel=cancel)
                    self.assertEqual(result['status'],'failed');self.assertEqual(report['status'],'failed')
                    self.assertTrue(report['cleanup_errors']);self.assertEqual(counts['close'],1);self.assertEqual(counts['finalize'],1)
                    self.assertGreater(len(report['frames']),0)

    def test_roi_rejected_before_any_frame_with_failure_report(self):
        with tempfile.TemporaryDirectory() as temp:
            result,report,_,_,counts=self.run_mock_capture(temp,fault='roi')
            self.assertEqual(result['status'],'failed');self.assertIn('full-frame',report['error'])
            self.assertEqual(counts,{'captures':0,'close':1,'finalize':1})


if __name__=='__main__':unittest.main()
