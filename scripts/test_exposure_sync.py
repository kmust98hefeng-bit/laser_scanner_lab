"""Synthetic clock/event checks; no hardware or image processing."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from cup_time_alignment import sync_data


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.directory=Path(self.temp.name)
        f=100_000_000
        self.clock={'frequency_hz':f,'latches':[],'events':[]}
        self.frames=[]
        for i in range(3):
            start=10+i*.1
            for dt in (-.01,.02):
                ticks=round((start+dt)*f)
                self.clock['latches'].append({'ticks':ticks,
                    'command_start_qpc_ns':round((start+dt+990-.0005)*1e9),
                    'command_end_qpc_ns':round((start+dt+990+.0005)*1e9)})
            self.clock['events'].extend([
                {'name':'ExposureStart','ticks':round(start*f)+30},
                {'name':'ExposureEnd','ticks':round((start+.00849)*f)+30}])
            self.frames.append({'frame_number':i+1,'device_timestamp_ticks':round(start*f),
                                'settings_readback':{'ExposureTime':8000},
                                'received_perf_counter_ns':round((start+990+.1)*1e9)})
        self.source={'capture_dir':str(self.directory),'encoder_timing_samples':[
            {'encoder_phase':phase,'request_wire_end_estimate_ns':(1000+i*.1)*1e9,
             'reply_start_latest_ns':(1000+i*.1+.003)*1e9}
            for i,phase in enumerate((131070,3,9))]}

    def tearDown(self):self.temp.cleanup()

    def run_sync(self):
        (self.directory/'camera_report.json').write_text(json.dumps({'status':'captured','frames':self.frames}))
        (self.directory/'exposure_clock.json').write_text(json.dumps(self.clock))
        return sync_data(self.source)

    def test_exposure_midpoint_and_encoder_wrap(self):
        _,ft,_,counts,_=self.run_sync()
        np.testing.assert_allclose(ft,[1000.0040003,1000.1040003,1000.2040003],rtol=0,atol=1e-7)
        np.testing.assert_array_equal(counts,[0,5,11])

    def test_transport_delay_does_not_change_exposure_time(self):
        first=self.run_sync()[1]
        for frame in self.frames:frame['received_perf_counter_ns']+=50_000_000
        np.testing.assert_array_equal(first,self.run_sync()[1])

    def test_missing_event_rejected(self):
        self.clock['events'].pop(0)
        with self.assertRaisesRegex(ValueError,'event match'):self.run_sync()

    def test_bad_wire_bracket_rejected(self):
        self.source['encoder_timing_samples'][0]['reply_start_latest_ns']=0
        with self.assertRaisesRegex(ValueError,'wire-time'):self.run_sync()


if __name__=='__main__':unittest.main()
