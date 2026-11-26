"""Bounded lossless PGM streaming in the camera process, separate from motion."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import queue
import shutil
import threading
import time
from camera_exposure_clock import ExposureClock
from hikrobot_capture import DEFAULT_IMPORT,TriggerCamera,check,enumerate_devices,load_sdk


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def save_pgm(pixels,meta,path):
    meta['save_started_qpc_ns']=time.perf_counter_ns()
    header=f"P5\n{meta['width']} {meta['height']}\n255\n".encode('ascii')
    digest=hashlib.sha256(header);digest.update(pixels)
    with path.open('xb') as stream:
        stream.write(header);stream.write(pixels)
    meta['image_sha256']=digest.hexdigest()
    meta['image_write_closed_qpc_ns']=time.perf_counter_ns()
    with path.with_suffix('.json').open('x',encoding='utf-8') as stream:
        json.dump(meta,stream,indent=2)


def camera_stream_worker(directory,ready,start,stop_capture,stopped,done,cancel,heartbeat,synchronized=True,limits=None):
    directory=Path(directory)
    limits=limits or {'max_frames':1400,'max_capture_seconds':123,'required_free_bytes':8*1024**3}
    report={'status':'starting','frames':[],'errors':[],'image_format':'lossless PGM Mono8',
            'max_queue_frames':8,'max_total_frames':limits['max_frames'],'capture_limits':limits,
            'observed_queue_high_watermark':0}
    channel=queue.Queue(maxsize=8);clock=None;sdk=None;initialized=False;count=0
    def writer():
        while True:
            item=channel.get()
            try:
                if item is None:return
                index,pixels,meta=item
                path=directory/f'frame_{index:05d}.pgm'
                save_pgm(pixels,meta,path)
                report['frames'].append({'image':str(path),**meta})
                write_json(directory/'save_progress.json',{'saved_frames':len(report['frames']),
                    'last_frame_number':meta['frame_number'],'last_save_qpc_ns':time.perf_counter_ns()})
            except Exception as exc:
                report['errors'].append(repr(exc));cancel.set()
            finally:
                channel.task_done()
    thread=threading.Thread(target=writer,daemon=True);thread.start()
    try:
        if shutil.disk_usage(directory).free<limits['required_free_bytes']:raise RuntimeError('Insufficient free storage for bounded raw stream')
        sdk=load_sdk(DEFAULT_IMPORT);initialize=getattr(sdk.MvCamera,'MV_CC_Initialize',None)
        if initialize:check(initialize(),'Initialize');initialized=True
        devices,descriptions=enumerate_devices(sdk,'gige')
        matches=[d for d in descriptions if d['serial']=='DB3020797']
        if len(matches)!=1:raise RuntimeError('Expected calibrated camera')
        with ExitStack() as resources:
            camera=resources.enter_context(TriggerCamera(sdk,devices,matches[0]['index'],8000,0))
            if (camera.acquisition_window.get('size_px')!=[2448,2048]
                or camera.acquisition_window.get('offset_px')!=[0,0]
                or camera.settings['ExposureTime']!=8000 or camera.settings['Gain']!=0):
                raise RuntimeError('Unexpected full-sensor camera configuration')
            clock=ExposureClock(camera);resources.callback(clock.close);clock.open()
            def capture(phase):
                nonlocal count
                if count>=limits['max_frames']:raise RuntimeError('Bounded frame budget exhausted')
                clock.latch();pixels,meta=camera.capture(1200);clock.latch()
                meta.update(capture_phase=phase,camera=matches[0],table_angle_deg=None,
                    timing_status='exposure event and clock latch records stored separately')
                try:channel.put_nowait((count,pixels,meta))
                except queue.Full:raise RuntimeError('Disk writer cannot keep up; stop rather than lose frames')
                report['observed_queue_high_watermark']=max(report['observed_queue_high_watermark'],channel.qsize())
                count+=1;heartbeat.value=time.perf_counter()
                if cancel.is_set():raise RuntimeError('Writer/capture cancellation')
            for _ in range(3):capture('before')
            # All initial images must be committed before permitting motion.
            deadline=time.perf_counter()+5
            while len(report['frames'])<3:
                if cancel.is_set() or time.perf_counter()>deadline:raise RuntimeError('Initial raw save did not complete')
                time.sleep(.02)
            ready.set();deadline=time.perf_counter()+90
            while not start.wait(.05):
                if stop_capture.is_set() or cancel.is_set():break
                if time.perf_counter()>deadline:raise RuntimeError('Start handshake timed out')
            capture_started=time.perf_counter()
            if start.is_set() and not stop_capture.is_set() and not cancel.is_set():
                while not stop_capture.is_set() and not cancel.is_set():
                    if time.perf_counter()-capture_started>limits['max_capture_seconds']:raise RuntimeError('Camera continuous trial deadline')
                    capture('during_trial')
            if not done.wait(30):raise RuntimeError('Motion completion handshake timed out')
            if stopped.is_set():
                for _ in range(3):capture('after_verified_stop')
            report['status']='captured'
    except BaseException as exc:
        report.update(status='failed');report['errors'].append(repr(exc));cancel.set()
    finally:
        if clock and hasattr(clock,'frequency_hz'):
            write_json(directory/'exposure_clock.json',clock.data())
        if sdk and initialized:
            finalize=getattr(sdk.MvCamera,'MV_CC_Finalize',None)
            if finalize:
                try:check(finalize(),'Finalize')
                except Exception as exc:report['errors'].append(repr(exc));cancel.set()
        try:channel.put(None,timeout=10)
        except queue.Full:report['errors'].append('Disk writer queue did not drain');cancel.set()
        thread.join(30)
        if thread.is_alive():report['errors'].append('Disk writer did not finish');cancel.set()
        report['captured_frame_count']=count
        if report['errors'] or len(report['frames'])!=count:report['status']='failed'
        write_json(directory/'camera_report.json',report)
