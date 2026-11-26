"""Camera-only stationary board probe/exposure staircase. Never accesses the stage."""
import argparse,hashlib,json,math,time
from pathlib import Path
import cv2,numpy as np
from hikrobot_capture import DEFAULT_IMPORT,TriggerCamera,check,enumerate_devices,load_sdk,save_frame
from laser_exposure_sweep import read_node
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT,run_id,utc_now,detect_board


class CaptureCancelled(Exception):
    pass


def require_full_frame(window, image_size=None):
    if (not isinstance(window,dict) or window.get('offset_px') != [0,0]
            or window.get('size_px') != window.get('max_size_px')
            or not isinstance(window.get('size_px'),list) or len(window['size_px']) != 2
            or any(type(v) is not int or v <= 0 for v in window['size_px'])):
        raise ValueError('Static calibration validation requires verified full-frame acquisition with zero offset')
    if image_size is not None and list(image_size) != window['size_px']:
        raise ValueError('Frame dimensions differ from full-frame window readback')


def main(argv=None,cancel_event=None,on_progress=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene-ready',action='store_true');p.add_argument('--sweep',action='store_true');args=p.parse_args(argv)
    if not args.scene_ready:p.error('Stationary board and two constant lasers must be confirmed')
    inputs=frozen_inputs();out=ROOT/'captures/board_quality'/(run_id()+('_sweep' if args.sweep else '_probe'));out.mkdir(parents=True)
    sequence=[8000,2000,4000,8000,12000,16000,8000] if args.sweep else [8000]
    repeats=5 if args.sweep else 1
    report={'status':'started','created_utc':utc_now(),'inputs':inputs,'exposure_sequence_us':sequence,'repeats_per_step':repeats,'frames':[],
            'operator_confirmed_stationary_board_and_two_lasers':True,'motion_commands':0,'settings_policy':'Camera RAM only; restore documented 8000us/0dB and original GammaEnable; no UserSet save.'}
    sdk=None;initialized=False;cam=None;gamma=None
    def cancellation_check():
        if cancel_event is not None and cancel_event.is_set():raise CaptureCancelled('Static capture cancelled between frames')
    def progress(message):
        print(message,flush=True)
        if on_progress is not None:on_progress(message)
    print(out,flush=True)
    try:
        cancellation_check()
        sdk=load_sdk(DEFAULT_IMPORT)
        if hasattr(sdk.MvCamera,'MV_CC_Initialize'):check(sdk.MvCamera.MV_CC_Initialize(),'Initialize');initialized=True
        devices,descriptions=enumerate_devices(sdk,'gige');matches=[v for v in descriptions if v['serial']=='DB3020797']
        if len(matches)!=1:raise RuntimeError('Calibrated camera not found uniquely')
        cam=TriggerCamera(sdk,devices,matches[0]['index'],8000,0)
        cam.__enter__()
        if cam.opened:
            require_full_frame(cam.acquisition_window)
            report['acquisition_window']=cam.acquisition_window
            gamma=read_node(cam.cam,sdk,'GammaEnable','bool');report['gamma_before']=gamma
            if not isinstance(gamma,bool):raise RuntimeError('GammaEnable readback unavailable; controlled exposure comparison requires known gamma')
            if isinstance(gamma,bool):
                check(cam.cam.MV_CC_StopGrabbing(),'Stop before gamma');cam.grabbing=False
                check(cam.cam.MV_CC_SetBoolValue('GammaEnable',False),'Disable gamma')
                check(cam.cam.MV_CC_StartGrabbing(),'Start');cam.grabbing=True
            report['fixed_nodes']={k:read_node(cam.cam,sdk,k,t) for k,t in [('GammaEnable','bool'),('Gamma','float'),('Gain','float'),('ExposureAuto','enum'),('GainAuto','enum'),('BlackLevel','int')]}
            if report['fixed_nodes']['GammaEnable'] is not False:raise RuntimeError('Gamma disable readback failed')
            for step,exp in enumerate(sequence):
                cancellation_check()
                check(cam.cam.MV_CC_SetFloatValue('ExposureTime',exp),'Set exposure');actual=read_node(cam.cam,sdk,'ExposureTime','float')
                if type(actual) not in (float,int) or not math.isfinite(actual) or abs(actual-exp)>max(.1,exp*.01):raise RuntimeError('Exposure readback failed')
                cam.settings['ExposureTime']=actual;time.sleep(.2)
                for repeat in range(repeats+1):
                    cancellation_check()
                    pixels,meta=cam.capture(max(5000,math.ceil(exp/1000)+3000));image=np.frombuffer(pixels,np.uint8).reshape(meta['height'],meta['width'])
                    require_full_frame(meta.get('acquisition_window'),[meta['width'],meta['height']])
                    if meta['acquisition_window'] != report['acquisition_window']:raise RuntimeError('Acquisition window changed during capture')
                    role='settling' if repeat==0 else 'measurement';path=out/f'step_{step:02d}_exp_{exp}_rep_{repeat:02d}.png'
                    meta.update(camera=matches[0],step=step,repeat=repeat,role=role,exposure_us=actual,laser_state='both_on_operator_confirmed',stage_state='stationary_operator_confirmed_no_motion_command')
                    save_frame(pixels,meta,path)
                    row={'path':str(path),'sha256':meta['image_sha256'],'metadata_sha256':hashlib.sha256(path.with_suffix('.json').read_bytes()).hexdigest(),'step':step,'repeat':repeat,'role':role,'exposure_us':actual,'max_gray':int(image.max()),'saturated_pixels':int((image>=254).sum())}
                    report['frames'].append(row);progress(f'Saved {path.name}')
                    if not args.sweep and role=='measurement':
                        board=detect_board(image,11,8);row['board']=board
                        cv2.imwrite(str(out/'preview.jpg'),cv2.resize(image,(1224,1024)))
                        print('Board found: '+str(board['found']),flush=True)
        else:raise RuntimeError('Camera did not open')
        report['status']='captured';report['inputs_after']=frozen_inputs()
    except CaptureCancelled as exc:
        report.update(status='cancelled',error=str(exc))
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
    finally:
        cleanup_errors=[]
        def attempt(label,operation):
            try:return operation()
            except BaseException as exc:cleanup_errors.append(f'{label}: {exc!r}')
        if cam is not None:
            if cam.opened:
                attempt('restore exposure',lambda:check(cam.cam.MV_CC_SetFloatValue('ExposureTime',8000),'Restore exposure'))
                attempt('restore gain',lambda:check(cam.cam.MV_CC_SetFloatValue('Gain',0),'Restore gain'))
                if isinstance(gamma,bool):
                    if cam.grabbing:
                        def stop_grabbing():
                            check(cam.cam.MV_CC_StopGrabbing(),'Stop before gamma restore');cam.grabbing=False
                        attempt('stop for gamma restoration',stop_grabbing)
                    attempt('restore gamma',lambda:check(cam.cam.MV_CC_SetBoolValue('GammaEnable',gamma),'Restore gamma'))
                def verify_restoration():
                    values=report['restored']={k:read_node(cam.cam,sdk,k,t) for k,t in [('ExposureTime','float'),('Gain','float'),('GammaEnable','bool')]}
                    if (any(type(values[k]) not in (float,int) or not math.isfinite(values[k]) for k in ('ExposureTime','Gain'))
                            or abs(values['ExposureTime']-8000)>.1 or abs(values['Gain'])>.01
                            or (isinstance(gamma,bool) and values['GammaEnable'] is not gamma)):
                        raise RuntimeError('Camera restoration readback failed')
                attempt('verify restoration',verify_restoration)
            close_errors=attempt('camera close',cam.close)
            if close_errors:cleanup_errors.extend(str(v) for v in close_errors)
        if initialized:attempt('SDK finalize',lambda:check(sdk.MvCamera.MV_CC_Finalize(),'Finalize'))
        if cleanup_errors:
            report.update(status='failed',cleanup_errors=cleanup_errors)
            report.setdefault('error','Camera cleanup failed; inspect cleanup_errors')
        report['finished_utc']=utc_now();(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if on_progress is not None:
            try:on_progress({'phase':'finished','status':report['status'],'report_path':str(out/'report.json')})
            except Exception:pass  # Logging failure cannot hide the persisted hardware result.
    return {'status':report['status'],'output_directory':str(out),'report_path':str(out/'report.json')}


if __name__=='__main__':
    result=main();print(json.dumps(result),flush=True)
    raise SystemExit(1 if result['status']=='failed' else 130 if result['status']=='cancelled' else 0)
