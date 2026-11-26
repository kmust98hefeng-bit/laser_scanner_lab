"""Read or prepare P100S speed-loop settings with the drive disabled.

Without --apply, only inspect. The default apply profile restores PA5, PA6 and
PA42 to their factory readback values. The integral and proportional steps
remain available as explicit comparisons. This tool never enables or starts.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import struct
import uuid

from p100s_internal_speed import InternalDrive,stop
from p100s_jog import Journal,crc16,factory_pa_defaults,require_still

PARAMETERS=(1,2,4,5,6,7,8,21,22,23,24,40,41,42,53,95)
STEPS = ('factory', 'integral', 'proportional', 'proportional_300')
SPEED_LOOP_BOUNDS = {5: (150, 200, 300), 6: (75, 150)}


class TuningDrive(InternalDrive):
    def write(self,address,value):
        if address not in (*SPEED_LOOP_BOUNDS, 42):return super().write(address,value)
        if self.read(53)[0]!=0 or self.read(24)[0]!=0:
            raise RuntimeError('Speed-loop writes require disabled zero reference')
        sample = self.monitor()
        require_still(sample)
        if sample['outputs'] & 8:
            raise RuntimeError('Speed-loop writes require verified disabled output')
        if address == 42:return super().write(address,value)
        if value not in SPEED_LOOP_BOUNDS[address]:raise ValueError('Outside bounded speed-loop comparison')
        body=struct.pack('>BBHH',1,6,address,value)
        request=body+struct.pack('<H',crc16(body))
        if self.exchange(request)!=request or self.read(address)[0]!=value:
            raise RuntimeError('Speed-loop acknowledgement/readback mismatch')


def prepare(drive,log,apply=False,step='factory'):
    if step not in STEPS:raise ValueError('Unknown tuning comparison')
    result={'status':'started','motion_trigger_attempted':False,'enable_attempted':False}
    attempted = []
    preparation_started = False
    try:
        if drive.read(71,3)!=[1,96,0]:raise RuntimeError('Communication fingerprint mismatch')
        original={a:drive.read(a)[0] for a in PARAMETERS}
        baseline=drive.monitor()
        result.update(original_parameters=original,baseline=baseline)
        if not apply:result['status']='inspection_complete';return result
        require_still(baseline)
        result['comparison'] = step
        if step == 'factory':
            factory = factory_pa_defaults()
            target = {address: factory[address] for address in (42, 5, 6)}
            if all(original[a] == value for a, value in target.items()):
                result.update(status='factory_speed_loop_already_set', prepared_parameters=original)
                log.event('speed_tuning_preparation', **result)
                return result
            expected = {1: factory[1], 2: factory[2], 24: 0, 53: 0, 95: factory[95]}
            if (original[4] not in (0, 1) or baseline['mode'] != original[4] or baseline['outputs'] & 8
                    or any(original[a] not in allowed for a, allowed in SPEED_LOOP_BOUNDS.items())):
                raise RuntimeError('Factory tuning requires a disabled drive and a supported rollback profile')
            success = 'factory_speed_loop_staged_disabled'
        else:
            target_p = {'integral': 150, 'proportional': 200, 'proportional_300': 300}[step]
            expected = {1: 1, 2: 8028, 4: 1, 5: 200 if step == 'proportional_300' else 150,
                        6: 75 if step == 'integral' else 150, 7: 100, 8: 100, 21: 10, 23: 10,
                        24: 0, 40: 100, 41: 100, 53: 0, 95: 17}
            if baseline['mode'] != 1 or original[22] not in (1, 5):
                raise RuntimeError('Actual mode or speed source differs from comparison baseline')
            target = {42: 0, 6: 150, 22: 5} if step == 'integral' else {42: 0, 5: target_p, 22: 5}
            success = 'integral_150_staged_disabled' if step == 'integral' else f'proportional_{target_p}_staged_disabled'
        if any(original[a] != value for a, value in expected.items()) or original[42] not in (0, 500):
            raise RuntimeError('Original tuning baseline changed; no configuration writes allowed')
        if (drive.read(0x100,6)!=[1,2,3,4,0,0] or drive.read(0x10f,5)!=[0]*5
                or drive.read(0x11e,2)!=[0,0] or drive.read(0x126,8)!=[0]*8):
            raise RuntimeError('DI configuration differs from known baseline')
        preparation_started = True
        result['preparation_stop']=stop(drive,log)
        for address, value in target.items():
            if original[address] != value:
                attempted.append(address)
                drive.write(address, value)
        result['final_stop']=stop(drive,log)
        result['prepared_parameters']={a:drive.read(a)[0] for a in PARAMETERS}
        if result['prepared_parameters']!={**original, **target}:
            raise RuntimeError('Tuning configuration readback mismatch')
        result['status'] = success
    except Exception as exc:
        result.update(status='failed',error=str(exc))
        if preparation_started:
            try:
                result['cleanup_stop']=stop(drive,log)
                for a in reversed(attempted):drive.write(a,original[a])
                result['restored_parameters']={a:drive.read(a)[0] for a in PARAMETERS}
                if result['restored_parameters']!=original:raise RuntimeError('Rollback mismatch')
            except Exception as cleanup:result.update(status='cleanup_unverified',cleanup_error=str(cleanup))
    log.event('speed_tuning_preparation',**result)
    return result


def main():
    import serial
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM3');parser.add_argument('--apply',action='store_true')
    parser.add_argument('--step', choices=STEPS, default='factory')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/'results'/'turntable_tuning';root.mkdir(parents=True,exist_ok=True)
    key=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    log=Journal(root/(key+'.jsonl'));result={'status':'failed'}
    try:
        with serial.Serial(args.port,9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            result=prepare(TuningDrive(port,log),log,args.apply,args.step)
    except Exception as exc:result['error']=str(exc)
    finally:
        log.close();path=root/(key+'.json')
        result['port']=args.port;path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':result['status'],'error':result.get('error'),'report':str(path)},ensure_ascii=False))
    return 0 if result['status'] in ('inspection_complete', 'factory_speed_loop_already_set',
                                     'factory_speed_loop_staged_disabled', 'integral_150_staged_disabled',
                                     'proportional_200_staged_disabled', 'proportional_300_staged_disabled') else 1


if __name__=='__main__':raise SystemExit(main())
