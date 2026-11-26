"""Zero-reference virtual SON comparison, YX manual PDF80-81. No motion writes.

Default is read-only. --execute permits 1..3 short enable/disable cycles via
additive virtual DI, with PA53 remaining0. Requires verified communication,
known input/output mapping and the current recorded tuning baseline.
This is a diagnostic comparison, not stable-motion acceptance.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import struct
import time
import uuid

from p100s_jog import Journal,RtuDrive,crc16,require_still

MODE,STATE,FUNCTION=0x11e,0x11f,0x126
PARAMETERS=(1,2,4,5,6,22,23,24,42,53,MODE,STATE,FUNCTION)


def write_request(address,value):
    allowed={22:(1,5),24:(0,),53:(0,),0x111:(0,),MODE:(0,2),STATE:(0,1),FUNCTION:(0,1)}
    if address not in allowed or value not in allowed[address]:
        raise ValueError('Outside zero-reference virtual SON bounds')
    body=struct.pack('>BBHH',1,6,address,value)
    return body+struct.pack('<H',crc16(body))


class SonDrive(RtuDrive):
    stop_writes=RtuDrive.stop_writes|{(STATE,0),(24,0)}
    def write(self,address,value):
        request=write_request(address,value)
        if self.exchange(request)!=request or self.read(address)[0]!=value:
            raise RuntimeError('Virtual SON write acknowledgement/readback mismatch')


def stop_zero(drive,log):
    failed=[]
    # PA53=0 alone does NOT cancel virtual SON. Remove the virtual input first.
    for address in (STATE,53,24,0x111):
        for attempt in range(2):
            try:drive.write(address,0);break
            except Exception as exc:log.event('stop_write_error',address=address,attempt=attempt,error=str(exc))
        else:failed.append(address)
    if failed:raise RuntimeError('STOP UNVERIFIED; physical emergency stop required: '+repr(failed))
    samples=[];deadline=time.monotonic()+1.5
    while len(samples)<3 and time.monotonic()<deadline:
        sample=drive.monitor();require_still(sample)
        if sample['inputs']==0 and sample['outputs']==18:samples.append(sample)
        else:samples.clear()
        time.sleep(.1)
    if len(samples)!=3:raise RuntimeError('Virtual SON did not return to disabled baseline')
    controls={a:drive.read(a)[0] for a in (STATE,53,24,0x111)}
    if any(controls.values()):raise RuntimeError('Virtual SON stop readback changed')
    return {'confirmed':True,'samples':samples,'control_readback':controls}


def run(drive,log,execute=False,cycles=1):
    if type(cycles) is not int or not 1<=cycles<=3:raise ValueError('Cycles must be1..3')
    result={'status':'started','nonzero_reference_sent':False,'pa53_force_enable_sent':False,
            'virtual_enable_attempted':False,'cycles':[]}
    touched=False
    try:
        if drive.read(71,3)!=[1,96,0]:raise RuntimeError('Communication fingerprint mismatch')
        original={a:drive.read(a)[0] for a in PARAMETERS}
        physical=drive.read(0x100,6);forced=drive.read(0x10f,5)
        virtual=drive.read(FUNCTION,8);outputs=drive.read(0x114,5)
        baseline=drive.monitor()
        result.update(original_parameters=original,physical_di=physical,forced_inputs=forced,
                      virtual_functions=virtual,output_functions=outputs,baseline=baseline)
        if not execute:result['status']='inspection_complete';return result
        require_still(baseline)
        expected={1:1,2:8028,4:1,5:300,6:150,23:10,24:0,42:0,53:0,MODE:0,STATE:0,FUNCTION:0}
        if any(original[a]!=v for a,v in expected.items()) or original[22] not in (1,5):
            raise RuntimeError('Recorded zero-reference tuning baseline changed')
        if (physical!=[1,2,3,4,0,0] or forced!=[0]*5 or virtual!=[0]*8
                or outputs!=[18,3,5,8,18] or baseline['mode']!=1
                or baseline['inputs']!=0 or baseline['outputs']!=18):
            raise RuntimeError('Input/output configuration or actual state changed')
        touched=True
        result['initial_stop']=stop_zero(drive,log)
        drive.write(22,1)
        drive.write(FUNCTION,1)  # SON, not JOG, reset, or motion trigger.
        drive.write(MODE,2)      # Physical inputs retained.
        for index in range(cycles):
            row={'index':index+1,'samples':[]};result['cycles'].append(row)
            if drive.read(24)[0] or drive.read(53)[0]:raise RuntimeError('Nonzero reference/forced enable before virtual SON')
            result['virtual_enable_attempted']=True
            try:
                brake_deadline=time.monotonic()+.6
                drive.write(STATE,1)
                qualified=0
                while qualified<6:
                    sample=drive.monitor()
                    log.event('virtual_son_zero_feedback',cycle=index+1,**sample)
                    if (sample['mode']!=1 or sample['inputs']!=64 or sample['speed_command_raw']!=0
                            or drive.read(53)[0]!=0 or drive.read(24)[0]!=0):
                        raise RuntimeError('Virtual SON zero-reference qualification changed')
                    # Only the paired, known virtual SON bit64 is allowed.
                    # All physical/other virtual inputs were rejected above.
                    require_still({**sample,'inputs':0})
                    if sample['outputs']==26:
                        row['samples'].append(sample)
                        qualified+=1
                    elif qualified==0 and sample['outputs']==18 and time.monotonic()<brake_deadline:
                        row.setdefault('brake_transition_samples',[]).append(sample)
                    else:
                        row['unexpected_output_sample']=sample
                        raise RuntimeError('Virtual SON brake output did not reach or hold enabled state')
                    time.sleep(.1)
            finally:row['stop']=stop_zero(drive,log)
        result['status']='virtual_son_zero_link_cycles_verified'
    except BaseException as exc:result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        if touched:
            try:
                result['cleanup_stop']=stop_zero(drive,log)
                for a in (FUNCTION,MODE,22):drive.write(a,original[a])
                restored={a:drive.read(a)[0] for a in PARAMETERS}
                if restored!=original or drive.read(0x100,6)!=physical or drive.read(FUNCTION,8)!=virtual:
                    raise RuntimeError('Input/source restoration mismatch')
                result['restored_parameters']=restored
            except Exception as exc:
                result.update(status='stop_or_restoration_unverified_use_physical_emergency_stop',cleanup_error=str(exc))
        log.event('virtual_son_zero_result',**result)
    return result


def main():
    import serial
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM3');parser.add_argument('--execute',action='store_true')
    parser.add_argument('--cycles',type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/'results'/'turntable_link';root.mkdir(parents=True,exist_ok=True)
    key=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'_virtual_son'
    log=Journal(root/(key+'.jsonl'));result={'status':'failed'}
    try:
        with serial.Serial(args.port,9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            result=run(SonDrive(port,log),log,args.execute,args.cycles)
    except BaseException as exc:result['error']=f'{type(exc).__name__}: {exc}'
    finally:
        log.close();path=root/(key+'.json');result['port']=args.port
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':result['status'],'error':result.get('error'),'report':str(path)},ensure_ascii=False))
    return 0 if result['status'] in ('inspection_complete','virtual_son_zero_link_cycles_verified') else 1


if __name__=='__main__':raise SystemExit(main())
