"""Read-only fault/parameter snapshot. Never resets, enables or starts a drive."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import uuid

from p100s_jog import Journal,RtuDrive


class ReadOnlyDrive(RtuDrive):
    def exchange(self,request):
        if request[1]!=3:raise ValueError('Fault snapshot permits function03 reads only')
        return super().exchange(request)


def main():
    import serial
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM3')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/'results'/'turntable_modbus'
    root.mkdir(parents=True,exist_ok=True)
    key=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'_fault_snapshot'
    log=Journal(root/(key+'.jsonl'))
    result={'status':'started','port':args.port,'parameter_writes':0,'motion_commands':0,'blocks':[]}
    try:
        with serial.Serial(args.port,9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            drive=ReadOnlyDrive(port,log)
            result['identity']=drive.read(71,3)
            if result['identity']!=[1,96,0]:raise RuntimeError('Communication fingerprint mismatch')
            result['monitor_before']=drive.monitor()
            for start,count in [(0,16),(16,16),(32,16),(48,16),(64,16),(80,16),(96,9),(0x100,32),(0x120,14)]:
                block={'start':start,'count':count}
                try:block['values']=drive.read(start,count)
                except Exception as exc:block['error']=str(exc)
                result['blocks'].append(block)
            result['monitor_after']=drive.monitor()
            result['status']='read_only_snapshot_complete'
    except Exception as exc:result.update(status='failed',error=str(exc))
    finally:
        log.close();path=root/(key+'.json')
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    values={block['start']+i:v for block in result['blocks'] for i,v in enumerate(block.get('values',[]))}
    print(json.dumps({'status':result['status'],'error':result.get('error'),'report':str(path),
                      'selected_pa':{a:values.get(a) for a in (1,2,4,5,6,7,8,21,22,23,24,34,35,40,41,42,53,95)},
                      'monitor_after':result.get('monitor_after')},ensure_ascii=False))
    return 0 if result['status']=='read_only_snapshot_complete' else 1


if __name__=='__main__':raise SystemExit(main())
