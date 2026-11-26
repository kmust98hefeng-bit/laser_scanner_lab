"""One zero-reference convergence observation; NEVER sends nonzero speed."""
import json
from threading import Event
import serial
from p100s_factory_timed_trial import load_verified_trial, run_verified_trial
from p100s_internal_speed import InternalDrive
from p100s_jog import Journal
from scanner_app.core import ROOT, run_id


def main():
    output=ROOT/'results/turntable_modbus'/(run_id()+'_cup_zero_observation')
    output.mkdir(parents=True)
    profile=load_verified_trial(ROOT/'configs/turntable_motion_guard.json')
    journal=Journal(output/'serial.jsonl')
    try:
        with serial.Serial('COM3',9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            result=run_verified_trial(InternalDrive(port,journal),journal,profile,
                direction=1,seconds=.1,cancel_event=Event(),check_only=True,observe_forward_zero=True)
        result['purpose']='Observe zero-reference settling after -33 count preflight abort; no nonzero command; motion criteria unchanged'
        (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(output/'report.json')
        print(json.dumps({k:result.get(k) for k in ('status','error','zero_reference_encoder_offsets','zero_reference_stopped_offset')},ensure_ascii=False))
    finally:
        journal.close()


if __name__=='__main__':main()
