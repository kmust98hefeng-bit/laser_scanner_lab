"""Explicit real-hardware acceptance through the Qt buttons and worker signals.

Runs zero-reference qualification, +100/-100 RPM short trials and an in-motion Stop.
Requires --hardware and visible operator confirmations; does not operate the camera.
"""
import argparse
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',action='store_true')
    parser.add_argument('--port',default='COM3')
    parser.add_argument('--seconds',type=float,default=.5,help='Planned jog duration, 0.5–5 seconds')
    args=parser.parse_args()
    if not args.hardware:parser.error('Real motion requires explicit --hardware')
    if not .5 <= args.seconds <= 5:
        parser.error('--seconds must be within 0.5–5 seconds')
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from PyQt5.QtGui import QFontDatabase,QFont
    from scanner_app.window import Workbench
    from scanner_app.core import ROOT,run_id,utc_now
    app=QApplication([])
    if not QFontDatabase().families():QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    app.setFont(QFont('Microsoft YaHei UI',11))
    window=Workbench(False,theme='light')
    window.show();window.device_tabs.setCurrentIndex(1)
    completed=[];report={'started_utc':utc_now(),'source':'hardware','operations':completed,'status':'started',
                         'planned_jog_seconds':args.seconds}
    window.stage.completed.connect(lambda result:completed.append(result))
    def wait(predicate,seconds=18):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            app.processEvents()
            if predicate():return
            time.sleep(.01)
        raise RuntimeError('Timed out waiting for UI/worker operation')
    def click(item):
        if not item.isEnabled():raise RuntimeError('UI control disabled: '+item.text())
        print('点击 ' + item.text(), flush=True)
        timer = QTimer(window)
        timer.setSingleShot(True)

        def dismiss_unanswered_confirmation():
            modal = app.activeModalWidget()
            if isinstance(modal, QMessageBox):
                modal.reject()

        timer.timeout.connect(dismiss_unanswered_confirmation)
        timer.start(75000)
        try:
            item.click()
        finally:
            timer.stop()
            timer.deleteLater()
    def operation(item,expected):
        wait(lambda:item.isEnabled())
        start=len(completed);click(item)
        if item in (window.stage_qualify_button, window.stage_forward_button, window.stage_reverse_button):
            if not window.stage.snapshot().get('busy') and len(completed)==start:
                raise RuntimeError('操作未确认或已取消')
        wait(lambda:len(completed)>start and not window.stage_state.get('busy'))
        result=completed[start]
        if result['status']!=expected:raise RuntimeError('Unexpected result: '+json.dumps(result,ensure_ascii=False))
        if window.stage_state.get('alarm') or window.stage_state.get('error'):
            raise RuntimeError('UI reports alarm/communication error')
        wait(lambda:window.stage_qualify_button.isEnabled())
        print(item.text() + ' · ' + result['status'], flush=True)
        return result
    path=ROOT/'results'/'workbench'/('acceptance_'+run_id()+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        wait(lambda:window.port_combo.findData(args.port)>=0)
        window.port_combo.setCurrentIndex(window.port_combo.findData(args.port))
        click(window.stage_connect_button)
        wait(lambda:window.stage_state.get('verified_trial_ready') or window.stage_state.get('error')
             or window.stage_state.get('connected'))
        if window.stage_state.get('error'):
            raise RuntimeError(window.stage_state['error'])
        wait(lambda:window.stage_forward_button.isEnabled())
        operation(window.stage_prepare_button,'inspection_complete')
        operation(window.stage_qualify_button,'zero_reference_enable_and_stop_verified')
        window.stage_seconds.setValue(args.seconds)
        forward=operation(window.stage_forward_button,'motor_motion_and_stop_verified')
        if not any(s['speed_rpm']>0 for s in forward['motion_samples']):raise RuntimeError('Forward sign unverified')
        reverse=operation(window.stage_reverse_button,'motor_motion_and_stop_verified')
        if not any(s['speed_rpm']<0 for s in reverse['motion_samples']):raise RuntimeError('Reverse sign unverified')
        stop_clicked=[]
        def cancel_moving(state):
            if (not stop_clicked and state.get('phase')=='moving' and (state.get('speed_rpm') or 0)>0
                    and state.get('elapsed_s',0)>=min(1.0,args.seconds / 2)
                    and window.stage_stop_button.isEnabled()):
                stop_clicked.append((utc_now(), state['elapsed_s']))
                window.stage_stop_button.click()
        window.stage.state.connect(cancel_moving)
        start=len(completed);click(window.stage_forward_button)
        if not window.stage.snapshot().get('busy') and len(completed)==start:
            raise RuntimeError('中途停止试验未确认或已取消')
        wait(lambda:len(completed)>=start+2 and not window.stage_state.get('busy'))
        if not stop_clicked:raise RuntimeError('In-motion stop was not exercised')
        if completed[start]['status']!='cancelled_and_stop_verified':raise RuntimeError('Cancellation failed')
        if completed[start+1]['status']!='stopped_in_motor_feedback':raise RuntimeError('Queued stop failed')
        wait(lambda:window.stage_state.get('software_enable')==0 and not window.stage_state.get('busy'))
        report['in_motion_stop_clicked_utc'], report['in_motion_stop_feedback_elapsed_s']=stop_clicked[0]
        report['final_state']=window.stage.snapshot()
        if any(report['final_state'].get(k)!=0 for k in ('speed_rpm','software_enable','alarm')):
            raise RuntimeError('Final state is not disabled/stopped/alarm-free')
        screenshot=path.with_suffix('.png')
        window.grab().save(str(screenshot));report['screenshot']=str(screenshot)
        report['status']='hardware_ui_acceptance_passed'
    except Exception as exc:
        report.update(status='failed',error=str(exc),last_state=window.stage.snapshot())
        window.stage.request_stop()
    finally:
        window.close()
        try:wait(lambda:not window.stage.isRunning() and not window.camera.isRunning(),10)
        except Exception as exc:report.update(status='shutdown_unverified',shutdown_error=str(exc))
        app.processEvents()
        report['finished_utc']=utc_now()
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'error':report.get('error'),'report':str(path)},ensure_ascii=False))
    return 0 if report['status']=='hardware_ui_acceptance_passed' else 1


if __name__=='__main__':raise SystemExit(main())
