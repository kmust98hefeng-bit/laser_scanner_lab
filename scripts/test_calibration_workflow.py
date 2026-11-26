"""Offline workflow/lease/cancellation and actual MCP stdio contract checks."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
from datetime import datetime, timezone

from scanner_app.calibration_workflow import WorkflowService, FileLease, worker_output


def confirmed_request(identity='offline_request_001'):
    return {'schema_version':1,'request_id':identity,'mode':'intrinsics','direction':'forward','stations':2,
            'laser_state':'off','confirmed_utc':datetime.now(timezone.utc).isoformat(),
            'confirmation_text':'Synthetic offline fixture only, never execute hardware.',
            'site':{key:True for key in ('board_fixed','travel_clear','operator_at_estop','independent_link_loss_stop_available','camera_lens_fixed')}}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.service=WorkflowService(self.root)
        self.plan=self.service.create_plan('离线检查')
    def tearDown(self):
        self.service.close();self.temp.cleanup()
    def wait_job(self,job):
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            result=self.service.get_job(job['id'])
            if result['status'] not in ('queued','running','cancel_requested'):return result
            time.sleep(.02)
        self.fail('Job did not finish')
    def test_default_hardware_closed_and_path_escape(self):
        result=self.service.validate_step(self.plan['id'],'board_probe',{'operator_confirmed':True,'operator_statement':'board fixed, both lasers on'})
        self.assertFalse(result['valid'])
        self.assertFalse(self.service.validate_step(self.plan['id'],'profile_quality',{'command':'bad'})['valid'])
        self.assertFalse(self.service.validate_step(self.plan['id'],'rotation_axis',{'capture_path':'../outside.json','intrinsics_path':'../outside.json'})['valid'])
        with self.assertRaises(ValueError):self.service.get_plan('../outside')
    def test_solver_output_cannot_escape(self):
        source=self.root/'report.json';source.write_text('{}')
        result=self.service.validate_step(self.plan['id'],'intrinsics',{'station_reports':[str(source)]})
        self.assertFalse(result['valid'])
    def test_attach_is_unreviewed_and_preserves_source(self):
        source=self.root/'reference.json';source.write_text('{"passed":true}')
        result=self.service.attach_result(self.plan['id'],'independent_validation',str(source))
        entry=result['steps']['independent_validation']
        self.assertEqual(entry['status'],'result_attached_unreviewed')
        self.assertEqual(entry['reports'][0]['review_status'],'unreviewed')
        self.assertEqual(source.read_text(),'{"passed":true}')
    def test_prepare_invalid_declaration_creates_no_file(self):
        request=confirmed_request();request['site']['board_fixed']=False
        with self.assertRaises(ValueError):self.service.prepare_capture_request(request)
        self.assertFalse((self.root/'results/calibration_workflow_requests').exists())
    def test_prepare_request_does_not_execute_or_consume(self):
        request=confirmed_request()
        with patch('capture_calibration_workflow.execute_request',side_effect=AssertionError('Must not execute')),patch.object(self.service,'claim_devices',side_effect=AssertionError('Must not access devices')):
            result=self.service.prepare_capture_request(request)
        self.assertFalse(result['hardware_accessed']);self.assertFalse(result['request_consumed'])
        self.assertEqual(json.loads(Path(result['request_path']).read_text(encoding='utf-8')),request)
        self.assertFalse((self.root/'results/calibration_workflow_motion_requests').exists())
    def test_prepare_duplicate_never_overwrites(self):
        request=confirmed_request();result=self.service.prepare_capture_request(request)
        original=Path(result['request_path']).read_bytes();request['stations']=3
        with self.assertRaises(FileExistsError):self.service.prepare_capture_request(request)
        self.assertEqual(Path(result['request_path']).read_bytes(),original)
    def test_report_paths_and_explicit_field_selection(self):
        folder=self.root/'results/example';folder.mkdir(parents=True)
        path=folder/'report.json';path.write_text(json.dumps({'status':'done','coverage':{'cells':3},'detail':[1,2,3]}))
        result=self.service.read_report(str(path))
        self.assertEqual(result['selected'],{'status':'done','coverage':{'cells':3}})
        self.assertIn('detail',result['top_level_keys'])
        result=self.service.read_report(str(path),['detail','absent'])
        self.assertEqual(result['selected'],{'detail':[1,2,3]});self.assertEqual(result['missing_keys'],['absent'])
        self.assertEqual(len(result['sha256']),64);self.assertEqual(result['review_status'],'unreviewed')
        outside=self.root/'private.json';outside.write_text('{}')
        with self.assertRaises(ValueError):self.service.read_report(str(outside))
        with self.assertRaises(ValueError):self.service.read_report(str(path),'detail')
        with self.assertRaises(ValueError):self.service.read_report(str(path),[False])
    def test_large_default_field_is_omitted_and_explicit_size_limited(self):
        path=self.root/'results/report.json';path.write_text(json.dumps({'status':'done','result':['x'*1024]*300}))
        result=self.service.read_report(str(path))
        self.assertEqual(result['selected'],{'status':'done'});self.assertEqual(result['omitted_fields'],['result'])
        with self.assertRaises(ValueError):self.service.read_report(str(path),['result'])
    def test_lease_excludes_other_process(self):
        self.service.claim_devices('test')
        # Different data root and environment must not bypass physical locking.
        other_root=self.root/'other_process_data'
        code='from scanner_app.calibration_workflow import WorkflowService; service=WorkflowService(); service.claim_devices("other_process"); service.close()'
        env=dict(os.environ,PYTHONPATH=str(Path(__file__).parent),LUMA_DATA_DIR=str(other_root))
        result=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.service.release_devices('test')
        result=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
    def test_different_data_roots_share_physical_lease(self):
        other=WorkflowService(self.root/'separate_data')
        try:
            self.assertNotEqual(self.service.directory,other.directory)
            self.assertEqual(self.service.hardware_lock_path,other.hardware_lock_path)
            self.service.claim_devices('first')
            with self.assertRaises(ValueError):other.claim_devices('second')
            self.service.release_devices('first')
            other.claim_devices('second')
        finally:other.close()
    def test_offline_async_completion_and_failure(self):
        with patch.object(self.service,'_command',return_value=[sys.executable,'-c','print("offline done")']):
            job=self.service.start_step(self.plan['id'],'profile_quality',{})
            result=self.wait_job(job)
        self.assertEqual(result['status'],'completed');self.assertIn('offline done',result['log_tail'])
        self.assertFalse(result['calibration_activated'])
        with patch.object(self.service,'_command',return_value=[sys.executable,'-c','raise RuntimeError("expected")']):
            result=self.wait_job(self.service.start_step(self.plan['id'],'profile_quality',{}))
        self.assertEqual(result['status'],'failed')
    def test_real_solver_rejects_invalid_capture_without_overwrite(self):
        folder=self.root/'results/calibration/source';folder.mkdir(parents=True)
        report=folder/'report.json';report.write_text('{}')
        result=self.wait_job(self.service.start_step(self.plan['id'],'intrinsics',{'station_reports':[str(report)]}))
        self.assertEqual(result['status'],'failed')
        self.assertEqual(report.read_text(),'{}')
        self.assertTrue(Path(result['result_path']).is_relative_to(self.root))
        self.assertNotEqual(Path(result['result_path']),report)
        self.assertEqual(json.loads(Path(result['result_path']).read_text(encoding='utf-8'))['status'],'failed')
    def test_offline_cancel(self):
        with patch.object(self.service,'_command',return_value=[sys.executable,'-c','import time;time.sleep(60)']):
            job=self.service.start_step(self.plan['id'],'profile_quality',{})
            self.service.cancel_job(job['id']);result=self.wait_job(job)
        self.assertEqual(result['status'],'cancelled')
    def test_only_executor_reports_are_attributed(self):
        own=self.root/'results/calibration/owned';other=self.root/'results/calibration/unrelated'
        code=('from pathlib import Path;import json;'
              f'a=Path({str(own)!r});b=Path({str(other)!r});'
              'a.mkdir(parents=True);b.mkdir(parents=True);'
              '(a/"report.json").write_text("{}");(b/"report.json").write_text("{}");'
              'print(json.dumps({"output":str(a)}))')
        with patch.object(self.service,'_command',return_value=[sys.executable,'-c',code]):
            result=self.wait_job(self.service.start_step(self.plan['id'],'profile_quality',{}))
        self.assertEqual(result['result_path'],str(own/'report.json'))
        self.assertNotIn(str(other/'report.json'),result['outputs'])
        self.assertIn(str(other/'report.json'),result['unattributed_new_reports'])
    def test_camera_cancel_keeps_lease_until_cleanup(self):
        entered=threading.Event();cleaning=threading.Event();release=threading.Event()
        def capture(argv=None,cancel_event=None,on_progress=None):
            entered.set();cancel_event.wait(5);cleaning.set();release.wait(5)
            print('camera finally restored')
            return {'status':'cancelled'}
        self.service.hardware_allowed=True
        try:
            with patch('scanner_app.calibration_workflow.data_root',return_value=self.root),patch.dict(sys.modules,{'capture_static_board_quality':types.SimpleNamespace(main=capture)}):
                job=self.service.start_step(self.plan['id'],'board_probe',{'operator_confirmed':True,'operator_statement':'current scene confirmed'})
                self.assertTrue(entered.wait(3));self.service.cancel_job(job['id']);self.assertTrue(cleaning.wait(3))
                self.assertEqual(self.service.get_job(job['id'])['status'],'cancel_requested')
                with self.assertRaises(ValueError):FileLease(self.service.hardware_lock_path).acquire()
                release.set();result=self.wait_job(job)
                self.assertEqual(result['status'],'cancelled')
                self.assertIn('finally restored',result['log_tail'])
                with FileLease(self.service.hardware_lock_path):pass
        finally:release.set()
    def test_failed_hardware_cleanup_is_not_cancelled(self):
        entered=threading.Event()
        def capture(argv=None,cancel_event=None):
            entered.set();cancel_event.wait(5);return {'status':'failed','error':'restoration failed'}
        self.service.hardware_allowed=True
        with patch('scanner_app.calibration_workflow.data_root',return_value=self.root),patch.dict(sys.modules,{'capture_static_board_quality':types.SimpleNamespace(main=capture)}):
            job=self.service.start_step(self.plan['id'],'board_probe',{'operator_confirmed':True,'operator_statement':'current scene confirmed'})
            self.assertTrue(entered.wait(3));self.service.cancel_job(job['id']);result=self.wait_job(job)
        self.assertEqual(result['status'],'failed')
    def test_output_routing_does_not_capture_other_thread(self):
        main_output=io.StringIO();worker_log=io.StringIO();entered=threading.Event();done=threading.Event()
        original=sys.stdout
        try:
            sys.stdout=main_output
            def run():
                with worker_output(worker_log):
                    entered.set();done.wait(3);print('worker')
            thread=threading.Thread(target=run);thread.start();self.assertTrue(entered.wait(3))
            print('main');done.set();thread.join(3)
            self.assertEqual(main_output.getvalue(),'main\n');self.assertEqual(worker_log.getvalue(),'worker\n')
        finally:sys.stdout=original;done.set()


class MCPWireTests(unittest.TestCase):
    def test_real_subprocess_initialize_list_calls_and_eof(self):
        with tempfile.TemporaryDirectory() as root:
            server=Path(__file__).with_name('calibration_mcp_server.py')
            process=subprocess.Popen([sys.executable,'-X','utf8',str(server),'--data-dir',root],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
            def call(identity,method,params):
                process.stdin.write(json.dumps({'jsonrpc':'2.0','id':identity,'method':method,'params':params})+'\n');process.stdin.flush()
                return json.loads(process.stdout.readline())
            try:
                response=call(1,'initialize',{'protocolVersion':'2025-03-26','capabilities':{},'clientInfo':{'name':'offline-test','version':'1'}})
                self.assertEqual(response['result']['protocolVersion'],'2025-03-26')
                listing=call(2,'tools/list',{})['result']['tools'];self.assertEqual(len(listing),11)
                result=call(3,'tools/call',{'name':'calibration_create_plan','arguments':{'name':'测试计划'}})['result']
                plan=json.loads(result['content'][0]['text']);self.assertEqual(plan['name'],'测试计划')
                result=call(4,'tools/call',{'name':'calibration_capabilities','arguments':{}})['result']
                capabilities=json.loads(result['content'][0]['text']);self.assertFalse(capabilities['motion_available'])
                result=call(5,'tools/call',{'name':'calibration_validate_step','arguments':{'plan_id':plan['id'],'step_id':'profile_quality','inputs':{}}})['result']
                self.assertTrue(json.loads(result['content'][0]['text'])['valid'])
                rejected=call(6,'tools/call',{'name':'calibration_start_step','arguments':{'plan_id':plan['id'],'step_id':'board_probe','inputs':{}}})
                self.assertTrue(rejected['result']['isError'])
                unknown=call(7,'tools/call',{'name':'shell','arguments':{}});self.assertEqual(unknown['error']['code'],-32602)
                prepared=call(8,'tools/call',{'name':'calibration_prepare_capture_request','arguments':{'request':confirmed_request('mcp_wire_request_001')}})['result']
                value=json.loads(prepared['content'][0]['text']);self.assertFalse(value['request_consumed'])
                report=call(9,'tools/call',{'name':'calibration_read_report','arguments':{'path':value['request_path'],'keys':['mode','stations']}})['result']
                self.assertEqual(json.loads(report['content'][0]['text'])['selected'],{'mode':'intrinsics','stations':2})
            finally:
                process.stdin.close();process.wait(timeout=10)
                error=process.stderr.read();process.stdout.close();process.stderr.close()
            self.assertEqual(process.returncode,0,error)


if __name__=='__main__':unittest.main()
