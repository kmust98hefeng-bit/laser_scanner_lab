"""Shared calibration workflow catalog/jobs for Qt and stdio MCP.

No arbitrary commands, calibration activation or raw register writes.
Guarded motion, static camera tasks and Qt device workers share an OS lease. Existing offline
solvers keep their own data/identity checks and create isolated result folders.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from luma_runtime import data_root, resource_root


ACTIVE = {'queued', 'running', 'cancel_requested'}
def now(): return datetime.now(timezone.utc).isoformat()
def uid(): return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:12]
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ThreadOutput:
    """Route only this worker's Python output; other threads retain their stream."""
    def __init__(self, default): self.default=default; self.local=threading.local()
    def write(self, value): return getattr(self.local,'stream',self.default).write(value)
    def flush(self): return getattr(self.local,'stream',self.default).flush()
    def __getattr__(self, name): return getattr(self.default,name)


_output_lock=threading.Lock()
@contextmanager
def worker_output(stream):
    with _output_lock:
        if not isinstance(sys.stdout,ThreadOutput):sys.stdout=ThreadOutput(sys.stdout)
        if not isinstance(sys.stderr,ThreadOutput):sys.stderr=ThreadOutput(sys.stderr)
        outputs=(sys.stdout,sys.stderr)
    previous=[getattr(output.local,'stream',None) for output in outputs]
    for output in outputs:output.local.stream=stream
    try:yield
    finally:
        for output,old in zip(outputs,previous):
            if old is None:del output.local.stream
            else:output.local.stream=old


class FileLease:
    """Nonblocking process-scoped lease. Do not remove the lock file."""
    def __init__(self, path): self.path, self.stream = Path(path), None
    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open('a+b')
        stream.seek(0, 2)
        if stream.tell() == 0: stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close(); raise ValueError('资源正由另一标定任务或设备连接占用')
        self.stream = stream; return self
    def release(self):
        if self.stream is None: return
        stream, self.stream = self.stream, None
        try:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally: stream.close()
    def __enter__(self): return self.acquire()
    def __exit__(self, *args): self.release()


def obj(properties=None, required=()):
    return {'type':'object','properties':properties or {},'required':list(required),'additionalProperties':False}
PATH = {'type':'string','description':'Existing file inside this workflow data directory.'}
STATION_REPORTS = {'type':'array','items':PATH,'minItems':1,'maxItems':100}
SCENE = obj({'operator_confirmed':{'type':'boolean','const':True},
             'operator_statement':{'type':'string','minLength':8,'maxLength':2000,
                 'description':'Current human confirmation: board fixed, stage stationary, two lasers on, camera/lens/laser geometry unchanged.'}},
            ('operator_confirmed','operator_statement'))


def step_catalog():
    return [
        dict(id='intrinsics',title='关光相机内参求解',kind='offline',script='solve_turntable_calibration.py',
             input_schema=obj({'station_reports':STATION_REPORTS},('station_reports',)),
             note='Uses the current 11×8 / 10 mm board trial report format; image/pose coverage checks are retained.'),
        dict(id='laser_planes',title='两路常亮光平面求解',kind='offline',script='solve_turntable_calibration.py',
             input_schema=obj({'station_reports':STATION_REPORTS,'intrinsics_path':PATH,
                               'exclude_laser_corners_px':{'type':'number','minimum':0,'maximum':50,'default':12},
                               'accepted_stations_only':{'type':'boolean','default':False}},('station_reports','intrinsics_path')),
             note='Fits both planes using recorded board poses; preserves original fit/holdout roles and partial-capture failures.'),
        dict(id='rotation_axis',title='关光转台轴线求解',kind='offline',script='solve_observed_turntable_axis.py',
             input_schema=obj({'capture_path':PATH,'intrinsics_path':PATH},('capture_path','intrinsics_path')),
             note='Observed-axis model with optical encoder scale; not independently measured output-table angles.'),
        dict(id='board_probe',title='标定板静态检查',kind='camera',script='capture_static_board_quality.py',input_schema=SCENE,
             note='Camera-only 8000 µs probe. Does not connect COM3 or move the stage; operator must keep stage stationary.'),
        dict(id='exposure_sweep',title='静态曝光阶梯',kind='camera',script='capture_static_board_quality.py',input_schema=SCENE,
             note='Camera-only fixed staircase. Software adapter requires cooperative cancellation and setting restoration.'),
        dict(id='board_quality_analysis',title='标定板与曝光阶梯离线分析',kind='offline',script='analyze_static_board_quality.py',
             input_schema=obj({'capture_report_path':PATH},('capture_report_path',)),
             note='Same-point exposure drift, repeated capture stability and conditional XYZ uncertainty; experimental, not absolute metrology.'),
        dict(id='profile_quality',title='光条质量回放对比',kind='offline',script='replay_profile_quality.py',input_schema=obj(),
             note='Archived-image quality replay; entry becomes available only when its reviewed implementation exists.'),
        dict(id='restricted_joint',title='受限联合候选与独立对照',kind='offline',script='fit_restricted_joint_planes.py',input_schema=obj(),
             note='Frozen archived training/evaluation sets; six plane parameters only. Candidate is never activated.'),
        dict(id='independent_validation',title='独立标准件验证记录',kind='external',script=None,input_schema=obj(),
             note='Attach a reviewed independent validation report; no fabricated pass/fail result.'),
        dict(id='automatic_capture',title='受保护转停拍与姿态补采',kind='motion',script='capture_calibration_workflow.py',
             input_schema=obj({'request_path':PATH},('request_path',)),
             note='Single-use operator-confirmed request; fixed 2 s / ±100 motor rpm segments within original 9-revolution envelope. No continuous scan or angle positioning.'),
    ]


class WorkflowService:
    def __init__(self, root=None, *, demo=False, hardware_allowed=False):
        self.root = Path(root or data_root()).resolve()
        self.directory = self.root/'results'/'calibration_workflows'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.scripts = resource_root()/'scripts'
        # Data directories are selectable; the physical camera/COM3 are not.
        # Every service and GUI worker from this installation must contend on
        # this same lease, even when LUMA_DATA_DIR differs between processes.
        self.hardware_lock_path = resource_root()/'results'/'calibration_workflows'/'hardware.lock'
        self.demo, self.hardware_allowed = bool(demo), bool(hardware_allowed)
        self._lock = threading.RLock(); self._jobs = {}; self._devices = {}
        self._closed = False

    @contextmanager
    def _transaction(self):
        # Short writes are serialized across GUI and MCP processes.
        with self._lock:
            lease=FileLease(self.directory/'state.lock')
            for attempt in range(100):
                try: lease.acquire(); break
                except ValueError:
                    if attempt==99: raise
                    time.sleep(.01)
            try: yield
            finally: lease.release()

    def _path(self, kind, identity):
        if not isinstance(identity,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identity):
            raise ValueError('Invalid workflow identifier')
        return self.directory/f'{kind}_{identity}.json'

    def _read(self, path):
        if path.stat().st_size > 8*1024*1024: raise ValueError('Workflow JSON is too large')
        return json.loads(path.read_text(encoding='utf-8'))

    def _write(self,path,value):
        temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temp.open('x',encoding='utf-8') as stream:
                json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2);stream.flush();os.fsync(stream.fileno())
            os.replace(temp,path)
        finally: temp.unlink(missing_ok=True)

    def _resolve(self,value):
        if not isinstance(value,str) or not value.strip(): raise ValueError('文件路径不能为空')
        p=Path(value).expanduser();p=(self.root/p).resolve() if not p.is_absolute() else p.resolve()
        if not p.is_relative_to(self.root) or not p.is_file(): raise ValueError('输入须为当前数据目录内已有文件：'+str(p))
        if p.stat().st_size>64*1024*1024: raise ValueError('输入清单/报告超过64 MiB')
        return p

    def claim_devices(self,owner):
        if not isinstance(owner,str) or not owner: raise ValueError('Device owner required')
        with self._lock:
            if owner in self._devices: return True
            if self._devices: raise ValueError('当前进程另一设备所有者占用中')
            self._devices[owner]=FileLease(self.hardware_lock_path).acquire()
        return True

    def release_devices(self,owner):
        with self._lock:
            lease=self._devices.pop(owner,None)
            if lease is not None: lease.release()

    def capabilities(self):
        result=[]
        for definition in step_catalog():
            d=dict(definition);available=d['kind']!='external' and (self.scripts/d['script']).is_file()
            reason='' if available else ('请通过已有受保护采集流程或导入结果' if d['kind']=='external' else '实现入口尚未提供')
            if d['kind'] in ('camera','motion') and (self.demo or not self.hardware_allowed):
                available=False;reason='演示模式禁止硬件采集' if self.demo else '启动时未开放硬件采集'
            if d['kind'] in ('camera','motion') and self.root != Path(data_root()).resolve():
                available=False;reason='硬件数据目录须与进程 LUMA_DATA_DIR 一致；请重新启动服务'
            if getattr(sys,'frozen',False) and d['kind']=='offline':
                available=False;reason='此构建尚未捆绑独立流程执行器；请使用源码入口'
            d.update(available=available,reason=reason);result.append(d)
        return {'schema_version':1,'root':str(self.root),'steps':result,'demo':self.demo,
                'hardware_allowed':self.hardware_allowed,'motion_available':any(s['id']=='automatic_capture' and s['available'] for s in result),'activation_available':False,
                'active_jobs':[j for j in self.list_jobs() if j['status'] in ACTIVE],
                'policy':'Occasional operator board repositioning; bounded motion needs a fresh single-use scene request. No calibration activation.'}

    def create_plan(self,name='自动标定'):
        if not isinstance(name,str) or not 1<=len(name.strip())<=200:raise ValueError('计划名称须为1–200字符')
        identity=uid();plan={'id':identity,'name':name.strip(),'created_utc':now(),'updated_utc':now(),'schema_version':1,
                             'steps':{d['id']:{'status':'not_started','job_id':None,'reports':[]} for d in step_catalog()},
                             'policy':{'manual_adjustment':'Only occasional board pitch/depth/position changes; capture coverage determines need.',
                                       'camera_calibration_lasers':'off','laser_calibration_lasers':'both continuously on',
                                       'axis_calibration_lasers':'off','activation':'Never automatic; existing calibration preserved.'}}
        with self._transaction():self._write(self._path('plan',identity),plan)
        return plan

    def prepare_capture_request(self,request):
        """Persist supplied human declarations; do not claim or execute the request."""
        if self._closed:raise ValueError('Workflow service is closing')
        from capture_calibration_workflow import validate_request
        validated=validate_request(request)
        payload=json.dumps(validated,ensure_ascii=False,allow_nan=False,indent=2).encode('utf-8')
        if len(payload)>65536:raise ValueError('Request exceeds 64 KiB')
        directory=(self.root/'results'/'calibration_workflow_requests').resolve()
        if not directory.is_relative_to(self.root):raise ValueError('Request directory must stay inside the data directory')
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(validated['request_id']+'.json')
        # Exclusive creation: a declaration is never replaced, including retries.
        with path.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        return {'request_path':str(path),'sha256':hashlib.sha256(payload).hexdigest(),
                'request_id':validated['request_id'],'status':'prepared_not_executed',
                'hardware_accessed':False,'request_consumed':False}

    def read_report(self,path,keys=None):
        path=self._resolve(path)
        if path.suffix.lower()!='.json' or not any(path.is_relative_to(self.root/name) for name in ('results','captures')):
            raise ValueError('Only JSON reports inside results/ or captures/ may be read')
        if keys is not None and (not isinstance(keys,list) or not 1<=len(keys)<=20 or
                                any(not isinstance(key,str) or not 1<=len(key)<=128 for key in keys)):
            raise ValueError('keys must contain 1–20 top-level field names of 1–128 characters')
        if path.stat().st_size>8*1024*1024:raise ValueError('Report exceeds 8 MiB; use its summary report')
        with path.open('rb') as stream:payload=stream.read(8*1024*1024+1)
        if len(payload)>8*1024*1024:raise ValueError('Report exceeds 8 MiB; use its summary report')
        report=json.loads(payload.decode('utf-8'))
        if not isinstance(report,dict):raise ValueError('Report must be a JSON object')
        selected={};omitted=[];missing=[];budget=256*1024
        fields=keys if keys is not None else ['status','result','validation','counts','coverage','summary','limits','error']
        for key in dict.fromkeys(fields):
            if key not in report:
                if keys is not None:missing.append(key)
                continue
            candidate={**selected,key:report[key]}
            if len(json.dumps(candidate,ensure_ascii=False,allow_nan=False).encode('utf-8'))>budget:
                if keys is not None:raise ValueError('Selected report fields exceed 256 KiB; request fewer/smaller top-level fields')
                omitted.append(key)
            else:selected=candidate
        visible_keys=[];key_bytes=0
        for key in report:
            key_bytes+=len(json.dumps(key,ensure_ascii=False).encode('utf-8'))+2
            if key_bytes>32768 or len(visible_keys)>=512:break
            visible_keys.append(key)
        return {'path':str(path),'sha256':hashlib.sha256(payload).hexdigest(),'size_bytes':len(payload),
                'top_level_keys':visible_keys,'top_level_key_count':len(report),'keys_truncated':len(visible_keys)<len(report),
                'selected':selected,'missing_keys':missing,'omitted_fields':omitted,
                'review_status':'unreviewed','selection_limit_bytes':budget}

    def get_plan(self,plan_id):return self._read(self._path('plan',plan_id))
    def list_plans(self):return [self._read(p) for p in sorted(self.directory.glob('plan_*.json'),reverse=True)][:100]
    def list_jobs(self):return [self._read(p) for p in sorted(self.directory.glob('job_*.json'),reverse=True)][:100]

    def validate_step(self,plan_id,step_id,inputs=None):
        self.get_plan(plan_id);inputs={} if inputs is None else inputs;errors=[];normalized={}
        definitions={d['id']:d for d in self.capabilities()['steps']}
        if step_id not in definitions:return {'valid':False,'errors':['Unknown step'],'normalized_inputs':{},'scene_required':False}
        d=definitions[step_id];schema=d['input_schema']
        if not d['available']:errors.append(d['reason'])
        if not isinstance(inputs,dict):return {'valid':False,'errors':['inputs must be an object'],'normalized_inputs':{},'scene_required':d['kind']=='camera'}
        if set(inputs)-set(schema['properties']):errors.append('Unsupported inputs: '+', '.join(sorted(set(inputs)-set(schema['properties']))))
        for key in schema['required']:
            if key not in inputs:errors.append('Missing input: '+key)
        for key,v in inputs.items():
            if key not in schema['properties']:continue
            spec=schema['properties'][key]
            try:
                kind=spec['type']
                if kind=='string' and not isinstance(v,str):raise ValueError('must be string')
                if kind=='boolean' and type(v) is not bool:raise ValueError('must be boolean')
                if kind=='number' and (type(v) not in (int,float) or not spec.get('minimum',-float('inf'))<=v<=spec.get('maximum',float('inf'))):raise ValueError('outside allowed numeric range')
                if 'const' in spec and v!=spec['const']:raise ValueError('requires explicit operator confirmation')
                if kind=='string' and not spec.get('minLength',0)<=len(v)<=spec.get('maxLength',100000):raise ValueError('invalid text length')
                if key.endswith('_path'):v=str(self._resolve(v))
                if key=='station_reports':
                    if not isinstance(v,list) or not 1<=len(v)<=100:raise ValueError('requires 1–100 reports')
                    v=[str(self._resolve(p)) for p in v]
                    if any(Path(p).parent.parent != self.root/'results'/'calibration' for p in v):
                        raise ValueError('采集报告必须在 results/calibration/<run>/ 下，以约束求解输出目录')
                normalized[key]=v
            except (OSError,ValueError,TypeError) as exc:errors.append(key+': '+str(exc))
        if step_id=='automatic_capture' and not errors:
            try:
                from capture_calibration_workflow import validate_request
                validate_request(self._read(Path(normalized['request_path'])))
            except (ImportError,AttributeError):errors.append('运动请求验证适配器尚未就绪')
            except (ValueError,TypeError,KeyError) as exc:errors.append(str(exc))
        return {'valid':not errors,'errors':errors,'normalized_inputs':normalized,'scene_required':d['kind'] in ('camera','motion'),
                'scope':d['note'],'calibration_activation':False}

    def _command(self,step,inputs):
        exe=[sys.executable,'-X','utf8'];s=self.scripts
        if step in ('intrinsics','laser_planes'):
            args=exe+[str(s/'solve_turntable_calibration.py'),'intrinsics' if step=='intrinsics' else 'laser']+inputs['station_reports']
            if step=='laser_planes':
                args+=['--intrinsics',inputs['intrinsics_path'],'--exclude-laser-corners-px',str(inputs.get('exclude_laser_corners_px',12))]
                if inputs.get('accepted_stations_only'):args+=['--accepted-stations-only']
            return args
        if step=='rotation_axis':return exe+[str(s/'solve_observed_turntable_axis.py'),inputs['capture_path'],'--intrinsics',inputs['intrinsics_path']]
        if step=='restricted_joint':return exe+[str(s/'fit_restricted_joint_planes.py')]
        if step=='profile_quality':return exe+[str(s/'replay_profile_quality.py')]
        if step=='board_quality_analysis':return exe+[str(s/'analyze_static_board_quality.py'),inputs['capture_report_path']]
        raise ValueError('Step has no offline executor')

    def start_step(self,plan_id,step_id,inputs=None):
        if self._closed:raise ValueError('Workflow service is closing')
        validation=self.validate_step(plan_id,step_id,inputs)
        if not validation['valid']:raise ValueError('; '.join(validation['errors']))
        definition=next(d for d in step_catalog() if d['id']==step_id);jobid=uid();jobdir=self.directory/jobid;jobdir.mkdir()
        runner=FileLease(self.directory/'runner.lock').acquire();hardware_owner='job_'+jobid
        try:
            if definition['kind'] in ('camera','motion'):self.claim_devices(hardware_owner)
            inputs=validation['normalized_inputs'];paths=[]
            for k,v in inputs.items():
                if k.endswith('_path'):paths.append(v)
                elif k=='station_reports':paths.extend(v)
            job={'id':jobid,'plan_id':plan_id,'step_id':step_id,'kind':definition['kind'],'status':'queued','owner_pid':os.getpid(),
                 'created_utc':now(),'updated_utc':now(),'inputs':inputs,'input_hashes':{p:sha(p) for p in paths},'log':str(jobdir/'worker.log'),
                 'outputs':[],'result_path':None,'calibration_activated':False,'cancel_requested':False,'error':None}
            with self._transaction():
                plan=self.get_plan(plan_id);plan['steps'][step_id].update(status='queued',job_id=jobid);plan['updated_utc']=now()
                self._write(self._path('job',jobid),job);self._write(self._path('plan',plan_id),plan)
            event=threading.Event();thread=threading.Thread(target=self._run,args=(job,event,runner,hardware_owner),daemon=False,name='calibration_'+jobid)
            with self._lock:self._jobs[jobid]={'event':event,'thread':thread}
            thread.start();return job
        except BaseException:
            runner.release();self.release_devices(hardware_owner);raise

    def _update_job(self,job,**changes):
        job.update(changes,updated_utc=now())
        with self._transaction():
            self._write(self._path('job',job['id']),job)
            plan=self.get_plan(job['plan_id']);entry=plan['steps'][job['step_id']]
            if entry['job_id']==job['id']:entry['status']=job['status']
            plan['updated_utc']=now();self._write(self._path('plan',plan['id']),plan)

    def _results_snapshot(self):
        paths=[]
        for base in (self.root/'results'/'calibration',self.root/'results'/'reconstruction',self.root/'captures'/'board_quality'):
            if base.is_dir():paths.extend(p for p in base.glob('*/*.json') if p.name in ('report.json','axis.json','candidate_planes.json'))
        return {str(p.resolve()) for p in paths}

    def _job_outputs(self,job):
        """Attribute only explicit executor output, never unrelated directory changes."""
        candidates=[];step=job['step_id']
        direct=job.get('adapter_result',{}).get('report_path');progress=job.get('progress')
        if not direct and isinstance(progress,dict):direct=progress.get('report_path')
        if direct:candidates.append(direct)
        if job['kind']=='offline' and Path(job['log']).is_file():
            with Path(job['log']).open(encoding='utf-8',errors='replace') as stream:
                for line in stream:
                    line=line.strip()
                    if step in ('intrinsics','laser_planes'):
                        match=re.fullmatch(r'(.+[\\/]report\.json) (?:completed|failed)(?: .*)?',line)
                        if match:candidates.append(match.group(1))
                    elif step=='rotation_axis' and line.endswith('axis.json'):candidates.append(line)
                    elif step in ('profile_quality','restricted_joint','board_quality_analysis'):
                        try:value=json.loads(line)
                        except ValueError:continue
                        if isinstance(value,dict):
                            if value.get('report_path'):candidates.append(value['report_path'])
                            elif value.get('output'):candidates.append(str(Path(value['output'])/'report.json'))
        reports=[];outputs=[]
        for candidate in candidates:
            try:path=self._resolve(candidate)
            except (ValueError,OSError):continue
            if path.name not in ('report.json','axis.json'):continue
            reports.append(str(path))
            outputs.extend(str(p.resolve()) for p in path.parent.iterdir() if p.is_file() and p.resolve().is_relative_to(self.root))
        return sorted(set(outputs)),reports[-1] if reports else None

    def _run(self,job,event,runner,hardware_owner):
        before=self._results_snapshot();cancel_path=self.directory/job['id']/'cancel.request';process=None
        try:
            self._update_job(job,status='running')
            for p,h in job['input_hashes'].items():
                if sha(p)!=h:raise ValueError('Input changed after validation: '+p)
            with Path(job['log']).open('w',encoding='utf-8',buffering=1) as log:
                if job['kind'] in ('camera','motion'):
                    # Same process owns camera and OS hardware lease, including crash teardown.
                    import inspect
                    if job['kind']=='camera':
                        import capture_static_board_quality as adapter
                        argv=['--scene-ready']+(['--sweep'] if job['step_id']=='exposure_sweep' else [])
                    else:
                        import capture_calibration_workflow as adapter
                        argv=['--request-file',job['inputs']['request_path']]
                    signature=inspect.signature(adapter.main)
                    if 'argv' not in signature.parameters or 'cancel_event' not in signature.parameters:
                        raise ValueError('静态采集入口尚未提供协作取消；拒绝启动硬件')
                    def watch_cancel():
                        while not event.wait(.1):
                            if cancel_path.exists():event.set();break
                    watcher=threading.Thread(target=watch_cancel,daemon=True);watcher.start()
                    def on_progress(value):
                        # Progress logging must never interrupt hardware cleanup.
                        try:
                            log.write(json.dumps(value,ensure_ascii=False)+'\n')
                            self._update_job(job,progress=value)
                        except Exception:pass
                    kwargs={'argv':argv,'cancel_event':event}
                    if 'on_progress' in signature.parameters:kwargs['on_progress']=on_progress
                    with worker_output(log):result=adapter.main(**kwargs)
                    code=0 if not isinstance(result,dict) or result.get('status') not in ('failed','error') else 1
                    if isinstance(result,int):code=result
                    if isinstance(result,dict):self._update_job(job,adapter_result=result)
                else:
                    env=dict(os.environ,LUMA_DATA_DIR=str(self.root),PYTHONUNBUFFERED='1')
                    process=subprocess.Popen(self._command(job['step_id'],job['inputs']),cwd=self.root,env=env,
                                             stdout=log,stderr=subprocess.STDOUT,shell=False,
                                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    self._update_job(job,child_pid=process.pid)
                    while process.poll() is None:
                        if event.wait(.1) or cancel_path.exists():
                            event.set();self._update_job(job,status='cancel_requested',cancel_requested=True)
                            # Only allow-listed pure offline children may be terminated.
                            process.terminate();process.wait(timeout=10);break
                    code=process.returncode
            outputs,result_path=self._job_outputs(job)
            if job['kind'] in ('camera','motion') and code not in (0,130):status='failed'
            elif event.is_set() or cancel_path.exists() or code==130:status='cancelled'
            elif code==0:status='completed'
            else:status='failed'
            for p,h in job['input_hashes'].items():
                if sha(p)!=h:raise ValueError('Source input changed during job: '+p)
            self._update_job(job,status=status,exit_code=code,outputs=outputs,result_path=result_path,
                             unattributed_new_reports=sorted((self._results_snapshot()-before)-set(outputs)),
                             finished_utc=now(),error=None if status!='failed' else '执行器失败；查看worker.log及保留的失败报告')
        except BaseException as exc:
            # A failed stop/restore is a failure even if cancellation was requested.
            outputs,result_path=self._job_outputs(job)
            self._update_job(job,status='cancelled' if isinstance(exc,InterruptedError) else 'failed',error=str(exc),finished_utc=now(),
                             outputs=outputs,result_path=result_path,
                             unattributed_new_reports=sorted((self._results_snapshot()-before)-set(outputs)))
        finally:
            event.set();self.release_devices(hardware_owner);runner.release()

    def get_job(self,job_id):
        job=self._read(self._path('job',job_id));path=Path(job['log'])
        if path.is_file():
            with path.open('rb') as stream:stream.seek(max(0,path.stat().st_size-16000));job['log_tail']=stream.read().decode('utf-8',errors='replace')
        else:job['log_tail']=''
        return job

    def cancel_job(self,job_id):
        with self._transaction():
            job=self._read(self._path('job',job_id))
            if job['status'] not in ACTIVE:return job
            (self.directory/job_id/'cancel.request').touch(exist_ok=True)
            job.update(cancel_requested=True,status='cancel_requested',updated_utc=now());self._write(self._path('job',job_id),job)
        with self._lock:
            if job_id in self._jobs:self._jobs[job_id]['event'].set()
        return job

    def attach_result(self,plan_id,step_id,path):
        path=self._resolve(path);report=self._read(path)
        if not isinstance(report,dict):raise ValueError('Result must be a JSON object')
        with self._transaction():
            plan=self.get_plan(plan_id)
            if step_id not in plan['steps']:raise ValueError('Unknown step')
            entry=plan['steps'][step_id]
            if entry['status'] in ACTIVE:raise ValueError('不能在任务运行中替换结果关联')
            entry['reports'].append({'path':str(path),'sha256':sha(path),'attached_utc':now(),'review_status':'unreviewed'})
            entry['status']='result_attached_unreviewed';plan['updated_utc']=now();self._write(self._path('plan',plan_id),plan)
        return plan

    def close(self):
        self._closed=True
        with self._lock:jobs=list(self._jobs.items())
        for jobid,record in jobs:
            if record['thread'].is_alive():self.cancel_job(jobid)
        # Cooperatively wait for camera finally/SDK release. Never terminate a hardware thread.
        for _,record in jobs:record['thread'].join(timeout=30)
        with self._lock:
            for owner in list(self._devices):
                if not owner.startswith('job_'):self.release_devices(owner)
