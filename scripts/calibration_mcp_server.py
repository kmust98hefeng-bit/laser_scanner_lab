"""Local newline-delimited JSON-RPC MCP stdio service for calibration workflows.

Implements MCP 2025-03-26 (and negotiates 2024-11-05). No network listener,
shell tool, calibration activation or unbounded movement command is exposed.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def schemas():
    string={'type':'string'}
    def schema(properties=None,required=()):return {'type':'object','properties':properties or {},'required':list(required),'additionalProperties':False}
    site_names=('board_fixed','travel_clear','operator_at_estop','independent_link_loss_stop_available','camera_lens_fixed')
    request_fields={'schema_version':{'type':'integer','const':1},'request_id':{'type':'string','pattern':'^[a-zA-Z0-9_-]{8,80}$'},
                    'mode':{'type':'string','enum':['intrinsics','laser','axis']},'direction':{'type':'string','enum':['forward','reverse']},
                    'stations':{'type':'integer','minimum':1,'maximum':11},'laser_state':{'type':'string','enum':['off','both_on']},
                    'confirmed_utc':{'type':'string','description':'Actual timezone-aware human confirmation time; never invent it.'},
                    'confirmation_text':{'type':'string','minLength':1,'maxLength':1000},
                    'site':schema({name:{'type':'boolean','const':True} for name in site_names},site_names)}
    return [
        ('calibration_capabilities','Inspect available stages, limits and input schemas. No device access.',schema(),True),
        ('calibration_list_plans','List persisted calibration workflows.',schema(),True),
        ('calibration_create_plan','Create a workflow with immutable calibration outputs; no device access.',schema({'name':string},('name',)),False),
        ('calibration_get_plan','Read one workflow and its stage results.',schema({'plan_id':string},('plan_id',)),True),
        ('calibration_prepare_capture_request','Validate and save supplied real operator declarations as a request file; never fabricate confirmations. Does not access hardware, execute motion or consume the single-use request id. Existing request files are never overwritten.',schema({'request':schema(request_fields,tuple(request_fields))},('request',)),False),
        ('calibration_read_report','Read a JSON report inside results/ or captures/, with hash and field names. Defaults to small summary fields; select explicit top-level keys for coverage/evidence. Reading is not validation or approval.',schema({'path':string,'keys':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':20}},('path',)),True),
        ('calibration_validate_step','Validate stage input and capability availability. Does not execute devices or declare physical readiness.',schema({'plan_id':string,'step_id':string,'inputs':{'type':'object'}},('plan_id','step_id','inputs')),True),
        ('calibration_start_step','Start one asynchronous stage. Hardware is disabled unless the server was launched with --allow-hardware; camera needs current operator confirmation and motion needs a fresh single-use confirmed request. Never invent confirmations.',schema({'plan_id':string,'step_id':string,'inputs':{'type':'object'}},('plan_id','step_id','inputs')),False),
        ('calibration_get_job','Poll asynchronous stage status, progress log and output paths. completed means processing ended, not accuracy certified.',schema({'job_id':string},('job_id',)),True),
        ('calibration_cancel_job','Request cancellation. Hardware cancellation is cooperative and completes only after existing stop/restore logic returns; never kill a hardware process.',schema({'job_id':string},('job_id',)),False),
        ('calibration_attach_result','Attach an existing report as UNREVIEWED; cannot mark calibration valid or overwrite active parameters.',schema({'plan_id':string,'step_id':string,'path':string},('plan_id','step_id','path')),False),
    ]


class MCPServer:
    def __init__(self,service):self.service=service;self.initialized=False
    def error(self,identity,code,message):return {'jsonrpc':'2.0','id':identity,'error':{'code':code,'message':message}}
    def dispatch(self,message):
        if isinstance(message,list):
            if not message:return self.error(None,-32600,'Empty JSON-RPC batch')
            values=[self.dispatch(v) for v in message];return [v for v in values if v is not None] or None
        if not isinstance(message,dict) or message.get('jsonrpc')!='2.0' or not isinstance(message.get('method'),str):return self.error(None,-32600,'Invalid JSON-RPC request')
        method=message['method'];identity=message.get('id');notification='id' not in message;params=message.get('params',{})
        if notification:return None
        if not isinstance(params,dict):return self.error(identity,-32602,'params must be an object')
        if method=='initialize':
            requested=params.get('protocolVersion');version=requested if requested in ('2025-03-26','2024-11-05') else '2025-03-26';self.initialized=True
            result={'protocolVersion':version,'capabilities':{'tools':{'listChanged':False}},'serverInfo':{'name':'luma-calibration','version':'0.1.0'},
                    'instructions':'Read calibration_capabilities first. Use stage validation before execution and poll jobs. Preserve operator confirmations and active calibration. Physical tasks require the human scene state; do not fabricate it.'}
        elif method=='ping':result={}
        elif not self.initialized:return self.error(identity,-32002,'Initialize first')
        elif method=='tools/list':
            result={'tools':[{'name':name,'description':description,'inputSchema':schema,
                              'annotations':{'readOnlyHint':readonly,'destructiveHint':not readonly,'openWorldHint':False}}
                             for name,description,schema,readonly in schemas()]}
        elif method=='tools/call':
            name=params.get('name');arguments=params.get('arguments',{});catalog={v[0]:v for v in schemas()}
            if name not in catalog:return self.error(identity,-32602,'Unknown tool')
            if not isinstance(arguments,dict):return self.error(identity,-32602,'arguments must be an object')
            schema=catalog[name][2]
            if set(arguments)-set(schema['properties']) or set(schema['required'])-set(arguments):return self.error(identity,-32602,'Unexpected or missing tool arguments')
            for key,value in arguments.items():
                kind=schema['properties'][key]['type']
                if (kind=='string' and not isinstance(value,str)) or (kind=='object' and not isinstance(value,dict)) or (kind=='array' and not isinstance(value,list)):return self.error(identity,-32602,'Invalid argument type: '+key)
            methods={'calibration_capabilities':'capabilities','calibration_list_plans':'list_plans','calibration_create_plan':'create_plan',
                     'calibration_get_plan':'get_plan','calibration_validate_step':'validate_step','calibration_start_step':'start_step',
                     'calibration_get_job':'get_job','calibration_cancel_job':'cancel_job','calibration_attach_result':'attach_result'}
            methods.update(calibration_prepare_capture_request='prepare_capture_request',calibration_read_report='read_report')
            try:
                value=getattr(self.service,methods[name])(**arguments)
                result={'content':[{'type':'text','text':json.dumps(value,ensure_ascii=False,allow_nan=False)}],'isError':False}
            except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
                result={'content':[{'type':'text','text':str(exc)}],'isError':True}
        else:return self.error(identity,-32601,'Method not found')
        return {'jsonrpc':'2.0','id':identity,'result':result}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--allow-hardware',action='store_true',help='Enable only guarded physical adapters; scene confirmations are still required')
    p.add_argument('--demo',action='store_true');args=p.parse_args()
    root=args.data_dir.resolve();os.environ['LUMA_DATA_DIR']=str(root)
    from scanner_app.calibration_workflow import WorkflowService
    service=WorkflowService(root,demo=args.demo,hardware_allowed=args.allow_hardware);server=MCPServer(service)
    # Save original stdout before a hardware worker redirects script logging.
    output=sys.stdout
    if hasattr(output,'reconfigure'):output.reconfigure(encoding='utf-8',errors='strict',line_buffering=True)
    if hasattr(sys.stdin,'reconfigure'):sys.stdin.reconfigure(encoding='utf-8',errors='strict')
    try:
        while True:
            line=sys.stdin.readline(2*1024*1024+1)
            if not line:break
            if len(line)>2*1024*1024:
                response=server.error(None,-32600,'Request exceeds 2 MiB')
                while line and not line.endswith('\n'):line=sys.stdin.readline(2*1024*1024)
            else:
                try:response=server.dispatch(json.loads(line))
                except (ValueError,UnicodeError):response=server.error(None,-32700,'Invalid JSON')
                except Exception as exc:response=server.error(None,-32603,'Internal error: '+str(exc))
            if response is not None:output.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+'\n');output.flush()
    finally:service.close()


if __name__=='__main__':main()
