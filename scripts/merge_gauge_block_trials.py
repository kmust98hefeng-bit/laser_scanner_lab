"""Combine an original gauge-block run and its anchored continuation, preserving failures."""
import argparse, hashlib, json
from pathlib import Path
from scanner_app.core import ROOT, run_id, utc_now


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('continuation',type=Path)
    args=parser.parse_args()
    paths=[args.original.resolve(),args.continuation.resolve()]
    raw=[p.read_bytes() for p in paths]
    reports=[json.loads(b) for b in raw]
    anchor=reports[1]['continuation_from']
    if Path(anchor['path']).resolve()!=paths[0] or anchor['sha256']!=hashlib.sha256(raw[0]).hexdigest():
        raise ValueError('Continuation is not anchored to this original run')
    plans=[]
    for report in reports:
        b=Path(report['plan']['path']).read_bytes()
        if hashlib.sha256(b).hexdigest()!=report['plan']['sha256']:raise ValueError('Plan changed')
        plans.append(json.loads(b))
    for key in ('camera_matrix','distortion','laser_planes','axis','axis_point_mm','encoder_radians_per_count','roi_reference_xyz_mm','inputs'):
        if plans[0][key]!=plans[1][key]:raise ValueError('Frozen geometry/reference mismatch: '+key)
    result={'status':'derived_capture_manifest','created_utc':utc_now(),'plan':reports[1]['plan'],
            'source_reports':[],'groups':{},'stations':[],'stationary_checks':{},'motions':[],
            'omitted_groups':[],'note':'All raw captures retained. Only accepted stations with two usable stripes enter reconstruction; no residual-based point removal.'}
    for index,(path,b,report) in enumerate(zip(paths,raw,reports)):
        result['source_reports'].append({'path':str(path),'sha256':hashlib.sha256(b).hexdigest(),
                                        'status':report['status'],'error':report.get('error')})
        result['motions'].extend(report['motions'])
        stations={s['name']:s for s in report['stations']}
        for label,frames in report['groups'].items():
            name=f'run_{index}_{label}'
            for frame in frames:
                if hashlib.sha256(Path(frame['image']).read_bytes()).hexdigest()!=frame['image_sha256']:raise ValueError('Raw changed')
            result['groups'][name]=frames
            station=stations.get(label)
            if not station or not station.get('stripe_counts'):
                result['omitted_groups'].append({'group':name,'reason':station.get('stripe_error') if station else report.get('error'),
                                                 'raw_image_count':len(frames)})
                continue
            result['stations'].append(dict(station,name=name,source_report_index=index,source_station=label))
            result['stationary_checks'][name]=report['stationary_checks'][label]
    output=ROOT/'results/scans'/(run_id()+'_gauge_block_combined')
    output.mkdir(parents=True)
    target=output/'report.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)
    print(json.dumps({'usable_stations':len(result['stations']),'omitted_groups':result['omitted_groups']}))


if __name__=='__main__':main()
