"""Compare a frozen axis model's subpixel board motion with encoder and camera repeats."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import shift

from p100s_internal_speed import encoder_phase, encoder_phase_delta


def read(path):
    return json.loads(Path(path).read_bytes())


def load_frame(record):
    p = Path(record['image'])
    payload = p.read_bytes()
    meta = read(p.with_suffix('.json'))
    digest = hashlib.sha256(payload).hexdigest()
    if digest != record.get('image_sha256',record.get('sha256')) or digest != meta['image_sha256']:
        raise ValueError(f'Image hash mismatch {p}')
    return cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_GRAYSCALE), meta


def sensitivities(corners, model):
    intr_path = Path(model['inputs']['intrinsics']['path'])
    if hashlib.sha256(intr_path.read_bytes()).hexdigest() != model['inputs']['intrinsics']['sha256']:
        raise ValueError('Intrinsics hash mismatch')
    intr = read(intr_path)
    k, d = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    obj = np.zeros((88,3))
    obj[:,:2] = np.mgrid[0:11,0:8].T.reshape(-1,2)*10
    ok, r, t = cv2.solvePnP(obj,corners,k,d)
    if not ok:
        raise ValueError('No checkerboard pose')
    cam = obj @ cv2.Rodrigues(r)[0].T + t.ravel()
    a, p = np.array(model['axis_camera']), np.array(model['point_camera_mm'])
    scale = model['encoder_angle_model']['radians_per_count']
    xy = []
    for count in (-100,100):
        xyz = (cam-p) @ cv2.Rodrigues(a*(count*scale))[0].T+p
        xy.append(cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2))
    return (xy[1]-xy[0])/200


def patches(frame, centers):
    return np.stack([frame[y-12:y+13,x-12:x+13] for x,y in centers]).astype(float)


def estimate(before, after, field):
    # One local translation per corner, coupled by the one-parameter axis model.
    # Remove a brightness offset and contrast change independently in each patch.
    mid = (before+after)/2
    gx = (mid[:,2:-2,3:-1]-mid[:,2:-2,1:-3])/2
    gy = (mid[:,3:-1,2:-2]-mid[:,1:-3,2:-2])/2
    deriv = -(gx*field[:,0,None,None]+gy*field[:,1,None,None])
    intensity = mid[:,2:-2,2:-2]
    intensity = intensity-intensity.mean(axis=(1,2),keepdims=True)
    def residual(arr):
        arr = arr-arr.mean(axis=(1,2),keepdims=True)
        slope = np.sum(arr*intensity,axis=(1,2))/np.sum(intensity**2,axis=(1,2))
        return arr - slope[:,None,None]*intensity
    x = residual(deriv)
    y = residual((after-before)[:,2:-2,2:-2])
    return float(np.sum(x*y)/np.sum(x*x))


def analyze(args):
    stopped, after, zero = read(args.stopped), read(args.after), read(args.zero)
    control_sources = [read(p) for p in args.controls] + [stopped,after]
    result = {'inputs':vars(args).copy(),'cameras':{}}
    result['inputs'] = {k:[str(a) for a in v] if isinstance(v,list) else str(v)
                        for k,v in result['inputs'].items()}
    for path in args.axis:
        model = read(path)
        sn = model['camera_serial']
        def group(report, label):
            key = label if sn == report['camera']['serial'] else report['stereo_stations'][label]['secondary_group']
            frames = report['groups'][key]
            corners = np.array(frames[0]['corners_px'])
            field = sensitivities(corners,model)
            xy = np.rint(corners).astype(int)
            ims = [load_frame(f) for f in frames]
            if any(meta['camera']['serial'] != sn for _,meta in ims):
                raise ValueError('Camera mismatch')
            return field, xy, [patches(im,xy) for im,_ in ims], ims[0][1]
        controls,control_encoder_changes = [],[]
        for report in control_sources:
            for station in report['stations']:
                lab = station['name']
                field, _, ps,_ = group(report,lab)
                key = lab if sn == report['camera']['serial'] else report['stereo_stations'][lab]['secondary_group']
                mon = report['stationary_checks'][key]['motor_samples']
                for i in (1,2):
                    controls.append(estimate(ps[0],ps[i],field))
                    control_encoder_changes.append(encoder_phase_delta(encoder_phase(mon[0]['encoder_words']),
                                                              encoder_phase(mon[2*i]['encoder_words'])))
        last = stopped['stations'][-1]['name']
        field,xy,pre,meta0 = group(stopped,last)
        label = 'station_00' if sn == after['camera']['serial'] else after['stereo_stations']['station_00']['secondary_group']
        post_images = [load_frame(f) for f in after['groups'][label]]
        avg = np.mean(pre,axis=0)
        observed = estimate(avg,np.mean([patches(im,xy) for im,_ in post_images],axis=0),field)
        moved = np.stack([shift(p,-35*v[::-1],order=3,mode='nearest') for p,v in zip(avg,field)])
        recovered = estimate(avg,moved,field)
        enc = lambda meta: encoder_phase(meta['motor_feedback_before']['encoder_words'])
        fields_rms = float(np.sqrt(np.mean(np.sum(field**2,axis=1))))
        zfield,zxy,_,_ = group(stopped,args.zero_station)
        rows = zero['images'][sn]
        baseline = next(f for f in rows if f['phase']=='before')
        anchor = patches(load_frame(baseline)[0],zxy)
        samples = [s['stamp_ns'] for s in zero['samples'] if s['phase']=='qualifying']
        offsets = zero['trial']['zero_reference_encoder_offsets']
        matched=[]
        for f in rows:
            if not f['phase'].startswith('enabled_'):
                continue
            im,m = load_frame(f)
            i = int(np.searchsorted(samples,m['trigger_perf_counter_ns'],side='right')-1)
            j = int(np.searchsorted(samples,m['received_perf_counter_ns']))
            if not 0<=i<=j<len(offsets):
                raise ValueError('Frame outside verified enable window')
            matched.append({'frame':f['phase'],'encoder_samples_bracketing_frame':offsets[i:j+1],
                            'optical_equivalent_counts':estimate(anchor,patches(im,zxy),zfield)})
        result['cameras'][sn] = {
            'model':str(path),'expected_rms_px_for_35_counts':fields_rms*35,
            'angle_deg_for_35_counts':35*model['encoder_angle_model']['degrees_per_count'],
            'controls_equivalent_counts':controls,'controls_encoder_delta_counts':control_encoder_changes,
            'control_p95_abs_equivalent_counts':float(np.percentile(np.abs(controls),95)),
            'synthetic_minus35_recovered_counts':recovered,
            'actual_pre_to_post_encoder_counts':encoder_phase_delta(enc(meta0),enc(post_images[0][1])),
            'actual_pre_to_post_optical_equivalent_counts':observed,
            'previous_enabled_frames':matched}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('stopped','after','zero','output'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--controls',type=Path,nargs='+',required=True)
    parser.add_argument('--zero-station',required=True,help='Board station during this zero-only check')
    parser.add_argument('--axis',type=Path,nargs=2,required=True)
    args = parser.parse_args()
    result = analyze(args)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for sn, values in result['cameras'].items():
        print(sn,{k:v for k,v in values.items() if k not in ('controls_equivalent_counts','controls_encoder_delta_counts')})
