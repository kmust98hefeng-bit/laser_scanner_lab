"""Controlled stereo extension of the restricted two-light-plane objective on the current rig."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import triangulate
from compare_stereo_joint_planes import BASE, evaluate, load_images
from compare_subpixel_checker_planes import FIT, TEST, PRIOR
from diagnose_stereo_stripe_stations import CAL, LABELS, STEREO, digest, intersect, read, rms
from fit_restricted_joint_planes import decode, gaps
from scanner_app.core import run_id
from test_stereo_metric_constraints import prepare


def frozen_blocks(train, baseline, R, t):
    views = []
    for j in range(2):
        start = np.stack([baseline[j,k] for k in range(2)])
        pivots, bases, observations = [], [], []
        for k,p in enumerate(start):
            groups = [intersect(pair[j]['rays'][k],pair[j]['mono']) for pair in train]
            raw = np.concatenate(groups)@p[:3]+p[3]
            scale = max(.01,rms(raw))
            cutoff = max(.01,2.5*1.4826*np.median(abs(raw-np.median(raw))))
            for g in groups:
                w = np.minimum(1,cutoff/np.maximum(abs(g@p[:3]+p[3]),1e-12))
                observations.append((k,g,np.sqrt(w/(w.sum()*len(groups)))/scale))
            pivots.append(np.mean([g.mean(0) for g in groups],axis=0))
            bases.append(null_space(p[None,:3]))
        cross = np.concatenate([pair[j]['cross'] for pair in train if pair[j]['cross'] is not None])
        cross_scale = max(.02,rms(gaps(cross,start)))
        views.append(dict(start=start,pivots=pivots,bases=bases,observations=observations,
                          cross=cross,cross_weight=1/(cross_scale*np.sqrt(len(cross)))))
    blocks = []
    for k in range(2):
        samples = []
        for pair in train:
            for j in range(2):
                a,b = pair[j]['paired_rays'][k]
                truth = triangulate(a[:,:2],b[:,:2],R,t)
                assert (truth[:,2]>0).all() and ((truth@R.T+t)[:,2]>0).all()
                pa = intersect(a,baseline[0,k])
                pb = (intersect(b,baseline[1,k])-t)@R
                samples.append((a,b,truth,[np.mean(np.sum(r*r,axis=1)) for r in (pa-truth,pb-truth,pa-pb)]))
        scales = np.maximum(.02,np.sqrt(np.mean([s[3] for s in samples],axis=0)))
        for a,b,truth,_ in samples:
            blocks.append((k,a,b,truth,1/(scales*np.sqrt(len(samples)*len(a)))))
    return views, blocks


def solve(views,blocks,R,t,*,cross,anchor,match):
    def planes(x):
        return np.stack([decode(x[6*j:6*j+6],v['start'],v['pivots'],v['bases']) for j,v in enumerate(views)])
    def residual(x):
        p = planes(x)
        parts = [.1*x]
        for j,v in enumerate(views):
            for k,g,w in v['observations']:
                parts.append((g@p[j,k,:3]+p[j,k,3])*w)
            if cross:
                parts.append(gaps(v['cross'],p[j])*v['cross_weight'])
        if anchor or match:
            for k,a,b,truth,w in blocks:
                pa = intersect(a,p[0,k])
                pb = (intersect(b,p[1,k])-t)@R
                if anchor:
                    parts.extend([((pa-truth)*w[0]).ravel(),((pb-truth)*w[1]).ravel()])
                if match:
                    parts.append(((pa-pb)*w[2]).ravel())
        return np.concatenate(parts)
    x0 = np.zeros(12)
    sol = least_squares(residual,x0,bounds=(-1.,1.),xtol=1e-11,ftol=1e-11,gtol=1e-10,max_nfev=500)
    if not sol.success or not np.isfinite(sol.x).all():
        raise ValueError(sol.message)
    p = planes(sol.x)
    return {(j,k):p[j,k] for j in range(2) for k in range(2)},dict(
        normalized_parameters=sol.x.tolist(),active_bounds=int((abs(sol.x)>.999).sum()),
        cost=sol.cost,iterations=sol.nfev)


def main():
    base,st = read(BASE),read(STEREO)
    assert digest(STEREO)==base['stereo_sha256'] and tuple(base['fit'])==FIT and tuple(base['heldout'])==TEST
    R,t = np.array(st['R']), np.array(st['t_mm'])
    models = [(np.array(d['camera_matrix']),np.array(d['distortion'])) for d in map(read,st['intrinsics_files'])]
    seed = {(p['camera'],LABELS.index(p['branch'])):np.array(p['coefficients']) for p in base['planes']
            if p['fit_region']=='white' and p['center']=='new'}
    fit_frames = [f for f in base['frames'] if f['role']=='fit']
    data = load_images(dict(base,frames=fit_frames),models)
    assert set(data)=={(s,0) for s in FIT}
    _,counts = prepare(data,models,R,t)
    views,blocks = frozen_blocks([data[s,0] for s in FIT],seed,R,t)
    out = CAL/(run_id()+'_restricted_stereo_extension')
    out.mkdir()
    methods = dict(white_sequential=seed)
    settings = {
        'original_joint':dict(cross=True,anchor=False,match=False),
        'joint_plus_match':dict(cross=True,anchor=False,match=True),
        'sequential_stereo_anchors':dict(cross=False,anchor=True,match=False),
        'joint_plus_anchors':dict(cross=True,anchor=True,match=False),
        'joint_plus_anchors_and_match':dict(cross=True,anchor=True,match=True)}
    solutions = {}
    for name,opts in settings.items():
        methods[name],solutions[name] = solve(views,blocks,R,t,**opts)
    history = Path(__file__).with_name('fit_restricted_joint_planes.py')
    payload = dict(status='offline_candidates',original_objective=str(history),objective_sha256=digest(history),
        base=str(BASE),base_sha256=digest(BASE),stereo=str(STEREO),stereo_sha256=digest(STEREO),
        fit=FIT,heldout=TEST,fit_frames=fit_frames,training_support=counts,settings=settings,solutions=solutions,
        protocol='Current white subpixel seed planes, identical native monochrome board poses, frame-balanced plane-incidence, frozen Huber weights and training-only scales, native z difference on each within-camera laser crossing, normalized parameter prior 0.1; historical decoder and bounds unchanged. Six parameters per camera, no new degrees of freedom. Positive depth and unique continuous white stripe epipolar matches in both directions. Extra terms are normalized full XYZ distances to triangulated matched stripe points (anchors), and/or between the A and B reconstructed points (match). Scales fixed from seed equal-station/equal-view mean squared distances separately per branch and term, minimum 0.02 mm. No grid search. Anchor and match share image sources. Output uses native OpenCV frames in mm.',
        stereo_training_scales_mm=[dict(branch=LABELS[k],A_to_anchor=float(1/(w[0]*np.sqrt(len(FIT)*2*len(a)))),
                    B_to_anchor=float(1/(w[1]*np.sqrt(len(FIT)*2*len(a)))),
                    A_to_B=float(1/(w[2]*np.sqrt(len(FIT)*2*len(a))))) for k,a,b,truth,w in (blocks[0],blocks[-1])],
        planes={name:[dict(camera=j,branch=LABELS[k],coefficients=p.tolist()) for (j,k),p in pp.items()]
                for name,pp in methods.items()})
    model_file = out/'models.json'
    model_file.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    model_hash = digest(model_file)
    inventory = pd.read_csv(PRIOR/'measurements.csv')
    extra = inventory[(~inventory.station.isin(FIT+TEST)) & (inventory.branch==0)]
    supplement = tuple(sorted(extra.station.unique()))
    frames = [f for f in base['frames'] if f['role']=='holdout']
    frames += [dict(station=r.station,repeat=r.repeat,camera=r.camera,role='supplemental',
                    path=r.image,sha256=r.image_sha256) for r in extra.itertuples()]
    assert not ({f['sha256'] for f in frames}&{f['sha256'] for f in fit_frames})
    test = load_images(dict(base,frames=frames),models,supplemental=supplement)
    assert set(test)=={(s,i) for s in TEST+supplement for i in range(3)}
    d = evaluate(test,methods,models,R,t,stations=TEST+supplement)
    d['split'] = np.where(d.station.isin(TEST),'heldout','supplemental')
    keys = ['station','repeat','metric','camera','branch']
    assert (d.groupby(keys).n.nunique()==1).all()
    assert digest(model_file)==model_hash
    d.to_csv(out/'measurements.csv',index=False)
    summary = d.groupby(['split','repeat','metric','camera','branch','method']).agg(n=('n','sum'),
                stations=('rms_mm','count'),rms_mm=('rms_mm',lambda x:rms(x.dropna()) if x.count() else None))
    summary.to_csv(out/'summary.csv')
    check = pd.read_csv(CAL/'20261125_122504_05eb0db1_stereo_metric_constraints/heldout.csv')
    old = check[check.method=='previous']
    replay = d[(d.method=='white_sequential')&(d.split=='heldout')].merge(old,on=keys,validate='one_to_one')
    assert len(replay)==len(old) and np.array_equal(replay.n_x,replay.n_y)
    np.testing.assert_allclose(replay.rms_mm_x,replay.rms_mm_y,atol=1e-8,rtol=0,equal_nan=True)
    (out/'audit.json').write_text(json.dumps(dict(model_sha256=model_hash,baseline_rows_verified=len(replay),
        fit_stations=FIT,heldout_stations=TEST,supplemental_records=supplement,evaluation_frames=frames,
        common_support_verified=True)),encoding='utf-8')
    print(out)


if __name__=='__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
