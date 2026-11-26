"""Paired replay of stripe extraction, fusion and a stationary bracketed-exposure pilot."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import stereo_board_mesh, project, und
from compare_stereo_joint_planes import BASE
from compare_subpixel_checker_planes import FIT, TEST, PRIOR, extract, score_dist
from diagnose_stereo_stripe_stations import CAL, FOLDERS, LABELS, STEREO, digest, intersect, rays, read, rms
from scanner_app.core import run_id
from scanner_app.laser_calibration import _fit_plane
from solve_turntable_calibration import detect_stripe_masked_board, laser_free_corners, stereo_board_stripes


def skeleton_ridge(im,e):
    # Straighten the stripe on a 1.5 px tangent x 1 px normal sampling lattice.
    x = np.arange(-12.,13.)
    uv = (e['center'][:,None,:]+x[None,:,None]*e['normal']).astype(np.float32)
    raw = cv2.remap(im.astype(np.float32),uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR)
    lo,hi = np.median(raw[:,:3],axis=1),np.median(raw[:,-3:],axis=1)
    signal = raw-lo[:,None]-(hi-lo)[:,None]*(x+11)/22
    delta = np.zeros(len(raw))
    accepted = np.zeros(len(raw),bool)
    for g in np.split(np.arange(len(raw)),np.flatnonzero(np.diff(e['ids'])!=1)+1):
        if len(g)<3:
            continue
        s = signal[g]
        peak = s[:,5:20].max(1)
        binary = (s>np.maximum(3.,.4*peak[:,None])) & (peak[:,None]>=5) & (raw[g].max(1)[:,None]<254)
        sk = skeletonize(binary)
        row,col = np.where(sk & (abs(x)<=7))
        if not len(row):
            continue
        # Deterministic skeleton seed nearest the original image-only line proposal.
        order = np.lexsort((abs(x[col]),row))
        _,first = np.unique(row[order],return_index=True)
        sel = order[first]
        row,col = row[sel],col[sel]
        def derivative(a,b):
            return gaussian_filter(s.astype(float),(2/1.5,2),order=(a,b),mode='nearest')[row,col]/(1.5**a)
        xx,xy,yy = derivative(2,0),derivative(1,1),derivative(0,2)
        matrices = np.stack([xx,xy,xy,yy],axis=1).reshape(-1,2,2)
        vals,vecs = np.linalg.eigh(matrices)
        normal = vecs[:,:,0]
        gradient = np.c_[derivative(1,0),derivative(0,1)]
        denom = vals[:,0]*normal[:,1]
        step = np.divide(-(gradient*normal).sum(1),denom,out=np.full(len(row),np.inf),where=abs(denom)>1e-8)
        valid = (vals[:,0]<0)&(abs(normal[:,1])>.7)&(abs(step)<=2)&(abs(x[col]+step)<7)
        indices = g[row[valid]]
        accepted[indices] = True
        delta[indices] = x[col[valid]]+step[valid]
    e['ridge'] = e['center']+delta[:,None]*e['normal']
    e['ridge_ok'] = accepted


def trace_variance(uv,model,plane):
    total = np.zeros(len(uv))
    for step in np.eye(2):
        diff = intersect(rays(uv+.5*step,model),plane)-intersect(rays(uv-.5*step,model),plane)
        total += (diff*diff).sum(1)
    return total


def fusion(pair,models,planes,R,t,ref):
    tx,ty,tz = t
    E = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    result = []
    _,_,center,basis,mesh = ref
    normal = np.cross(*basis)
    for k in range(2):
        for region in ('white','edge','all'):
            uv,q,ids = [],[],[]
            for j in range(2):
                e = pair[j][k]
                ok = e['new_ok'].copy()
                if region!='all':
                    ok &= e['region']==region
                uv.append(e['new'][ok])
                q.append(e['center_var'][ok])
                ids.append(e['ids'][ok])
            if not len(uv[0]) or len(uv[1])<2:
                continue
            a,b = (und(p,m) for p,m in zip(uv,models))
            links = (np.diff(ids[1])==1)&(np.linalg.norm(np.diff(uv[1],axis=0),axis=1)<2.9)
            source,other,other_var = [],[],[]
            for i,line in enumerate(np.c_[a,np.ones(len(a))]@E.T):
                z = b@line[:2]+line[2]
                hits = np.flatnonzero(links & ((z[:-1]>0)!=(z[1:]>0)))
                if len(hits)==1:
                    h = hits[0]
                    f = z[h]/(z[h]-z[h+1])
                    source.append(i)
                    other.append(b[h]+f*(b[h+1]-b[h]))
                    other_var.append(q[1][h]+f*(q[1][h+1]-q[1][h]))
            if not source:
                continue
            rr = np.c_[other,np.ones(len(other))]
            primary = intersect(rays(uv[0][source],models[0]),planes[0,k])
            secondary = (intersect(rr,planes[1,k])-t)@R
            vp = trace_variance(uv[0][source],models[0],planes[0,k])
            vs = trace_variance(project(rr,models[1]),models[1],planes[1,k])
            within = (mesh.find_simplex((primary-center)@basis.T)>=0)&(mesh.find_simplex((secondary-center)@basis.T)>=0)
            wp = vp*q[0][source]
            ws = vs*np.array(other_var)
            for method,w in [('primary',1.),('secondary',0.),('equal',.5),('geometry',vs/(vp+vs)),('quality_geometry',ws/(wp+ws))]:
                w = np.broadcast_to(w,len(source))[:,None]
                h = ((w*primary+(1-w)*secondary)[within]-center)@normal
                if len(h):
                    result.append(dict(branch=k,region=region,method=method,n=len(h),rms_mm=rms(h),
                           p95_mm=float(np.percentile(abs(h),95)),mean_primary_weight=w[within].mean()))
    return result


def exposure_pilot(models,planes,st,R,t):
    p = CAL/'20261124_002653_071_stereo_laser_probe/current_board_probe.json'
    src = {}
    for f in read(p)['frames']:
        path = Path(f['path'])
        meta = read(path.with_suffix('.json'))
        assert digest(path)==meta['image_sha256'] and f['serial']==meta['camera']['serial']
        src[int(f['exposure_us']),st['serials'].index(f['serial']),int(path.stem[-5:])] = path
    records,alignment,singles = [],[],[]
    for rep in range(3):
        grids,masks,branches = [],[],{}
        per_grids = {ms:[] for ms in (4000,6000,8000)}
        per_branches = {}
        for j in range(2):
            ims = {ms:cv2.imread(str(src[ms,j,rep]),0) for ms in (4000,6000,8000)}
            board = detect_stripe_masked_board(ims[6000])
            assert board['found']
            grid = np.array(board['corners'])
            diag = {}
            stripes = stereo_board_stripes(ims[6000],grid,diagnostics=diag)
            keep = laser_free_corners(grid,stripes,26)
            grids.append(grid.reshape(8,11,2))
            masks.append(keep.reshape(8,11))
            points = grid[keep].astype(np.float32).reshape(-1,1,2)
            for ms,im in ims.items():
                refined = cv2.cornerSubPix(im,grid.astype(np.float32).reshape(-1,1,2).copy(),
                    (5,5),(-1,-1),(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.001)).reshape(-1,2)
                if np.max(np.linalg.norm(refined[keep]-grid[keep],axis=1))>10:
                    raise ValueError('Exposure-specific corner refinement left its window')
                per_grids[ms].append(refined.reshape(8,11,2))
                for k,label in enumerate(LABELS):
                    per_branches[ms,j,k] = extract(im,refined,keep,models[j],stripes[label],diag[label])
            allowed = {6000}
            for ms in (4000,8000):
                normalized = np.clip(ims[ms].astype(float)*6000/ms,0,255).astype(np.uint8)
                q,status,_ = cv2.calcOpticalFlowPyrLK(ims[6000],normalized,points,None,winSize=(21,21))
                disp = np.linalg.norm((q-points).reshape(-1,2),axis=1)
                ok = bool(status.all() and np.percentile(disp,95)<=.5)
                if ok:
                    allowed.add(ms)
                alignment.append(dict(repeat=rep,camera=j,exposure_us=ms,tracked=int(status.sum()),
                    corner_p95_px=float(np.percentile(disp,95)),admitted=ok))
            for k,label in enumerate(LABELS):
                entries = {ms:extract(im,grid,keep,models[j],stripes[label],diag[label]) for ms,im in ims.items()}
                base = entries[6000]
                ordered = [ms for ms in [6000,4000,8000] if ms in allowed]
                errors = np.stack([np.where(entries[ms]['new_ok'],entries[ms]['center_var'],np.inf) for ms in ordered])
                chosen = errors.argmin(0)
                branches[j,k] = entries, dict(new=np.stack([entries[ms]['new'] for ms in ordered])[chosen,np.arange(len(chosen))],
                    new_ok=np.isfinite(errors.min(0)),region=base['region']),ordered,chosen
        ref = stereo_board_mesh(grids,masks,models,R,t)
        per_refs = {ms:stereo_board_mesh(gs,masks,models,R,t) for ms,gs in per_grids.items()}
        for j in range(2):
            for k in range(2):
                scores = {ms:score_dist(per_branches[ms,j,k],planes[j,k],'new',j,models,per_refs[ms],R,t) for ms in per_refs}
                for region in ('white','edge','all'):
                    visibility = {}
                    for ms,vals in scores.items():
                        visible = np.isfinite(vals)
                        if region!='all':
                            visible &= per_branches[ms,j,k]['region']==region
                        visibility[ms] = visible
                    common = np.logical_and.reduce(list(visibility.values()))
                    for ms,vals in scores.items():
                        own = visibility[ms]
                        singles.append(dict(repeat=rep,camera=j,branch=k,region=region,exposure_us=ms,
                            n=int(own.sum()),paired=int(common.sum()),board_reprojection_px=per_refs[ms][0],
                            paired_rms_mm=rms(vals[common]) if common.any() else None,
                            own_rms_mm=rms(vals[own]) if own.any() else None))
        for (j,k),(entries,combined,ordered,chosen) in branches.items():
            vals = {name:score_dist(e,planes[j,k],'new',j,models,ref,R,t) for name,e in
                [('6ms',entries[6000]),('bracket',combined)]}
            common = np.isfinite(vals['6ms'])&np.isfinite(vals['bracket'])
            for region in ('white','edge','all'):
                subset = np.ones(len(common),bool) if region=='all' else combined['region']==region
                for name,v in vals.items():
                    valid = np.isfinite(v)&subset
                    use = common & subset
                    records.append(dict(repeat=rep,camera=j,branch=k,region=region,method=name,n=int(valid.sum()),paired=int(use.sum()),
                        non_6ms=int(np.sum(valid & (np.array(ordered)[chosen]!=6000))) if name=='bracket' else 0,
                        paired_rms_mm=rms(v[use]) if use.any() else None,own_rms_mm=rms(v[valid]) if valid.any() else None))
    return records,alignment,singles,p


def main():
    st,base = read(STEREO),read(BASE)
    assert digest(STEREO)==base['stereo_sha256'] and digest(PRIOR/'manifest.json')==base['prior_manifest_sha256']
    models = [(np.array(d['camera_matrix']),np.array(d['distortion'])) for d in map(read,st['intrinsics_files'])]
    R,t = np.array(st['R']),np.array(st['t_mm'])
    planes = {(p['camera'],LABELS.index(p['branch'])):np.array(p['coefficients']) for p in base['planes']
              if p['center']=='new' and p['fit_region']=='white'}
    poses = {r['image_sha256']:np.array(r['board_plane_camera']) for folder in FOLDERS
             for r in read(CAL/folder/'report.json')['stripe_checks'] if r['role']=='fit'}
    inventory = pd.read_csv(PRIOR/'measurements.csv')
    inventory = inventory[(inventory.branch==0)&((inventory.repeat==0)|inventory.station.isin(TEST))]
    frames = {}
    for source in read(PRIOR/'manifest.json')['sources']:
        assert digest(source['path'])==source['sha256']
        for group in read(source['path']).get('groups',{}).values():
            frames.update({f['image_sha256']:f for f in group})
    data,refs,train = {},{},{}
    for (station,rep),rows in inventory.groupby(['station','repeat'],sort=False):
        pair,grids,masks = {},[],[]
        for row in rows.sort_values('camera').itertuples():
            j = row.camera
            assert digest(row.image)==row.image_sha256
            im = cv2.imread(row.image,0)
            grid = np.array(frames[row.image_sha256]['corners_px'])
            diag = {}
            old = stereo_board_stripes(im,grid,diagnostics=diag)
            keep = laser_free_corners(grid,old,26)
            grids.append(grid.reshape(8,11,2))
            masks.append(keep.reshape(8,11))
            pair[j] = []
            for k,label in enumerate(LABELS):
                e = extract(im,grid,keep,models[j],old[label],diag[label])
                skeleton_ridge(im,e)
                pair[j].append(e)
                if station in FIT:
                    assert rep==0 and row.image_sha256 in poses
                    for method,mask in [('new',e['new_ok']),('ridge',e['ridge_ok']),('ridge_common',e['ridge_ok']&e['new_ok']),
                                        ('new_common',e['ridge_ok']&e['new_ok'])]:
                        pix = e[method.split('_')[0]][mask&(e['region']=='white')]
                        if len(pix)<30 or np.linalg.norm(np.ptp(pix,axis=0))<80:
                            raise ValueError('Insufficient training span')
                        train.setdefault((j,k,method),[]).append(intersect(rays(pix,models[j]),poses[row.image_sha256]))
        if station not in FIT:
            data[station,rep] = pair
            refs[station,rep] = stereo_board_mesh(grids,masks,models,R,t)
    fits = {key:_fit_plane(chunks,10)[0] for key,chunks in train.items()}
    for key,p in planes.items():
        np.testing.assert_allclose(fits[(*key,'new')],p,atol=2e-6,rtol=0)
    rows,blends = [],[]
    for (station,rep),pair in data.items():
        ref = refs[station,rep]
        split = 'heldout' if station in TEST else 'supplemental'
        for j in range(2):
            for k,e in enumerate(pair[j]):
                vals = {m:score_dist(e,fits[j,k,m],m.split('_')[0],j,models,ref,R,t) for m in
                        ['new','ridge','new_common','ridge_common']}
                paired = np.logical_and.reduce([np.isfinite(v) for v in vals.values()])
                for method,v in vals.items():
                    for region in ('white','black','edge','all'):
                        match = np.ones(len(v),bool) if region=='all' else e['region']==region
                        use = paired&match
                        own = np.isfinite(v)&match
                        rows.append(dict(station=station,split=split,repeat=rep,camera=j,branch=k,region=region,method=method,
                            n=int(own.sum()),paired=int(use.sum()),paired_rms_mm=rms(v[use]) if use.any() else None,
                            paired_p95_mm=np.percentile(v[use],95) if use.any() else None,own_rms_mm=rms(v[own]) if own.any() else None))
        blends.extend(dict(station=station,split=split,repeat=rep,**r) for r in fusion(pair,models,planes,R,t,ref))
    exposure,registration,singles,probe = exposure_pilot(models,planes,st,R,t)
    out = CAL/(run_id()+'_stripe_strategy_replay')
    out.mkdir()
    for name,values in [('centers',rows),('fusion',blends),('exposure',exposure),('exposure_alignment',registration),
                         ('single_exposures',singles)]:
        pd.DataFrame(values).to_csv(out/(name+'.csv'),index=False)
    report = dict(stereo=str(STEREO),stereo_sha256=digest(STEREO),baseline=str(BASE),baseline_sha256=digest(BASE),
        station_manifest=str(PRIOR/'manifest.json'),station_manifest_sha256=digest(PRIOR/'manifest.json'),
        exposure_probe=str(probe),exposure_probe_sha256=digest(probe),fit=FIT,heldout=TEST,
        supplementary=sorted({s for s,_ in data if s not in TEST}),
        protocol='Offline. Three original first-frame fits, four original holdouts with three repeats, seven supplementary records with first frames. Baseline Gaussian and prototype skeleton/Hessian independently refit on white-only source sections; *_common versions both refit on exactly the same accepted training sections. All head-to-head RMS use identical visible section IDs. Fusion uses Gaussian model and identical epipolar matches, current single-exposure frames; equal, inverse XYZ Jacobian trace, and trace times fitted-profile variance are separate no-label weight rules. RMS to fitted stereo board plane for fusion, to stereo corner mesh for extractor/exposure. Exposure is a separate single pose: all three exposures sampled on same 6 ms proposal axes, bracket uses smallest profile variance per section among accepted captures with corner-flow P95 <=0.5 px, ties prefer 6 ms. No registration warp, photometric HDR synthesis, or multi-pose bracket refit. No operational parameters changed.',
        single_exposures='Independent individual 4/6/8 ms images measured with the frozen 6 ms baseline planes, the same 6 ms section proposals, per-exposure cell maps and independently refined corners/triangulated board mesh. Paired section IDs required visible in the same region in all three exposures. A single pose with three repeats, slight corner displacements, and no per-exposure refit.',
        fits=[dict(camera=j,branch=k,method=m,coefficients=p.tolist(),fit_points=[len(c) for c in train[j,k,m]])
              for (j,k,m),p in fits.items()])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(out)


if __name__=='__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
