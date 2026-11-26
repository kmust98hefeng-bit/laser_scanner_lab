"""Offline station-wise decomposition of laser-to-stereo checkerboard discrepancies."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from compare_laser_stereo_board import match_stripe, stereo_board_mesh, surface_distances, triangulate, und
from p100s_factory_timed_trial import _encoder_span
from scanner_app.core import ROOT,run_id
from solve_turntable_calibration import laser_free_corners,stereo_board_stripes


CAL=ROOT/'results/calibration'
LABELS=('image_slope_positive','image_slope_negative')
FOLDERS=('20261123_170557_6e9997d9_laser_solve','20261123_170557_b4e30f20_laser_solve')
STEREO=CAL/'20261123_162342_ba6f3429_stereo_board/stereo.json'
read=lambda p:json.loads(Path(p).read_bytes())
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def rays(pix,model):
    return np.column_stack((und(pix,model),np.ones(len(pix))))


def intersect(rr,plane):
    xyz=rr*(-plane[3]/(rr@plane[:3]))[:,None]
    if not np.all(np.isfinite(xyz)) or not np.all(xyz[:,2]>0):
        raise ValueError('Invalid ray intersection')
    return xyz


def native_plane(plane,R,t,to_secondary):
    n=R@plane[:3] if to_secondary else R.T@plane[:3]
    d=plane[3]-n@t if to_secondary else plane[3]+plane[:3]@t
    return np.r_[n,d]


def profile_control(im,pix):
    # Fixed image-only counterfactual: same seeds, full +/-10 px nonnegative
    # centroid after subtracting a linear background estimated at the two ends.
    n=np.linalg.svd(pix-pix.mean(axis=0),full_matrices=False)[2][1]
    if n[0]<0:
        n=-n
    offs=np.arange(-10,10.1,.5)
    uv=(pix[:,None,:]+offs[None,:,None]*n).astype(np.float32)
    values=cv2.remap(im.astype(np.float32),uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR)
    lo=values[:,:5].mean(1); hi=values[:,-5:].mean(1)
    bg=lo[:,None]+(hi-lo)[:,None]*(offs+9)/18
    weights=np.maximum(values-bg,0)
    total=weights.sum(1)
    delta=np.divide(weights@offs,total,out=np.zeros(len(pix)),where=total>0)
    return n,delta,values


def groups(batch):
    for s in batch.get('stations',[]):
        label=s['name']
        yield label,[label,batch['stereo_stations'][label]['secondary_group']],s['role']
    for obs in batch.get('observations',[]):
        labels=[g['group'] for g in obs]
        yield labels[0].rsplit('_',1)[0],labels,'supplement'


def compute(batch,labels,idx,st,models,planes):
    R=np.array(st['R']);t=np.array(st['t_mm']);tx,ty,tz=t
    E=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    ims=[];pts=[];masks=[];stripes=[];hashes=[];paths=[]
    for j,label in enumerate(labels):
        f=batch['groups'][label][idx];p=Path(f['image'])
        m=read(p.with_suffix('.json'));data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
        if (h!=f['image_sha256'] or h!=m['image_sha256'] or m['camera']['serial']!=st['serials'][j]
                or m['laser_state']!='both_on_operator_confirmed' or m['settings_readback']['ExposureTime']!=6000):
            raise ValueError('Acquisition or hash mismatch')
        im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        corners=np.array(f['corners_px'])
        stripe=stereo_board_stripes(im,corners)
        ims.append(im);pts.append(corners.reshape(8,11,2));stripes.append(stripe)
        masks.append(laser_free_corners(corners,stripe,26).reshape(8,11))
        hashes.append(h);paths.append(str(p))
    err,board,center,basis,mesh=stereo_board_mesh(pts,masks,models,R,t)
    bn=np.cross(*basis)
    if bn[2]<0: bn=-bn
    board_plane=np.r_[bn,-bn@center]
    rows=[];raw={}
    for j in range(2):
        bp=native_plane(board_plane,R,t,True) if j else board_plane
        for k,label in enumerate(LABELS):
            pix=stripes[j][label]
            rr=rays(pix,models[j]);plane=planes[j][k]; bxyz=intersect(rr,bp)
            lxyz=intersect(rr,plane)
            primary=lambda x:(x-t)@R if j else x
            signed=lxyz@bp[:3]+bp[3]
            inc=bxyz@plane[:3]+plane[3]
            ratio=(rr@bp[:3])/(rr@plane[:3])
            np.testing.assert_allclose(signed,-inc*ratio,atol=1e-8)
            inside,dist=surface_distances(primary(lxyz),board,mesh,center,basis)
            n,offset,values=profile_control(ims[j],pix)
            def signed_for(uv):
                return intersect(rays(uv,models[j]),plane)@bp[:3]+bp[3]
            sensitivity=(signed_for(pix+n*.5)-signed_for(pix-n*.5))
            refined=signed_for(pix+offset[:,None]*n)
            other=native_plane(planes[1-j][k],R,t,bool(j))
            alternative=intersect(rr,other)@bp[:3]+bp[3]
            ids,v=match_stripe(pix,stripes[1-j][label],models[j],models[1-j],E if j==0 else E.T)
            uv=und(pix,models[j])[ids]
            direct=triangulate(uv,v,R,t) if j==0 else triangulate(v,uv,R,t)
            good=(direct[:,2]>0)&((direct@R.T+t)[:,2]>0)&np.isfinite(direct).all(1)
            direct=direct[good];ids=ids[good]
            direct_err=np.linalg.norm(primary(lxyz)[ids]-direct,axis=1)
            cosine=np.abs(rr@plane[:3])/np.linalg.norm(rr,axis=1)
            roi_spread=np.std(signed[inside])
            row=dict(camera=j,branch=k,points=len(pix),inside=int(sum(inside)),corners=len(board),
                     board_reprojection_px=err,mesh_rms_mm=rms(dist),mesh_p95_mm=float(np.percentile(dist,95)),
                     board_signed_mean_mm=float(signed[inside].mean()),board_signed_std_mm=float(roi_spread),
                     board_rms_mm=rms(signed[inside]),laser_incidence_rms_mm=rms(inc[inside]),
                     median_grazing_deg=float(np.median(np.degrees(np.arcsin(cosine)))),
                     amplification=float(np.median(np.abs(ratio))),sensitivity_mm_per_px=float(np.median(np.abs(sensitivity))),
                     equivalent_shift_rms_px=rms(signed[inside]/sensitivity[inside]),
                     wide_center_rms_mm=rms(refined[inside]),wide_minus_original_center_rms_px=rms(offset[inside]),
                     transferred_plane_rms_mm=rms(alternative[inside]),matched=len(ids),
                     same_ray_stereo_rms_mm=rms(direct_err) if len(ids) else None,
                     direct_stripe_to_board_rms_mm=rms(direct@bn+board_plane[3]) if len(ids) else None,
                     saturated_profiles=int((values.max(1)>=254).sum()),image=paths[j],image_sha256=hashes[j])
            rows.append(row)
            if j==0 and k==0:
                raw=dict(pixels=pix,signed=signed,sensitivity=sensitivity,offset=offset,refined=refined,
                         values=values,plane=plane,incidence=inc,inside=inside)
    return rows,raw


def dump_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    st=read(STEREO);models=[];planes=[];source_models=[]
    for j,folder in enumerate(FOLDERS):
        intr_path=Path(st['intrinsics_files'][j]);intr=read(intr_path)
        models.append((np.array(intr['camera_matrix']),np.array(intr['distortion'])))
        pp=[]
        for label in LABELS:
            p=CAL/folder/f'laser_plane_{label}.json';m=read(p)
            assert m['camera_serial']==st['serials'][j] and digest(intr_path)==m['inputs']['intrinsics']['sha256']
            pp.append(np.array(m['laser_plane']['coefficients']))
            source_models.append(dict(path=str(p),sha256=digest(p)))
        planes.append(pp)
    paths=sorted([*CAL.glob('20261123_*_turntable_laser/report.json'),*CAL.glob('20261123_*_laser_return/report.json')])
    out=ROOT/'results/reconstruction'/(run_id()+'_stripe_station_diagnosis');out.mkdir()
    print(out,flush=True);rows=[];skips=[];sources=[]
    for p in paths:
        batch=read(p);selected=list(groups(batch))
        used=set()
        for label,labels,role in selected:
            used.update(labels)
            key=p.parent.name[9:15]+'_'+label
            if key=='163721_station_00':role='diagnostic_holdout'
            samples=[]
            for group in labels:
                check=batch['stationary_checks'][group]
                assert len(batch['groups'][group])==3 and max(x['max_px'] for x in check['corner_displacement'])<=.5
                samples+=check['motor_samples']
            assert _encoder_span(samples)<=8
            for idx in range(3):
                try:
                    rs,raw=compute(batch,labels,idx,st,models,planes)
                except (ValueError,cv2.error) as ex:
                    skips.append(dict(station=key,repeat=idx,reason=str(ex)));continue
                rows.extend(dict(station=key,role=role,repeat=idx,**r) for r in rs)
                if idx==0:np.savez_compressed(out/f'{key}_primary_positive.npz',**raw)
            print(key,flush=True)
        unverified=sorted(set(batch.get('groups',{}))-used)
        sources.append(dict(path=str(p),sha256=digest(p),status=batch['status'],error=batch.get('error'),
                            completed_groups=[l for _,l,_ in selected],unused_groups=unverified))
    dump_csv(out/'measurements.csv',rows)
    (out/'manifest.json').write_text(json.dumps(dict(stereo=str(STEREO),stereo_sha256=digest(STEREO),
        plane_sources=source_models,sources=sources,failures=skips,
        protocol='All completed stereo stations in the November 23 UTC dual-laser station/return reports. Frame 0 represents each station, all three repeats checked. Original planes, poses and point selection frozen. No residual-based point rejection; counterfactuals use identical in-hull source pixels. Signed planar diagnostics use a least-squares plane through the same clean stereo corners (increasing primary Z normal). Unit laser-plane normal.')),
        encoding='utf-8')


if __name__=='__main__':
    main()
