"""Static board/exposure validation, fixed input positions and original calibration."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id,detect_board,utc_now
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.reconstruction import intersect_camera_rays
from solve_turntable_calibration import cross_stripes,laser_free_corners
from laser_profile_refinement import refine_stripes,DEFAULTS
from laser_profile_quality import refine_quality,propagate_center_uncertainty,CONFIG
from replay_laser_profile_calibration import crossing_ray,depth_gap
from diagnose_cup_gauge_consistency import stats
from capture_static_board_quality import require_full_frame


def load_verified_image(row, window, expected_size):
    path=Path(row['path']);payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('Raw changed')
    metadata_payload=path.with_suffix('.json').read_bytes()
    if hashlib.sha256(metadata_payload).hexdigest()!=row.get('metadata_sha256'):
        raise ValueError('Frame sidecar changed or its acquisition-time hash is unavailable')
    meta=json.loads(metadata_payload)
    require_full_frame(meta.get('acquisition_window'),[meta['width'],meta['height']])
    if meta['acquisition_window']!=window:raise ValueError('Frame window differs from capture report')
    if (meta.get('image_sha256')!=row['sha256'] or meta.get('camera',{}).get('serial')!='DB3020797'
            or any(meta.get(k)!=row[k] for k in ('step','repeat','role','exposure_us'))):
        raise ValueError('Frame sidecar does not match measurement association')
    image=cv2.imdecode(np.frombuffer(payload,np.uint8),0)
    if image is None or list(image.shape[::-1])!=list(expected_size):
        raise ValueError('Image dimensions do not match calibrated full frame')
    require_full_frame(meta['acquisition_window'],image.shape[::-1])
    return image


def repeatability(shift, mask):
    if len(shift)<2:
        return {'status':'unavailable','reason':'insufficient_repeats','n_frames':len(shift)}
    if not np.any(mask):
        return {'status':'unavailable','reason':'no_common_points','n_frames':len(shift)}
    return dict(stats((shift-shift.mean(0))[:,mask].ravel()),status='available',n_frames=len(shift))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_report',type=Path);args=p.parse_args(argv)
    source=json.loads(args.capture_report.read_text(encoding='utf-8'))
    if source['status']!='captured':raise ValueError('Capture incomplete; inspect capture failure report')
    inputs=frozen_inputs()
    if source['inputs']!=inputs or source['inputs_after']!=inputs:raise ValueError('Calibration inputs changed')
    intr=json.loads(Path(inputs['intrinsics']['path']).read_text());K=np.array(intr['camera_matrix']);D=np.array(intr['distortion'])
    require_full_frame(source.get('acquisition_window'),intr['image_size'])
    rows=[r for r in source['frames'] if r['role']=='measurement']
    if not rows:raise ValueError('No measurement frames')
    images=[load_verified_image(r,source['acquisition_window'],intr['image_size']) for r in rows]
    refidx=next(i for i,r in enumerate(rows) if abs(r['exposure_us']-8000)<1);ref=images[refidx];board=detect_board(ref,11,8)
    if not board['found']:raise ValueError('Reference 8ms image has no full 11x8 board; reposition, do not infer pose')
    corners=np.array(board['corners'],float);seeds=cross_stripes(ref,corners,background_kernel=21);safe=laser_free_corners(corners,seeds,12)
    laser=json.loads(Path(inputs['laser']['path']).read_text())['result'];planes={k:np.array(laser[k]['laser_plane']['coefficients']) for k in seeds}
    obj=np.c_[np.tile(np.arange(11),8),np.repeat(np.arange(8),11),np.zeros(88)].astype(float)*10
    ok,rv,tv=cv2.solvePnP(obj[safe],corners[safe],K,D)
    if not ok:raise ValueError('Board pose solve failed')
    R=cv2.Rodrigues(rv)[0];normal=R[:,2];bp=np.r_[normal,-normal@tv.ravel()]
    out=ROOT/'results/calibration'/(run_id()+'_static_board_quality');out.mkdir(parents=True);print(out,flush=True)
    cfg=dict(DEFAULTS);cfg['accepted_sigma_bounds_px']=[1.05,5.]
    protocol={'created_utc':utc_now(),'inputs':inputs,'capture':str(args.capture_report.resolve()),'capture_sha256':hashlib.sha256(args.capture_report.read_bytes()).hexdigest(),
              'reference_frame':refidx,'seed_policy':'Fixed proposals from initial 8ms full-board image, identical spatial sample IDs for all exposures and both methods.',
              'board_pose':'Fixed first-image laser-free PnP, 11x8 inner corners, 10mm spacing; board is not independent certified flatness.',
              'v1_config':cfg,'v2_config':CONFIG,'stationarity':'Report image corner displacement at repeated 8ms exposures; do not silently correct registration.',
              'measurement_exposure_count':len({r['exposure_us'] for r in rows}),
              'is_exposure_sweep':len({r['exposure_us'] for r in rows})>1,
              'uncertainty_scope':'Image center conditional uncertainty only; excludes calibration/board pose/systematic material effects.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    results=[];arrays={};quality=[]
    for i,(row,im) in enumerate(zip(rows,images)):
        v1=refine_stripes(im,seeds,cfg);v2=refine_quality(im,seeds);record={**row,'index':i,'lasers':{},'crossings':{}}
        b=detect_board(im,11,8)
        record['board_found']=b['found']
        if b['found']:record['corner_shift_from_reference_px']=stats(np.linalg.norm(np.array(b['corners'])-corners,axis=1))
        sets={name:{} for name in ('v1','v2')}
        for j,k in enumerate(seeds):
            common=v1[k]['accepted']&v2[k]['accepted'];rec={}
            for method,result in [('v1',v1[k]),('v2',v2[k])]:
                uv=result['pixels'];xyz=intersect_camera_rays(uv,K,D,planes[k]);m=result['accepted']
                arrays[f'f{i}_{k}_{method}_pixels']=uv;arrays[f'f{i}_{k}_{method}_accepted']=m;arrays[f'f{i}_{k}_{method}_xyz']=xyz
                sets[method][k]=uv[common]
                rec[method]={'accepted':int(m.sum()),'common_board_normal_mm':stats(xyz[common]@normal+bp[3]),'all_accepted_board_normal_mm':stats(xyz[m]@normal+bp[3])}
            rec['common']=int(common.sum());record['lasers'][k]=rec
            u=propagate_center_uncertainty(v2[k]['pixels'],v2[k]['normals'],np.array([q['u_center_proxy_px'] for q in v2[k]['profiles']]),K,D,planes[k])
            arrays[f'f{i}_{k}_u_xyz_proxy_mm']=u['u_xyz_norm_conditional_mm']
            arrays[f'f{i}_{k}_covariance_xyz_conditional_mm2']=u['covariance_xyz_conditional_mm2']
            arrays[f'f{i}_{k}_dxyz_dcenter_mm_per_px']=u['dxyz_dcenter_mm_per_px']
            for index,q in enumerate(v2[k]['profiles']):quality.append(dict(q,frame=i,step=row['step'],exposure_us=row['exposure_us'],laser=k,index=index,u_xyz_proxy_mm=float(u['u_xyz_norm_conditional_mm'][index])))
        for method,stripes in sets.items():
            ray=crossing_ray(stripes,K,D);record['crossings'][method]=None if ray is None else depth_gap(ray,planes)['signed_z_gap_mm']
        results.append(record);print(f'Analyzed {i+1}/{len(rows)}',flush=True)
    # Same positions across every measurement: no change of spatial support when comparing exposure.
    exposure={}
    for k in seeds:
        common=np.logical_and.reduce([arrays[f'f{i}_{k}_{m}_accepted'] for i in range(len(rows)) for m in ('v1','v2')])
        exposure[k]={'global_common_points':int(common.sum()),'steps':{}}
        for method in ('v1','v2'):
            base=np.mean([arrays[f'f{i}_{k}_{method}_pixels'] for i,r in enumerate(rows) if r['step']==rows[refidx]['step']],axis=0)
            # Fixed local normals for comparison, from the initial raw geometric proposals.
            _,_,b=np.linalg.svd(seeds[k]-seeds[k].mean(0),full_matrices=False);n=b[1]
            steps={}
            for step in sorted({r['step'] for r in rows}):
                ids=[i for i,r in enumerate(rows) if r['step']==step];centers=np.array([arrays[f'f{i}_{k}_{method}_pixels'] for i in ids]);shift=(centers-base)@n
                steps[str(step)]={'exposure_us':rows[ids[0]]['exposure_us'],'frame_indices':ids,'n_frames':len(ids),
                    'center_shift_from_initial8ms_px':stats(shift[:,common].ravel()),'within_step_repeatability_px':repeatability(shift,common)}
            exposure[k]['steps'][method]=steps
        # If global support is lost at an exposure, preserve failures and provide per-step paired support as secondary evidence.
        exposure[k]['reference_paired_steps']={}
        refids=[i for i,r in enumerate(rows) if r['step']==rows[refidx]['step']]
        for step in sorted({r['step'] for r in rows}):
            ids=[i for i,r in enumerate(rows) if r['step']==step]
            pairmask=np.logical_and.reduce([arrays[f'f{i}_{k}_{m}_accepted'] for i in set(ids+refids) for m in ('v1','v2')])
            measures={}
            for method in ('v1','v2'):
                base=np.mean([arrays[f'f{i}_{k}_{method}_pixels'] for i in refids],axis=0);cur=np.array([arrays[f'f{i}_{k}_{method}_pixels'] for i in ids]);shift=(cur-base)@n
                measures[method]={'shift_px':stats(shift[:,pairmask].ravel()),'repeatability_px':repeatability(shift,pairmask)}
            exposure[k]['reference_paired_steps'][str(step)]={'common_points':int(pairmask.sum()),'methods':measures}
    assert frozen_inputs()==inputs
    report={'status':'static_board_quality_analyzed','protocol':protocol,'frames':results,'exposure_comparison':exposure,'board_plane_camera':bp.tolist(),
            'quality_reasons':dict(Counter(v for q in quality for v in q['reasons'])),'calibration_hashes_unchanged':True,
            'limits':['Single board pose cannot establish full-volume accuracy or isolate board warp.',
                      'Black/white checker printing is not uniform reflectance; flags identify possible edges, not material truth.',
                      'Center shift can include actual object/optical drift; inspect repeated8ms corner motion and profile sequence.']}
    np.savez_compressed(out/'points.npz',**arrays);(out/'profile_quality.json').write_text(json.dumps(quality),encoding='utf-8');(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return {'status':report['status'],'output_directory':str(out),'report_path':str(out/'report.json')}


if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False),flush=True)
