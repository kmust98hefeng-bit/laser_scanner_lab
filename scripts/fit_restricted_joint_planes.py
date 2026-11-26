"""One frozen six-parameter offline light-plane candidate; no device/config writes.

Only checkerboard fit roles enter the solver. Gauge/cup data are opened after
candidate serialization and are never used for solver weights or selection.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT, run_id, utc_now
from scanner_app.reconstruction import intersect_camera_rays
from gauge_block_trial_core import reference_points
from reconstruct_gauge_block_trial import plane_fit
from reconstruct_cup_stream import write_ply, preview
from diagnose_cup_gauge_consistency import SOURCES, stats

LABELS=('image_slope_positive','image_slope_negative')
REPLAY=ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay'
GAUGE=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge'
DIAG=ROOT/'results/reconstruction/20261114_193017_57996e81_cup_gauge_consistency'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def decode(x,base,pivots,bases,angle_deg=.1,pivot_mm=.1):
    out=[]
    for j,p in enumerate(base):
        n=p[:3]+bases[j]@x[3*j:3*j+2]*np.tan(np.deg2rad(angle_deg))/np.sqrt(2)
        n=n/np.linalg.norm(n)
        d=p[3]+p[:3]@pivots[j]-n@pivots[j]+pivot_mm*x[3*j+2]
        out.append(np.r_[n,d])
    return np.array(out)


def gaps(rays,planes):
    rays=np.asarray(rays).reshape(-1,3)
    z=[-p[3]/(rays@p[:3]) for p in planes]
    return z[1]-z[0]


def jacobian(fun,x):
    h=1e-4
    return np.column_stack([(fun(x+np.eye(len(x))[j]*h)-fun(x-np.eye(len(x))[j]*h))/(2*h) for j in range(len(x))])


def axis_coords(xyz,axis,center):
    up=-axis;e1=np.array([1.,0,0]);e1-=axis*(e1@axis);e1/=np.linalg.norm(e1);e2=np.cross(up,e1)
    return (xyz-center)@np.array([e1,e2,up]).T


def common_overlap(clouds,lid,axis,center):
    q=axis_coords(clouds['original'],axis,center)
    mid=np.angle(np.mean(np.exp(1j*np.arctan2(q[:,1],q[:,0]))));radius=np.median(np.linalg.norm(q[:,:2],axis=1))
    def uv_r(xyz):
        c=axis_coords(xyz,axis,center);phi=mid+np.angle(np.exp(1j*(np.arctan2(c[:,1],c[:,0])-mid)))
        return np.c_[phi*radius,c[:,2]],np.linalg.norm(c[:,:2],axis=1)
    u,_=uv_r(clouds['original']);grid=np.stack(np.meshgrid(np.arange(u[:,0].min(),u[:,0].max(),.25),np.arange(u[:,1].min(),u[:,1].max(),.25)),axis=-1).reshape(-1,2)
    fields={}
    for name,xyz in clouds.items():
        uv,r=uv_r(xyz);values=[];edges=[]
        for j in (0,1):
            a=uv[lid==j];z=r[lid==j];tri=Delaunay(a);si=tri.find_simplex(grid);valid=si>=0;idx=np.maximum(si,0)
            t=tri.transform[idx];b=np.einsum('ijk,ik->ij',t[:,:2],grid-t[:,2]);b=np.c_[b,1-b.sum(1)]
            values.append(np.sum(z[tri.simplices[idx]]*b,axis=1))
            v=a[tri.simplices[idx]];edge=np.max([np.linalg.norm(v[:,i]-v[:,(i+1)%3],axis=1) for i in range(3)],axis=0);edge[~valid]=np.inf;edges.append(edge)
        fields[name]=(values[1]-values[0],np.maximum(*edges))
    result={}
    for bound in (1.,2.,3.):
        common=np.logical_and.reduce([v[1]<=bound for v in fields.values()])
        result[str(bound)]={'common_grid_nodes':int(common.sum()),'parameter_area_mm2':float(common.sum()*.25**2),
                           'radial_negative_minus_positive_mm':{name:stats(v[0][common]) for name,v in fields.items()}}
    return result


def main():
    inputs=frozen_inputs();out=ROOT/'results/calibration'/(run_id()+'_restricted_joint_planes');out.mkdir();print(out,flush=True)
    frozen={}
    def freeze(p):
        p=Path(p);frozen[str(p)]=digest(p)
        return p
    for info in inputs.values():freeze(info['path'])
    for folder in (Path(inputs['laser']['path']).parent,REPLAY):
        for p in folder.iterdir():
            if p.is_file():freeze(p)
    old=read(inputs['laser']['path']);replay=read(REPLAY/'report.json');data=np.load(REPLAY/'profile_points.npz')
    intr=read(inputs['intrinsics']['path']);K=np.array(intr['camera_matrix']);D=np.array(intr['distortion'])
    axisdoc=read(inputs['axis']['path']);axis=np.array(axisdoc['axis_camera']);center=np.array(axisdoc['point_camera_mm'])
    base=np.array([replay['lasers'][k]['candidate_coefficients'] for k in LABELS]);original=np.array([old['result'][k]['laser_plane']['coefficients'] for k in LABELS])
    frames=old['stripe_checks'];train={};groups=[];scales=[];pivots=[];bases=[];weights=[]
    for j,label in enumerate(LABELS):
        excluded=replay['lasers'][label]['excluded_fit_frames_due_to_image_coverage']
        ids=[i for i,f in enumerate(frames) if f['role']=='fit' and i not in excluded];train[label]=ids
        gs=[data[f'frame_{i:02d}_{label}_new_board_xyz_mm'][data[f'frame_{i:02d}_{label}_accepted']] for i in ids]
        groups.append(gs);points=np.concatenate(gs);res=points@base[j,:3]+base[j,3]
        scales.append(max(.01,float(np.sqrt(np.mean(res**2)))))
        delta=max(.01,2.5*1.4826*float(np.median(abs(res-np.median(res)))))
        weights.append([np.minimum(1,delta/np.maximum(abs(g@base[j,:3]+base[j,3]),1e-12)) for g in gs])
        pivots.append(np.mean([g.mean(0) for g in gs],axis=0));bases.append(null_space(base[j,:3][None,:]))
    fit_cross=[c for c in replay['calibration_crossings'] if c['role']=='fit' and all(c['frame'] in train[k] for k in LABELS)]
    rays=np.array([c['ray'] for c in fit_cross]);cross_scale=max(.02,float(np.sqrt(np.mean(gaps(rays,base)**2))))
    protocol={'created_utc':utc_now(),'inputs':inputs,'initial_model':str(REPLAY/'report.json'),'fit_frames':train,
              'joint_crossing_fit_frames':[c['frame'] for c in fit_cross],
              'holdout_frames':[i for i,f in enumerate(frames) if f['role']=='holdout'],
              'fixed':'Intrinsics, distortion, axis, encoder scale/time, board poses, profile centers/masks, all evaluation supports.',
              'parameters':'Exactly six: two tangent normal coordinates and one signed offset at training centroid per plane.',
              'bounds':{'max_normal_change_deg_from_previous_candidate':.1,'max_signed_pivot_distance_change_mm':.1,'normalized_parameters':[-1,1]},
              'bound_interpretation':'Predeclared experimental trust region, not hardware accuracy or tolerance; no widening after evaluation.',
              'objective':'Sum of two frame-balanced normalized board-incidence blocks plus normalized same-ray crossing block plus weak normalized-parameter prior.',
              'board_scales_mm':scales,'crossing_scale_mm':cross_scale,'cross_weight':1.,'prior_residual_weight':.1,
              'robust_policy':'Fixed training-only initial Huber weights, cutoff max(0.01mm, 2.5*1.4826*MAD); renormalize within each frame. No 3D point deletion.',
              'control':'One same-objective solve with cross_weight=0 to separate joint closure benefit from changed weighting/prior.',
              'selection':'One preset candidate, no grid search or downstream tuning. Serialize before reading gauge/cup evaluation.',
              'evaluation_warning':'Archived data already inspected in earlier diagnostics; downstream objects excluded from fitting, but not new blind acceptance.',
              'pivots_mm':[v.tolist() for v in pivots],'initial_input_hashes':dict(frozen)}
    save(out/'protocol.json',protocol)
    def residual(x,cross_weight=1.,prior=True):
        planes=decode(x,base,pivots,bases);blocks=[]
        for j in (0,1):
            for g,w in zip(groups[j],weights[j]):
                blocks.extend((g@planes[j,:3]+planes[j,3])/scales[j]*np.sqrt(w/(w.sum()*len(groups[j]))))
        if cross_weight:blocks.extend(np.sqrt(cross_weight)*gaps(rays,planes)/(cross_scale*np.sqrt(len(rays))))
        if prior:blocks.extend(.1*x)
        return np.array(blocks)
    solutions={};models={'original':original,'previous_candidate':base}
    for name,cw in [('matched_no_cross_control',0.),('restricted_joint',1.)]:
        sol=least_squares(lambda x:residual(x,cw),np.zeros(6),bounds=(-np.ones(6),np.ones(6)),xtol=1e-11,ftol=1e-11,gtol=1e-10,max_nfev=500)
        if not sol.success or not np.isfinite(sol.x).all():raise ValueError('Solver failed; no candidate accepted')
        planes=decode(sol.x,base,pivots,bases);models[name]=planes
        data_j=jacobian(lambda x:residual(x,cw,False),sol.x);s=np.linalg.svd(data_j,compute_uv=False)
        solutions[name]={'parameters':sol.x.tolist(),'solver_success':bool(sol.success),'message':sol.message,'nfev':sol.nfev,'cost':float(sol.cost),
                         'bound_active':(abs(sol.x)>.999).tolist(),'data_jacobian_singular_values':s.tolist(),'data_jacobian_condition':float(s[0]/s[-1]),
                         'coefficients':planes.tolist(),'normal_change_deg':[float(np.degrees(np.arccos(np.clip(p[:3]@b[:3],-1,1)))) for p,b in zip(planes,base)],
                         'pivot_signed_distance_change_mm':(.1*sol.x[[2,5]]).tolist()}
    candidate_payload={'status':'offline_candidate_not_activated','units':'mm','coordinate_frame':'OpenCV camera','inputs':inputs,
                       'protocol_sha256':digest(out/'protocol.json'),'planes':{k:models['restricted_joint'][j].tolist() for j,k in enumerate(LABELS)},'solver':solutions['restricted_joint']}
    save(out/'candidate_planes.json',candidate_payload);save(out/'fit_diagnostics.json',solutions)
    candidate_hash=digest(out/'candidate_planes.json');print('Candidate frozen; evaluating held-out boards and downstream objects.',flush=True)
    # Held-out data first enter metrics here, never residual construction.
    board={}
    for name,planes in models.items():
        board[name]={}
        for role in ('fit','holdout'):
            rec={'lasers':{}}
            for j,label in enumerate(LABELS):
                ids=train[label] if role=='fit' else [i for i,f in enumerate(frames) if f['role']=='holdout']
                residuals=[];board_normal=[];frame_rows=[]
                for i in ids:
                    accepted=data[f'frame_{i:02d}_{label}_accepted'];xyz=data[f'frame_{i:02d}_{label}_new_board_xyz_mm'][accepted]
                    pix=data[f'frame_{i:02d}_{label}_new_pixels'][accepted];e=xyz@planes[j,:3]+planes[j,3]
                    recxyz=intersect_camera_rays(pix,K,D,planes[j]);bp=np.array(frames[i]['board_plane_camera']);bn=recxyz@bp[:3]+bp[3]
                    residuals.extend(e);board_normal.extend(bn);frame_rows.append({'frame':i,'incidence_mm':stats(e),'board_normal_mm':stats(bn)})
                rec['lasers'][label]={'incidence_mm':stats(residuals),'board_normal_mm':stats(board_normal),'frames':frame_rows}
            crosses=fit_cross if role=='fit' else [c for c in replay['calibration_crossings'] if c['role']=='holdout']
            rec['crossing_z_gap_mm']=stats(gaps([c['ray'] for c in crosses],planes));board[name][role]=rec
    # Snapshot all downstream sources, with existing archived hashes validated.
    for folder in (GAUGE,DIAG,*SOURCES.values()):
        for p in folder.iterdir():
            if p.is_file():freeze(p)
    cup_diag=read(DIAG/'report.json')
    for p,h in cup_diag['source_hashes_unchanged'].items():
        if digest(p)!=h:raise ValueError('Cup source no longer matches archived diagnostic: '+p)
    gp=read(GAUGE/'protocol.json');gr=read(gp['baseline']);freeze(gp['baseline'])
    if digest(gp['baseline'])!=gp['baseline_sha256']:raise ValueError('Gauge source changed')
    a=np.load(GAUGE/'points.npz');textpath=freeze(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')
    blank=~np.load(textpath)['text_mask'][a['original_point_id']]
    gc_path=freeze(ROOT/'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json');gc=read(gc_path)
    gauge_rays=[np.r_[c['normalized_intersection'],1.] for c in gc['same_image_crossing_depth_checks'] if c['inside_both_measured_line_spans']]
    gcenter,_,gfit=plane_fit(a['xyz_reference_mm']);normal=np.array(gfit['normal']);gauge={}
    for name,planes in models.items():
        xyz=np.empty_like(a['xyz_reference_mm'])
        for i in np.unique(a['station_id']):
            angle=np.deg2rad(gr['frames'][i]['encoder_predicted_angle_deg'])
            for j in (0,1):
                mask=(a['station_id']==i)&(a['laser_id']==j)
                xyz[mask]=reference_points(intersect_camera_rays(a['pixels'][mask],K,D,planes[j]),axis,center,angle)
        if name=='original':assert np.allclose(xyz,a['xyz_reference_mm'],rtol=0,atol=1e-8)
        fits=[plane_fit(xyz[blank&(a['laser_id']==j)])[2] for j in (0,1)]
        h=[-(np.array(f['normal'])@gcenter+f['offset'])/(np.array(f['normal'])@normal) for f in fits]
        ripple=[]
        for i in np.unique(a['station_id']):
            for j in (0,1):
                mask=blank&(a['station_id']==i)&(a['laser_id']==j);q=xyz[mask];c=q.mean(0);_,_,b=np.linalg.svd(q-c,full_matrices=False);t=(q-c)@b[0]
                A=np.c_[np.ones(len(t)),t];height=(q-gcenter)@normal;ripple.extend(height-A@np.linalg.lstsq(A,height,rcond=None)[0])
        gauge[name]={'same_ray_z_gap_mm':stats(gaps(gauge_rays,planes)),'outside_text_plane_separation_mm':abs(float(h[1]-h[0])),
                     'outside_text_plane_angle_deg':float(np.degrees(np.arccos(np.clip(abs(np.dot(fits[0]['normal'],fits[1]['normal'])),-1,1)))),
                     'fixed_original_reference_plane_mm':stats((xyz-gcenter)@normal),'own_fitted_plane':plane_fit(xyz)[2],
                     'blank_only_within_stripe_detrended_mm':stats(ripple),'point_displacement_mm':stats(np.linalg.norm(xyz-a['xyz_reference_mm'],axis=1))}
        if name in ('restricted_joint','previous_candidate'):
            write_ply(out/f'gauge_{name}.ply',xyz,a['laser_id'])
            np.savez_compressed(out/f'gauge_{name}.npz',xyz_reference_mm=xyz,laser_id=a['laser_id'],original_point_id=a['original_point_id'])
    cup={};combined={name:[] for name in models};lids=[]
    combine_path=freeze(ROOT/'results/reconstruction/20261114_192406_f5e7b08f_cup_combined_preview/report.json');combine_report=read(combine_path)
    for bi,(batch,folder) in enumerate(SOURCES.items()):
        a=np.load(folder/'points.npz');clouds={};crosses=[c for c in cup_diag['crossing_records'] if c['batch']==batch and c['supported'] and c['method']=='gaussian' and c['half_width_px']==100 and c['degree']==2]
        cup[batch]={'models':{}}
        for name,planes in models.items():
            xyz=np.empty_like(a['xyz_reference_mm'])
            for f in np.unique(a['frame_index']):
                maskf=a['frame_index']==f;angle=a['angle_rad'][maskf][0];assert np.ptp(a['angle_rad'][maskf])==0
                for j in (0,1):
                    mask=maskf&(a['laser_id']==j);xyz[mask]=reference_points(intersect_camera_rays(a['pixels'][mask],K,D,planes[j]),axis,center,angle)
            if name=='original':assert np.allclose(xyz,a['xyz_reference_mm'],rtol=0,atol=1e-8)
            clouds[name]=xyz
            cup[batch]['models'][name]={'same_ray_z_gap_mm':stats(gaps([c['ray'] for c in crosses],planes)),
                                      'point_displacement_mm':stats(np.linalg.norm(xyz-a['xyz_reference_mm'],axis=1))}
            if name in ('restricted_joint','previous_candidate'):write_ply(out/f'{batch}_{name}.ply',xyz,a['laser_id'])
            offset=0. if bi==0 else np.deg2rad(combine_report['second_reference_offset_deg'])
            combined[name].append(reference_points(xyz,axis,center,offset))
        cup[batch]['surface_overlap_identical_grid_support']=common_overlap(clouds,a['laser_id'],axis,center);lids.extend(a['laser_id'])
        print('Evaluated '+batch,flush=True)
    combined={name:np.concatenate(v) for name,v in combined.items()};lids=np.array(lids)
    mergedpath=freeze(Path(combine_report['ply']).parent/'points.npz');assert np.allclose(combined['original'],np.load(mergedpath)['xyz_reference_mm'],rtol=0,atol=1e-8)
    cup['combined_surface_overlap_identical_grid_support']=common_overlap(combined,lids,axis,center)
    for name in ('restricted_joint','previous_candidate'):
        write_ply(out/f'cup_combined_{name}.ply',combined[name],lids)
        np.savez_compressed(out/f'cup_combined_{name}.npz',xyz_reference_mm=combined[name],laser_id=lids)
    preview(out/'joint_cup_preview.png',combined['restricted_joint'],lids,axis,center,'Offline restricted joint candidate: not activated')
    assert digest(out/'candidate_planes.json')==candidate_hash and frozen_inputs()==inputs
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed: '+p)
    report={'status':'offline_candidate_evaluated_not_activated','protocol':protocol,'fit':solutions,'models':{k:v.tolist() for k,v in models.items()},
            'board':board,'gauge':gauge,'cup':cup,'source_hashes_unchanged':frozen,'candidate_sha256_before_evaluation':candidate_hash,
            'calibration_hashes_unchanged':True,'original_geometry_reconstruction_reproduced':True,
            'limits':['Not new blind validation; all data are historical. No downstream object was used in fitting or tuning.',
                      'Board incidence, crossing Z difference, radial difference and gauge normal separation are distinct metrics.',
                      'No independent absolute scale or XYZ truth; closing two channels does not certify common depth.',
                      'Cup crossing is a fitted interpolation; 10-second motion optical validation remains incomplete.',
                      'Overlap uses identical nodes supported by ALL four models; counts differ from earlier single-model diagnostics.']}
    save(out/'report.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(models);short=['Original','Previous','No-cross control','Joint']
    fig,axes=plt.subplots(2,2,figsize=(11,8));x=np.arange(len(names))
    for domain,values in [('Gauge',[gauge[n]['same_ray_z_gap_mm']['mean'] for n in names]),('Cup 5s',[cup['cup_5s']['models'][n]['same_ray_z_gap_mm']['mean'] for n in names]),('Cup 10s',[cup['cup_10s']['models'][n]['same_ray_z_gap_mm']['mean'] for n in names])]:axes[0,0].plot(x,values,'o-',label=domain)
    axes[0,0].set(ylabel='Mean same-ray Z gap (mm)',title='Objects excluded from fitting');axes[0,0].axhline(0,c='gray');axes[0,0].legend()
    axes[0,1].plot(x,[board[n]['holdout']['crossing_z_gap_mm']['rms'] for n in names],'o-',label='Crossing Z RMS')
    for label in LABELS:axes[0,1].plot(x,[board[n]['holdout']['lasers'][label]['incidence_mm']['rms'] for n in names],'o-',label=label)
    axes[0,1].set(ylabel='Held-out checkerboard residual (mm)',title='Five fixed held-out poses');axes[0,1].legend(fontsize=7)
    axes[1,0].plot(x,[gauge[n]['outside_text_plane_separation_mm'] for n in names],'o-',label='Gauge plane separation')
    ov=cup['combined_surface_overlap_identical_grid_support']['1.0']['radial_negative_minus_positive_mm']
    axes[1,0].plot(x,[abs(ov[n]['median']) for n in names],'o-',label='Cup radial median |gap|')
    axes[1,0].set(ylabel='Layer difference (mm)',title='Distinct metrics; identical supports');axes[1,0].legend(fontsize=8)
    axes[1,1].plot(x,[gauge[n]['fixed_original_reference_plane_mm']['rms'] for n in names],'o-',label='Fixed original reference RMS')
    axes[1,1].plot(x,[gauge[n]['own_fitted_plane']['rms_mm'] for n in names],'o-',label='Own-plane RMS')
    axes[1,1].set(ylabel='Gauge distance (mm)',title='Closing layers can move the entire surface');axes[1,1].legend(fontsize=8)
    for ax in axes.ravel():ax.set_xticks(x,short,rotation=15);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'output':str(out),'fit':solutions,'gauge':gauge,'cup_cross':{b:{n:v['same_ray_z_gap_mm'] for n,v in cup[b]['models'].items()} for b in SOURCES},'board_held_cross':{n:board[n]['holdout']['crossing_z_gap_mm'] for n in names}}),flush=True)


if __name__=='__main__':main()
