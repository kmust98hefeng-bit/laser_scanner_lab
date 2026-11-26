"""Offline cup/gauge consistency diagnostics; never modifies geometry or clouds."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT, run_id

LABELS = ('image_slope_positive', 'image_slope_negative')
SOURCES = {
    'cup_5s': ROOT/'results/reconstruction/20261114_192235_2a086df6_cup_5s',
    'cup_10s': ROOT/'results/reconstruction/20261114_192235_04f77d0c_cup_10s',
}
METHODS = ('gaussian', 'half_30', 'half_50', 'half_70', 'centroid')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return {'n': 0}
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                rms=float(np.sqrt(np.mean(x*x))), std=float(x.std()),
                p05=float(np.quantile(x,.05)), p95=float(np.quantile(x,.95)),
                min=float(x.min()), max=float(x.max()))


def poly(points, origin, width, degree):
    x=(points[:,0]-origin)/width
    A=np.polynomial.polynomial.polyvander(x,degree)
    fit=least_squares(lambda p:A@p-points[:,1],np.linalg.lstsq(A,points[:,1],rcond=None)[0],
                      loss='soft_l1', f_scale=.2)
    return fit.x, float(np.sqrt(np.mean((A@fit.x-points[:,1])**2)))


def crossing(stripes, K, distortion, width=100, degree=2):
    scale=(K[0,0]+K[1,1])/2
    pp=[cv2.undistortPoints(np.asarray(s)[:,None,:],K,distortion).reshape(-1,2)*scale for s in stripes]
    if min(map(len,pp))<8:
        return None
    origin=float(np.mean(np.concatenate(pp)[:,0]))
    curves=[poly(p,origin,300,2)[0] for p in pp]
    roots=np.polynomial.polynomial.polyroots(curves[0]-curves[1])
    valid=[float(r.real*300+origin) for r in roots if abs(r.imag)<1e-7 and all(p[:,0].min()<r.real*300+origin<p[:,0].max() for p in pp)]
    if not valid:
        return None
    center=min(valid,key=lambda x:abs(x-origin))
    for _ in range(2):
        local=[p[abs(p[:,0]-center)<=width] for p in pp]
        if min(map(len,local))<max(8,degree+3):
            return None
        curves=[]; residual=[]
        for p in local:
            c,r=poly(p,center,width,degree);curves.append(c);residual.append(r)
        roots=np.polynomial.polynomial.polyroots(curves[0]-curves[1])
        valid=[float(r.real) for r in roots if abs(r.imag)<1e-7 and abs(r.real)<.5]
        if not valid:
            return None
        x=min(valid,key=abs); pixelx=center+x*width
        pixely=float(np.polynomial.polynomial.polyval(x,curves[0]))
        center=pixelx
    support=[]
    for p in local:
        left=center-p[p[:,0]<center,0];right=p[p[:,0]>center,0]-center
        if not len(left) or not len(right):
            return None
        support.append([float(left.min()),float(right.min())])
    # Image-only support criterion, declared before any 3D result.
    if np.max(support)>45:
        return None
    return dict(ray=[pixelx/scale,pixely/scale,1.],local_fit_rms_px=residual,
                nearest_bracketing_x_distance_px=support,local_points=list(map(len,local)))


def profile_alternatives(gray, centers, quality):
    """Local tangents on curved stripes; same support across all estimators."""
    offsets=np.arange(-12,12.01,.25)
    tangents=[]
    for p in centers:
        local=centers[abs(centers[:,0]-p[0])<=60]
        c,_=poly(local,p[0],60,2)
        slope=c[1]/60
        tangents.append(np.array([1.,slope])/np.sqrt(1+slope*slope))
    tangents=np.asarray(tangents);normals=np.c_[-tangents[:,1],tangents[:,0]]
    samples=[]
    for t in (-1,0,1):
        grid=(centers[:,None,:]+offsets[None,:,None]*normals[:,None,:]+t*tangents[:,None,:]).astype(np.float32)
        samples.append(cv2.remap(gray.astype(np.float32),grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR))
    values=np.mean(samples,axis=0)
    shift={m:np.zeros(len(centers)) for m in METHODS}; rows=[]
    for i,(y,q) in enumerate(zip(values,quality)):
        bg=q['background_gray']+q['background_slope_gray_per_px']*q['offset_px']
        z=y-bg-q['background_slope_gray_per_px']*offsets
        ip=np.flatnonzero(abs(offsets)<=5)[np.argmax(z[abs(offsets)<=5])]
        for frac in (.3,.5,.7):
            target=z[ip]*frac;left=np.flatnonzero(z[:ip]<=target);right=np.flatnonzero(z[ip+1:]<=target)
            val=np.nan
            if len(left) and len(right) and target>0:
                lo=left[-1];hi=ip+1+right[0]
                xl=offsets[lo]+(target-z[lo])/(z[lo+1]-z[lo])*.25
                xr=offsets[hi-1]+(target-z[hi-1])/(z[hi]-z[hi-1])*.25
                val=(xl+xr)/2
            shift[f'half_{int(frac*100)}'][i]=val
        w=np.maximum(z,0);w[abs(offsets)>min(12,3*q['sigma_px'])]=0
        shift['centroid'][i]=w@offsets/w.sum() if w.sum()>0 else np.nan
        rows.append(dict(sigma_px=q['sigma_px'], amplitude_gray=q['amplitude_gray'],relative_rmse=q['relative_rmse'],
                         area_asymmetry=float((w[offsets>0].sum()-w[offsets<0].sum())/w.sum()) if w.sum()>0 else np.nan,
                         **{m+'_offset_px':float(shift[m][i]) for m in METHODS[1:]}))
    valid=np.all(np.isfinite(np.array(list(shift.values()))),axis=0)
    return {m:(centers+v[:,None]*normals)[valid] for m,v in shift.items()},rows,valid


def surface_overlap(xyz,lid,axis,center):
    """Compare radial coordinate at same azimuth/height; no fitted cup shape."""
    up=-axis;e1=np.array([1.,0,0]);e1-=axis*(e1@axis);e1/=np.linalg.norm(e1);e2=np.cross(up,e1)
    q=(xyz-center)@np.array([e1,e2,up]).T
    phi=np.arctan2(q[:,1],q[:,0]);mid=np.angle(np.mean(np.exp(1j*phi)))
    phi=mid+np.angle(np.exp(1j*(phi-mid)));r=np.linalg.norm(q[:,:2],axis=1)
    uv=np.c_[phi*np.median(r),q[:,2]]
    grid=np.stack(np.meshgrid(np.arange(uv[:,0].min(),uv[:,0].max(),.25),np.arange(uv[:,1].min(),uv[:,1].max(),.25)),axis=-1).reshape(-1,2)
    interp=[];edges=[]
    for j in (0,1):
        a=uv[lid==j];z=r[lid==j];tri=Delaunay(a);si=tri.find_simplex(grid);valid=si>=0
        idx=np.maximum(si,0);trans=tri.transform[idx];b=np.einsum('ijk,ik->ij',trans[:,:2],grid-trans[:,2]);b=np.c_[b,1-b.sum(1)]
        value=np.sum(z[tri.simplices[idx]]*b,axis=1)
        p=a[tri.simplices[idx]];edge=np.max([np.linalg.norm(p[:,k]-p[:,(k+1)%3],axis=1) for k in range(3)],axis=0)
        edge[~valid]=np.inf;interp.append(value);edges.append(edge)
    result={};plot=None
    for maxedge in (1.,2.,3.):
        ok=(edges[0]<=maxedge)&(edges[1]<=maxedge)
        delta=interp[1][ok]-interp[0][ok]
        result[str(maxedge)]=dict(radial_negative_minus_positive_mm=stats(delta),grid_area_mm2=float(ok.sum()*.25**2),
                                note='Interpolation nodes are correlated, not independent measurements; radial difference is not surface-normal distance.')
        if maxedge==2.:plot=(grid[ok],delta)
    return result,plot


def main():
    inputs=frozen_inputs();intr=read(inputs['intrinsics']['path']);K=np.array(intr['camera_matrix']);D=np.array(intr['distortion'])
    active=read(inputs['laser']['path'])['result'];candidate=read(ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay/report.json')['lasers']
    models={'active':[np.array(active[k]['laser_plane']['coefficients']) for k in LABELS],
            'existing_candidate_not_activated':[np.array(candidate[k]['candidate_coefficients']) for k in LABELS]}
    axisdoc=read(inputs['axis']['path']);axis=np.array(axisdoc['axis_camera']);center=np.array(axisdoc['point_camera_mm'])
    out=ROOT/'results/reconstruction'/(run_id()+'_cup_gauge_consistency');out.mkdir();print(out,flush=True)
    protocol=dict(inputs=inputs,source_directories={k:str(v) for k,v in SOURCES.items()},
                  baseline_curve=dict(degree=2,half_width_px=100),sensitivity_half_widths_px=[60,100,150],sensitivity_degrees=[2,3],
                  max_bracketing_x_distance_px=45,surface_grid_step_mm=.25,surface_max_triangle_edges_mm=[1,2,3],
                  selection='Existing image-quality accepted centers, common valid estimator support. No selection using 3D gaps.',
                  calibration_changes=False,hardware_access=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    hashes={};records=[];desc=[];overlap={};plots={};raw_count=0
    for batch,folder in SOURCES.items():
        for path in folder.glob('*'):
            if path.is_file():hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        a=np.load(folder/'points.npz');quality=read(folder/'profile_quality.json');report=read(folder/'report.json')
        source=read(report['protocol']['capture']['path']);camera=read(source['camera_report']) if isinstance(source['camera_report'],str) else source['camera_report']
        raw={r['image']:r['image_sha256'] for r in camera['frames']}
        for f in report['frames']:
            if f['status']!='reconstructed':continue
            fi=f['frame_index'];path=Path(f['image']);payload=path.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=raw[str(path)]:raise ValueError('Raw changed')
            gray=cv2.imdecode(np.frombuffer(payload,np.uint8),0);raw_count+=1
            sets={m:[] for m in METHODS}
            for j in (0,1):
                pix=a['pixels'][(a['frame_index']==fi)&(a['laser_id']==j)]
                qs=[q for q in quality if q['frame_index']==fi and q['laser']==j and q['accepted']]
                assert np.allclose(pix,np.array([q['pixel'] for q in qs]))
                variants,descriptors,valid=profile_alternatives(gray,pix,qs)
                for m in METHODS:sets[m].append(variants[m])
                desc.extend(dict(r,batch=batch,frame=fi,laser=j,common_valid=bool(v)) for r,v in zip(descriptors,valid))
            for method in METHODS:
                configs=[(100,2)] if method!='gaussian' else [(w,d) for w in (60,100,150) for d in (2,3)]
                for width,degree in configs:
                    c=crossing(sets[method],K,D,width,degree)
                    row=dict(batch=batch,frame=fi,phase=f['capture_phase'],angle_deg=f['encoder_predicted_angle_deg'],method=method,half_width_px=width,degree=degree,supported=c is not None)
                    if c:
                        gaps={}
                        for name,planes in models.items():
                            zs=[-p[3]/(p[:3]@c['ray']) for p in planes];gaps[name]=float(zs[1]-zs[0])
                        row.update(**c,gaps_mm=gaps)
                    records.append(row)
            if fi%20==0:print(f'{batch} frame {fi}',flush=True)
        overlap[batch],plots[batch]=surface_overlap(a['xyz_reference_mm'],a['laser_id'],axis,center)
    combined=ROOT/'results/reconstruction/20261114_192406_f5e7b08f_cup_combined_preview/points.npz'
    hashes[str(combined)]=hashlib.sha256(combined.read_bytes()).hexdigest();a=np.load(combined)
    overlap['combined'],plots['combined']=surface_overlap(a['xyz_reference_mm'],a['laser_id'],axis,center)
    summaries={}
    for batch in SOURCES:
        summaries[batch]={}
        for method in METHODS:
            rows=[r for r in records if r['batch']==batch and r['method']==method and r['half_width_px']==100 and r['degree']==2 and r['supported']]
            summaries[batch][method]={m:stats([r['gaps_mm'][m] for r in rows]) for m in models}
    gauge=read(ROOT/'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json')
    previous=read(ROOT/'results/calibration/20261114_183816_56a85d9b_material_time/report.json')
    report=dict(protocol=protocol,raw_images_verified=raw_count,summary=summaries,surface_overlap=overlap,crossing_records=records,
                gauge_original_crossing=gauge['supported_crossing_depth_difference_mm'],gauge_method_comparison=previous['crossing_method_comparison']['metal'],
                limits=['Cup is curved, printed and not dimensionally certified. Metal/paper depth, pose, pixel position, time and motion differ.',
                        'Crossing centers are interpolated across an excluded two-stripe overlap; sensitivity to polynomial bandwidth/order is reported.',
                        'Same-frame crossing excludes rotary axis and encoder alignment, but does not distinguish optical state, plane calibration, lens and shared center bias.',
                        'Surface overlap includes rotation/timing and interpolation uncertainty. No cone/cylinder, ICP, smoothing or parameter fit.',
                        'Alternative estimators share images and are not independent truth; existing candidate is diagnostic only.'])
    assert frozen_inputs()==inputs
    for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    report['source_hashes_unchanged']=hashes;report['calibration_hashes_unchanged']=True
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'profile_descriptors.json').write_text(json.dumps(desc))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for batch,color in [('cup_5s','tab:blue'),('cup_10s','tab:orange')]:
        rows=[r for r in records if r['batch']==batch and r['method']=='gaussian' and r['half_width_px']==100 and r['degree']==2 and r['supported']]
        axes[0,0].plot([r['angle_deg'] for r in rows],[r['gaps_mm']['active'] for r in rows],'.',label=batch,color=color)
        for w in (60,100,150):
            rr=[r for r in records if r['batch']==batch and r['method']=='gaussian' and r['half_width_px']==w and r['degree']==2 and r['supported']]
            axes[0,1].plot([r['angle_deg'] for r in rr],[r['gaps_mm']['active'] for r in rr],'.',alpha=.6,label=f'{batch}, +/-{w}px')
    axes[0,0].axhline(gauge['supported_crossing_depth_difference_mm']['mean'],c='black',ls='--',label='Gauge mean (other depths)')
    for ax in axes[0]:ax.axhline(0,c='gray',lw=.7);ax.set_xlabel('Encoder-model angle within batch (deg)');ax.set_ylabel('Same-ray Z negative - positive (mm)');ax.legend(fontsize=7)
    axes[0,0].set_title('Fixed active planes, no rotary transform');axes[0,1].set_title('Crossing curve-fit sensitivity')
    g,delta=plots['combined']
    sc=axes[1,0].scatter(g[:,0],g[:,1],c=delta,s=3,cmap='coolwarm');fig.colorbar(sc,ax=axes[1,0],label='Radial negative - positive (mm)')
    axes[1,0].set(xlabel='Azimuth arc coordinate (mm)',ylabel='Axis height (mm)',title='Measured overlap; max triangle edge 2 mm')
    for batch in SOURCES:
        axes[1,1].plot(METHODS,[summaries[batch][m]['active'].get('mean',np.nan) for m in METHODS],'.-',label=batch)
    axes[1,1].axhline(0,c='gray');axes[1,1].set(ylabel='Mean crossing Z gap (mm)',title='Alternative centers, same image support');axes[1,1].tick_params(axis='x',rotation=25);axes[1,1].legend()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'output':str(out),'summary':summaries,'overlap':overlap}),flush=True)


if __name__=='__main__':main()
