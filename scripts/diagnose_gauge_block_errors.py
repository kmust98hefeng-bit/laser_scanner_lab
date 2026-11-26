"""Offline, descriptive error decomposition. Does not change calibration or point clouds."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
from scanner_app.core import ROOT, run_id
from gauge_block_trial_core import extract_object_stripes, reconstruct_stripes, reference_points, project_reference_patch
from scanner_app.reconstruction import intersect_camera_rays


def metrics(v):
    v=np.asarray(v)
    return {'count':len(v),'rms':float(np.sqrt(np.mean(v*v))),'median_abs':float(np.median(abs(v))),
            'p95_abs':float(np.quantile(abs(v),.95)),'max_abs':float(np.max(abs(v))),'mean':float(np.mean(v))}


def checked(path,digest):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Changed input: '+str(path))
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reconstruction',type=Path);args=parser.parse_args()
    r=json.loads(args.reconstruction.read_text(encoding='utf-8'))
    capture=json.loads(checked(r['capture']['path'],r['capture']['sha256']))
    plan=json.loads(checked(r['plan']['path'],r['plan']['sha256']))
    for item in plan['inputs'].values():checked(item['path'],item['sha256'])
    data=np.load(args.reconstruction.parent/'points.npz')
    xyz=data['xyz_reference_mm'];pixels=data['pixels'];sid=data['station_id'];lid=data['laser_id']
    n=np.array(r['overall_plane_diagnostic']['normal']);d=r['overall_plane_diagnostic']['offset'];res=xyz@n+d
    out=ROOT/'results/reconstruction'/(run_id()+'_gauge_block_diagnosis');out.mkdir(parents=True)
    records=[];repeat=[];text_mask=np.zeros(len(xyz),bool);local=np.zeros(len(xyz));smooth=np.zeros(len(xyz));raw_peak=np.zeros(len(xyz));widths=np.zeros(len(xyz));sens=np.zeros(len(xyz));line_px=np.zeros(len(xyz));profiles={};images={}
    labels=list(plan['laser_planes'])
    for i,station in enumerate(capture['stations']):
        frames=capture['groups'][station['name']];im=[]
        for f in frames:im.append(cv2.imdecode(np.frombuffer(checked(f['image'],f['image_sha256']),np.uint8),0))
        images[i]=im[0];angle=station['observed_motor_counts']*plan['encoder_radians_per_count']
        poly=np.array(station['roi_polygon_px']);mask=np.zeros(im[0].shape,np.uint8)
        for patch in plan['texture_reference_polygons_xyz_mm']:
            q=project_reference_patch(plan,patch,angle);cv2.fillConvexPoly(mask,np.rint(q).astype(np.int32),255)
        alt=[]
        for image in im[1:]:
            try:alt.append(extract_object_stripes(image,poly))
            except ValueError as e:alt.append(None);repeat.append({'station':i,'error':str(e)})
        for j,label in enumerate(labels):
            take=np.flatnonzero((sid==i)&(lid==j));p=pixels[take];q=xyz[take]
            center=q.mean(0);_,_,v=np.linalg.svd(q-center,full_matrices=False);t=(q-center)@v[0]
            design=np.column_stack([np.ones(len(t)),t]);linear=design@np.linalg.lstsq(design,res[take],rcond=None)[0]
            smooth[take]=linear;local[take]=res[take]-linear
            pc=p.mean(0);_,_,pv=np.linalg.svd(p-pc,full_matrices=False);direction=pv[0];normal=pv[1];u=(p-pc)@direction
            # Undistorted normalized coordinates remove the camera distortion contribution to straightness.
            und=cv2.undistortPoints(p[:,None,:],np.array(plan['camera_matrix']),np.array(plan['distortion'])).reshape(-1,2)
            uc=und.mean(0);_,_,uv=np.linalg.svd(und-uc,full_matrices=False)
            dev=(und-uc)@uv[-1]*np.mean(np.diag(np.array(plan['camera_matrix']))[:2]);line_px[take]=dev
            xy=np.rint(p).astype(int);text_mask[take]=mask[xy[:,1],xy[:,0]]>0
            offsets=np.arange(-12,12.01,.25);sample=(p[:,None,:]+offsets[None,:,None]*normal).astype(np.float32)
            intens=cv2.remap(im[0].astype(np.float32),sample[:,:,0],sample[:,:,1],cv2.INTER_LINEAR)
            base=np.median(intens[:,[0,1,2,-3,-2,-1]],axis=1);amp=intens.max(1)-base
            widths[take]=np.sum(intens>=base[:,None]+amp[:,None]*.5,axis=1)*.25
            raw_peak[take]=intens.max(1)
            a=intersect_camera_rays(p+normal*.1,np.array(plan['camera_matrix']),np.array(plan['distortion']),np.array(plan['laser_planes'][label]))
            b=intersect_camera_rays(p-normal*.1,np.array(plan['camera_matrix']),np.array(plan['distortion']),np.array(plan['laser_planes'][label]))
            diff=reference_points(a,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)-reference_points(b,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
            sens[take]=abs(diff@n/.2)
            row={'station':i,'source':station['source_report_index'],'laser':j,'angle_deg':station['encoder_predicted_angle_deg'],
                 'plane_residual_mm':metrics(res[take]),'within_stripe_nonlinear_mm':metrics(local[take]),
                 'undistorted_line_residual_px':metrics(dev),'profile_fwhm_median_px':float(np.median(widths[take])),
                 'normal_depth_sensitivity_median_mm_per_px':float(np.median(sens[take]))}
            records.append(row)
            for k,st in enumerate(alt):
                if st is None:continue
                pp=st[label];ut=(pp-pc)@direction;order=np.argsort(ut);ut=ut[order];pp=pp[order]
                ins=np.searchsorted(ut,u);valid=(ins>0)&(ins<len(ut));ins=np.clip(ins,1,len(ut)-1)
                valid&=(ut[ins]-ut[ins-1]<3.1)
                interp=np.column_stack([np.interp(u[valid],ut,pp[:,axis]) for axis in (0,1)])
                displacement=(interp-p[valid])@normal
                xyz2=intersect_camera_rays(interp,np.array(plan['camera_matrix']),np.array(plan['distortion']),np.array(plan['laser_planes'][label]))
                aligned=reference_points(xyz2,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
                delta=(aligned-q[valid])@n
                repeat.append({'station':i,'laser':j,'repeat_index':k+1,'pixel_normal_shift':metrics(displacement),'plane_normal_shift_mm':metrics(delta)})
            for idx,prof in zip(take,intens):profiles[int(idx)]=(offsets,prof)
    # Orthogonal least-squares decomposition within each station/laser stripe.
    assert np.allclose(res,local+smooth)
    assert abs(np.sum(res**2)-np.sum(local**2)-np.sum(smooth**2))<1e-7
    result={'reconstruction':str(args.reconstruction.resolve()),'reconstruction_sha256':hashlib.sha256(args.reconstruction.read_bytes()).hexdigest(),
            'meaning':'Descriptive fitted-plane deviations, not absolute XYZ errors; per-stripe affine removal is diagnostic only, never a corrected cloud.',
            'overall_mm':metrics(res),'within_stripe_nonlinear_mm':metrics(local),'between_and_along_stripe_affine_mm':metrics(smooth),
            'nonlinear_squared_residual_fraction':float(np.sum(local**2)/np.sum(res**2)),
            'text_region_mm':metrics(res[text_mask]),'outside_text_region_mm':metrics(res[~text_mask]),
            'text_fraction':float(text_mask.mean()),'text_fraction_of_over_1mm':float(text_mask[abs(res)>1].mean()),
            'raw_profile_peak':metrics(raw_peak),'sampled_profiles_peak_ge254':int(np.sum(raw_peak>=254)),
            'fwhm_px':metrics(widths),'mm_per_normal_pixel':metrics(sens),'undistorted_line_residual_px':metrics(line_px),
            'station_laser':records,'same_pose_repeats':repeat}
    for name,sel in [('text',text_mask),('outside_text',~text_mask)]:
        result[name+'_nonlinear_mm']=metrics(local[sel])
    rr=[v for v in repeat if 'plane_normal_shift_mm' in v]
    result['repeat_pooled_normal_rms_mm']=float(np.sqrt(sum(v['plane_normal_shift_mm']['rms']**2*v['plane_normal_shift_mm']['count'] for v in rr)/sum(v['plane_normal_shift_mm']['count'] for v in rr)))
    result['repeat_pooled_pixel_rms']=float(np.sqrt(sum(v['pixel_normal_shift']['rms']**2*v['pixel_normal_shift']['count'] for v in rr)/sum(v['pixel_normal_shift']['count'] for v in rr)))
    result['per_laser_nonlinear_mm']={str(j):metrics(local[lid==j]) for j in (0,1)}
    # Rank for inspection only; no points are excluded or overwritten.
    worst=np.argsort(abs(res))[::-1];chosen=[]
    for idx in worst:
        if all(sid[idx]!=sid[o] or np.linalg.norm(pixels[idx]-pixels[o])>35 for o in chosen):chosen.append(int(idx))
        if len(chosen)==6:break
    result['inspected_extremes']=[{'point_index':k,'station':int(sid[k]),'laser':int(lid[k]),'pixel':pixels[k].tolist(),'plane_residual_mm':float(res[k]),'in_text_region':bool(text_mask[k])} for k in chosen]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,4,figsize=(15,10))
    for k,idx in enumerate(chosen):
        ax=axes[k//2,(k%2)*2];bx=axes[k//2,(k%2)*2+1];i=int(sid[idx]);p=pixels[idx];im=images[i]
        x,y=np.rint(p).astype(int);half=45;crop=im[y-half:y+half+1,x-half:x+half+1]
        ax.imshow(crop,cmap='gray',vmin=0,vmax=180,extent=[x-half,x+half,y+half,y-half])
        near=(sid==i)&(np.linalg.norm(pixels-p,axis=1)<40)
        ax.scatter(pixels[near,0],pixels[near,1],s=8,facecolors='none',edgecolors='lime');ax.plot(p[0],p[1],'+',color='red',ms=12)
        ax.set_title(f'S{i}, L{lid[idx]}: {res[idx]:+.2f} mm');ax.set_axis_off()
        off,prof=profiles[idx];bx.plot(off,prof);bx.axvline(0,color='red');bx.set_xlabel('Offset from extracted center (px)');bx.set_ylabel('Gray level');bx.set_title(f'FWHM {widths[idx]:.1f} px')
    fig.suptitle('Largest deviations traced to raw images (green: extracted stripe; red: selected point)');fig.tight_layout();fig.savefig(out/'raw_error_examples.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for j,color in [(0,'tomato'),(1,'seagreen')]:
        for source,marker in [(0,'o'),(1,'x')]:
            a=[v for v in records if v['laser']==j and v['source']==source];a.sort(key=lambda v:v['angle_deg'])
            axes[0].plot([v['angle_deg'] for v in a],[v['plane_residual_mm']['mean'] for v in a],marker=marker,color=color,label=f'L{j}, run{source}')
    axes[0].set_xlabel('Encoder-predicted angle (deg)');axes[0].set_ylabel('Mean common-plane residual (mm)');axes[0].legend(fontsize=7)
    axes[1].hist(local,bins=100,alpha=.8,label='Within-stripe nonlinear');axes[1].hist(smooth,bins=100,alpha=.6,label='Stripe affine component');axes[1].set_xlabel('Diagnostic component (mm)');axes[1].legend(fontsize=7)
    axes[2].scatter(line_px,res,s=2,alpha=.35);axes[2].set_xlabel('Undistorted stripe straightness residual (px)');axes[2].set_ylabel('Common-plane residual (mm)')
    fig.tight_layout();fig.savefig(out/'error_diagnostics.png',dpi=150);plt.close(fig)
    (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(out/'point_diagnostics.npz',common_plane_residual_mm=res,nonlinear_mm=local,affine_mm=smooth,text_mask=text_mask,profile_peak=raw_peak,fwhm_px=widths,normal_sensitivity_mm_per_px=sens,undistorted_line_px=line_px)
    print(out);print(json.dumps({k:v for k,v in result.items() if k not in ('station_laser','same_pose_repeats','inspected_extremes')}))


if __name__=='__main__':main()
