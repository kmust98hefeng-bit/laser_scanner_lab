"""Separate laser-channel layers, rotary revisit differences and within-stripe residuals."""
import json,hashlib
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id
from reconstruct_gauge_block_trial import plane_fit
from diagnose_gauge_block_errors import checked,metrics


def main():
    source=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge'
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    baseline=json.loads(checked(protocol['baseline'],protocol['baseline_sha256']))
    plan=json.loads(checked(protocol['plan']['path'],protocol['plan']['sha256']))
    for item in protocol['inputs'].values():checked(item['path'],item['sha256'])
    a=np.load(source/'points.npz');xyz=a['xyz_reference_mm'];sid=a['station_id'];lid=a['laser_id'];pix=a['pixels']
    old_d=np.load(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')
    text=old_d['text_mask'][a['original_point_id']]
    center,basis,overall=plane_fit(xyz);normal=basis[-1]
    if normal[2]>0:normal=-normal;basis[-1]=normal
    uv=(xyz-center)@basis[:2].T;height=(xyz-center)@normal
    def compare_planes(mask):
        fits=[plane_fit(xyz[mask&(lid==j)])[2] for j in (0,1)]
        offsets=[]
        for f in fits:
            n=np.array(f['normal']);offsets.append(float(-(n@center+f['offset'])/(n@normal)))
        return {'fits':fits,'center_offset_by_laser_mm':offsets,'separation_at_common_center_mm':abs(offsets[1]-offsets[0]),
                'normal_difference_deg':float(np.degrees(np.arccos(np.clip(abs(np.dot(fits[0]['normal'],fits[1]['normal'])),-1,1))))}
    residual=np.zeros(len(xyz));trends=np.zeros(len(xyz));station_rows=[]
    for i in np.unique(sid):
        row={'station':int(i),'angle_deg':baseline['frames'][i]['encoder_predicted_angle_deg'],'source_run':baseline['frames'][i]['source_report_index'],'lasers':{}}
        for j in (0,1):
            mask=(sid==i)&(lid==j);q=xyz[mask];_,_,b=np.linalg.svd(q-q.mean(0),full_matrices=False);t=(q-q.mean(0))@b[0]
            design=np.column_stack([np.ones(len(t)),t]);trend=design@np.linalg.lstsq(design,height[mask],rcond=None)[0]
            residual[mask]=height[mask]-trend;trends[mask]=trend
            blank=mask&(~text)
            row['lasers'][str(j)]={'all_mean_mm':float(height[mask].mean()),'outside_text_mean_mm':float(height[blank].mean()),'within_stripe_mm':metrics(residual[mask])}
        station_rows.append(row)
    # Check two light-plane depths at the SAME image-ray intersection, before rotary transforms.
    crossing=[]
    K=np.array(plan['camera_matrix']);dist=np.array(plan['distortion']);planes=list(plan['laser_planes'].values())
    for i in np.unique(sid):
        lines=[];supports=[];straight=[]
        for j in (0,1):
            pp=pix[(sid==i)&(lid==j)];un=cv2.undistortPoints(pp[:,None,:],K,dist).reshape(-1,2)
            # Pixel-equivalent isotropic units for the robust image fit.
            scale=(K[0,0]+K[1,1])/2
            vx,vy,x,y=cv2.fitLine((un*scale).astype(np.float32),cv2.DIST_HUBER,0,.001,.001).ravel()
            direction=np.array([vx,vy]);origin=np.array([x,y])/scale
            lines.append((direction,origin));supports.append((un-origin)@direction)
            straight.append(float(np.sqrt(np.mean(((un-origin)@np.array([-vy,vx])*scale)**2))))
        (u,p),(v,q)=lines
        if abs(np.linalg.det(np.column_stack([u,-v])))<.1:continue
        t,s=np.linalg.solve(np.column_stack([u,-v]),q-p);point=p+t*u;ray=np.r_[point,1.]
        supported=bool(supports[0].min()<=t<=supports[0].max() and supports[1].min()<=s<=supports[1].max())
        zs=[float(-pl[3]/(np.array(pl[:3])@ray)) for pl in planes]
        crossing.append({'station':int(i),'angle_deg':baseline['frames'][i]['encoder_predicted_angle_deg'],
                         'inside_both_measured_line_spans':supported,'normalized_intersection':point.tolist(),
                         'depths_from_two_laser_planes_mm':zs,'signed_depth_difference_mm':zs[1]-zs[0],
                         'ray_separation_mm':float(abs(zs[1]-zs[0])*np.linalg.norm(ray)),
                         'fitted_stripe_straightness_rms_px':straight})
    pairs=[]
    for i in range(6):
        j=min(range(6,12),key=lambda k:abs(station_rows[k]['angle_deg']-station_rows[i]['angle_deg']))
        pairs.append({'old_station':i,'return_station':j,'angle_difference_deg':station_rows[j]['angle_deg']-station_rows[i]['angle_deg'],
                      'outside_text_mean_return_minus_old_mm':{str(k):station_rows[j]['lasers'][str(k)]['outside_text_mean_mm']-station_rows[i]['lasers'][str(k)]['outside_text_mean_mm'] for k in (0,1)}})
    report={'source':str(source),'source_points_sha256':hashlib.sha256((source/'points.npz').read_bytes()).hexdigest(),
            'evaluation_center_mm':center.tolist(),'all_channels':compare_planes(np.ones(len(xyz),bool)),
            'outside_text_channels':compare_planes(~text),'forward_only_outside_text_channels':compare_planes((sid>=6)&(~text)),
            'within_stripe_nonlinear_mm':metrics(residual),'outside_text_within_stripe_nonlinear_mm':metrics(residual[~text]),
            'per_stripe_mean_and_slope_component_mm':metrics(trends),'station_means':station_rows,'near_pose_returns':pairs,
            'same_image_crossing_depth_checks':crossing,
            'supported_crossing_depth_difference_mm':metrics([c['signed_depth_difference_mm'] for c in crossing if c['inside_both_measured_line_spans']]),
            'limits':['Descriptive geometry only; no calibration, point cloud or per-frame registration changes.',
                      'Crossing is inferred from robust stripe lines on this approximately planar face; a gap is a channel/model inconsistency, not proof of which laser calibration is wrong.',
                      'Image center bias, lens model error, light-plane error and laser drift remain confounded. Rotary axis is absent from the camera-ray crossing computation.',
                      'The lettering region is a pre-existing coarse image-derived region; unmarked face has no independent flatness certificate.']}
    out=ROOT/'results/reconstruction'/(run_id()+'_cloud_layers');out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for j,color in [(0,'tomato'),(1,'seagreen')]:
        m=(lid==j)&(~text)
        axes[0,0].scatter(uv[m,0],height[m],s=3,c=color,label=f'Laser {j}; outside lettering')
        for source,marker in [(0,'o'),(1,'x')]:
            rr=[r for r in station_rows if r['source_run']==source]
            axes[0,1].plot([r['angle_deg'] for r in rr],[r['lasers'][str(j)]['outside_text_mean_mm'] for r in rr],marker=marker,c=color,label=f'L{j}, run {source}')
    axes[0,0].set_xlabel('Face U (mm)');axes[0,0].set_ylabel('Height from common plane (mm)');axes[0,0].set_title('Residual layers after profile refinement');axes[0,0].legend(fontsize=8)
    axes[0,1].set_xlabel('Encoder-predicted angle (deg)');axes[0,1].set_ylabel('Mean height outside lettering (mm)');axes[0,1].legend(fontsize=7)
    valid=[c for c in crossing if c['inside_both_measured_line_spans']]
    axes[1,0].plot([c['angle_deg'] for c in valid],[c['signed_depth_difference_mm'] for c in valid],'o');axes[1,0].axhline(0,c='gray',lw=.7)
    axes[1,0].set_xlabel('Encoder-predicted angle (deg)');axes[1,0].set_ylabel('Laser 1 depth - Laser 0 depth (mm)');axes[1,0].set_title('Same image ray, before rotary compensation')
    sc=axes[1,1].scatter(uv[:,0],uv[:,1],c=residual,s=3,cmap='coolwarm',vmin=-.2,vmax=.2);axes[1,1].set_aspect('equal');axes[1,1].set_xlabel('Face U (mm)');axes[1,1].set_ylabel('Face V (mm)');axes[1,1].set_title('Within-stripe nonlinear residual (diagnostic)');fig.colorbar(sc,ax=axes[1,1],label='mm',extend='both')
    fig.tight_layout();fig.savefig(out/'layers_diagnosis.png',dpi=150)
    print(out);print(json.dumps({k:report[k] for k in ['all_channels','outside_text_channels','forward_only_outside_text_channels','within_stripe_nonlinear_mm','outside_text_within_stripe_nonlinear_mm','per_stripe_mean_and_slope_component_mm','supported_crossing_depth_difference_mm','near_pose_returns']}))


if __name__=='__main__':main()
