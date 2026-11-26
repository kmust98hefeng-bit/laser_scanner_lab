"""Reconstruct a bounded object-face scan with frozen laser/axis geometry."""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id,utc_now
from gauge_block_trial_core import extract_object_stripes,reconstruct_stripes,reference_points


def plane_fit(points):
    center=points.mean(0);_,values,basis=np.linalg.svd(points-center,full_matrices=False)
    normal=basis[-1];residuals=(points-center)@normal
    return center,basis,{'normal':normal.tolist(),'offset':float(-normal@center),'rms_mm':float(np.sqrt(np.mean(residuals**2))),
                         'p95_abs_mm':float(np.quantile(abs(residuals),.95)),'max_abs_mm':float(abs(residuals).max()),
                         'point_count':len(points)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture',type=Path);args=parser.parse_args()
    source=args.capture.resolve();raw=source.read_bytes();capture=json.loads(raw)
    for item in capture.get('source_reports',[]):
        if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Source capture changed')
    if not capture['stations']:raise ValueError('No accepted stationary object frames')
    if any(m.get('cleanup_error') or not m.get('cleanup_stop',{}).get('confirmed') or not m.get('restored_parameters') for m in capture['motions']):
        raise ValueError('A motion did not confirm stop and restore')
    plan_bytes=Path(capture['plan']['path']).read_bytes();assert hashlib.sha256(plan_bytes).hexdigest()==capture['plan']['sha256'];plan=json.loads(plan_bytes)
    for v in plan['inputs'].values():assert hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()==v['sha256']
    output=ROOT/'results/reconstruction'/(run_id()+'_gauge_block_trial');output.mkdir(parents=True)
    report={'status':'started','created_utc':utc_now(),'capture':{'path':str(source),'sha256':hashlib.sha256(raw).hexdigest()},'capture_status':capture['status'],
            'plan':capture['plan'],'calibration_inputs':plan['inputs'],'frames':[],'verified_raw_images':[],
            'method':'Extract both laser stripes inside a predeclared front-face ROI; intersect calibrated camera rays with their laser planes; undo rotation using frozen axis and encoder relation. No ICP, per-frame rigid registration, dimensional scaling, flattening or point removal based on plane residual.',
            'scope':'Partial front-face patch only. No end-face separation or 40 mm length measurement is made.',
            'nominal_length_mm_not_used':40}
    report['source_reports']=capture.get('source_reports',[])
    report['omitted_groups']=capture.get('omitted_groups',[])
    for group,frames in capture['groups'].items():
        for frame in frames:
            if hashlib.sha256(Path(frame['image']).read_bytes()).hexdigest()!=frame['image_sha256']:raise ValueError('Raw image changed: '+group)
    clouds=[];camera_clouds=[];pixels_all=[];station_ids=[];laser_ids=[];panels=[]
    for i,station in enumerate(capture['stations']):
        label=station['name'];frames=capture['groups'][label]
        checks=capture['stationary_checks'][label]
        assert checks['encoder_span_counts']<=8 and all(c['max_px']<=.5 for c in checks['features'])
        for f in frames:
            image=Path(f['image']);digest=hashlib.sha256(image.read_bytes()).hexdigest();meta=json.loads(image.with_suffix('.json').read_text())
            assert digest==f['image_sha256']==meta['image_sha256']
            assert meta['camera']['serial']==plan['camera_serial'] and meta['laser_state']=='both_on_operator_confirmed'
            assert meta['settings_readback']['ExposureTime']==8000 and meta['settings_readback']['Gain']==0
            for key in ['motor_feedback_before','motor_feedback_after']:
                m=meta[key];assert m['speed_rpm']==0 and m['alarm']==0 and m['outputs']==18
            report['verified_raw_images'].append({'image':str(image),'sha256':digest})
        gray=cv2.imread(frames[0]['image'],0);assert list(gray.shape[::-1])==plan['image_size'];poly=np.array(station['roi_polygon_px'])
        stripes=extract_object_stripes(gray,poly);camera_points=reconstruct_stripes(stripes,plan)
        counts=station['observed_motor_counts'];angle=counts*plan['encoder_radians_per_count'];view=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        cv2.polylines(view,[np.rint(poly).astype(np.int32)],True,(255,128,0),2)
        row={'image':frames[0]['image'],'image_sha256':frames[0]['image_sha256'],'station':label,
             'encoder_predicted_angle_deg':float(np.degrees(angle)),'stripes':{},
             'direction':station.get('direction',capture.get('direction')),
             'source_report_index':station.get('source_report_index',0)}
        for j,(laser,xyz) in enumerate(camera_points.items()):
            aligned=reference_points(xyz,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
            clouds.append(aligned);camera_clouds.append(xyz);pixels_all.append(stripes[laser]);station_ids.extend([i]*len(xyz));laser_ids.extend([j]*len(xyz))
            row['stripes'][laser]={'points':len(xyz),'camera_z_bounds_mm':[float(xyz[:,2].min()),float(xyz[:,2].max())]}
            for x,y in stripes[laser]:cv2.circle(view,(round(x),round(y)),2,[(0,0,255),(0,255,0)][j],-1)
        report['frames'].append(row)
        # Overview crop follows the ROI, but all pixels in the NPZ retain full-frame coordinates.
        x0,y0=np.maximum(np.floor(poly.min(0)).astype(int)-35,0);x1,y1=np.minimum(np.ceil(poly.max(0)).astype(int)+35,np.array(gray.shape[::-1]))
        tile=cv2.resize(view[y0:y1,x0:x1],(480,400));cv2.putText(tile,f'{i+1}: {np.degrees(angle):.2f} deg',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,0),1);panels.append(tile)
    xyz=np.concatenate(clouds);cam=np.concatenate(camera_clouds);pixel=np.concatenate(pixels_all);sid=np.array(station_ids);lid=np.array(laser_ids)
    center,basis,stats=plane_fit(xyz);local=(xyz-center)@basis.T
    report['overall_plane_diagnostic']=stats
    report['per_laser_plane_diagnostic']={str(j):plane_fit(xyz[lid==j])[2] for j in np.unique(lid)}
    report['per_station_plane_diagnostic']={str(i):plane_fit(xyz[sid==i])[2] for i in np.unique(sid)}
    report['per_station_residual_to_common_plane']={str(i):{'mean_mm':float(local[sid==i,2].mean()),'rms_mm':float(np.sqrt(np.mean(local[sid==i,2]**2)))} for i in np.unique(sid)}
    report['registered_bounds_mm']=[xyz.min(0).tolist(),xyz.max(0).tolist()]
    report['observed_camera_z_bounds_mm']=[float(cam[:,2].min()),float(cam[:,2].max())]
    report['station_count']=len(capture['stations']);report['point_count']=len(xyz)
    angles=[f['encoder_predicted_angle_deg'] for f in report['frames']]
    report['encoder_predicted_angle_bounds_deg']=[min(angles),max(angles)]
    report['per_source_plane_diagnostic']={}
    for source_index in sorted({f['source_report_index'] for f in report['frames']}):
        indices=[i for i,f in enumerate(report['frames']) if f['source_report_index']==source_index]
        report['per_source_plane_diagnostic'][str(source_index)]=plane_fit(xyz[np.isin(sid,indices)])[2]
    np.savez_compressed(output/'points.npz',xyz_reference_mm=xyz,xyz_camera_mm=cam,pixels=pixel,station_id=sid,laser_id=lid)
    colors=np.array([[235,65,45],[40,185,90]],np.uint8)[lid]
    with (output/'front_face_cloud.ply').open('w',encoding='ascii') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment units mm; initial scan camera reference frame\nelement vertex '+str(len(xyz))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for point,color in zip(xyz,colors):stream.write(' '.join([*(f'{v:.9f}' for v in point),*(str(v) for v in color)])+'\n')
    if len(panels)%2:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(output/'stripe_review.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(12,5.5));ax=fig.add_subplot(121,projection='3d')
    for j,name,color in [(0,'Laser + slope','#eb412d'),(1,'Laser - slope','#28b95a')]:
        q=local[lid==j];ax.scatter(q[:,0],q[:,1],q[:,2],s=2,c=color,label=name)
    spans=np.maximum(np.ptp(local,axis=0),1);ax.set_box_aspect(spans);ax.set_xlabel('Plane U (mm)');ax.set_ylabel('Plane V (mm)');ax.set_zlabel('Normal (mm)');ax.set_title('Reconstructed front-face patch');ax.legend(fontsize=8)
    bx=fig.add_subplot(122);s=bx.scatter(local[:,0],local[:,1],c=local[:,2],cmap='coolwarm',s=4);bx.set_aspect('equal');bx.set_xlabel('Plane U (mm)');bx.set_ylabel('Plane V (mm)');bx.set_title('Measured deviation from fitted plane');fig.colorbar(s,ax=bx,label='mm')
    fig.suptitle(f'{len(capture["stations"])} stations, {len(xyz)} points; plane RMS {stats["rms_mm"]:.3f} mm (not length accuracy)')
    fig.tight_layout();fig.savefig(output/'reconstruction_preview.png',dpi=160);plt.close(fig)
    report.update(status='experimental_reconstruction_completed',output_directory=str(output),point_cloud=str(output/'front_face_cloud.ply'))
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(output/'report.json');print(json.dumps({k:report[k] for k in ['station_count','point_count','overall_plane_diagnostic','per_laser_plane_diagnostic','observed_camera_z_bounds_mm']}))


if __name__=='__main__':main()
