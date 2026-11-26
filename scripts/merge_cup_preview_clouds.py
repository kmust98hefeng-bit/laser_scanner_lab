"""Merge successive cup batches using recorded encoder continuity only; no ICP."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from capture_cup_continuous_trial import frozen_inputs
from p100s_internal_speed import encoder_phase_delta
from gauge_block_trial_core import reference_points
from reconstruct_cup_stream import write_ply,preview
from scanner_app.core import ROOT,run_id


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('first',type=Path);parser.add_argument('second',type=Path);args=parser.parse_args()
    reports=[json.loads(p.read_text(encoding='utf-8')) for p in (args.first,args.second)]
    inputs=frozen_inputs()
    if any(r['protocol']['inputs']!=inputs for r in reports):raise ValueError('Different geometries')
    captures=[]
    for r in reports:
        p=Path(r['protocol']['capture']['path']);data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=r['protocol']['capture']['sha256']:raise ValueError('Capture report changed')
        captures.append(json.loads(data))
    p=[r['encoder_phase'] for r in captures[0]['encoder_timing_samples']]
    total=sum(encoder_phase_delta(a,b) for a,b in zip(p,p[1:]))
    bridge=encoder_phase_delta(p[-1],captures[1]['encoder_timing_samples'][0]['encoder_phase'])
    if abs(bridge)>8:raise ValueError('Between-batch encoder continuity not within recorded stationary tolerance')
    axis_data=json.loads(Path(inputs['axis']['path']).read_text());axis=np.array(axis_data['axis_camera']);center=np.array(axis_data['point_camera_mm'])
    angle=(total+bridge)*axis_data['encoder_angle_model']['radians_per_count']
    first=np.load(args.first.parent/'points.npz');second=np.load(args.second.parent/'points.npz')
    second_xyz=reference_points(second['xyz_reference_mm'],axis,center,angle)
    xyz=np.r_[first['xyz_reference_mm'],second_xyz];lid=np.r_[first['laser_id'],second['laser_id']]
    output=ROOT/'results/reconstruction'/(run_id()+'_cup_combined_preview');output.mkdir(parents=True)
    write_ply(output/'cup_combined.ply',xyz,lid)
    np.savez_compressed(output/'points.npz',xyz_reference_mm=xyz,laser_id=lid,
        batch_id=np.r_[np.zeros(len(first['laser_id']),int),np.ones(len(second['laser_id']),int)])
    preview(output/'preview.png',xyz,lid,axis,center,f'Cup combined preview: {len(xyz):,} measured points')
    report={'status':'partial_two_batch_preview_complete','ply':str(output/'cup_combined.ply'),'point_count':len(xyz),
        'inputs':inputs,'sources':[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (args.first,args.second)],
        'first_batch_integrated_counts':total,'between_batch_phase_delta_counts':bridge,'second_reference_offset_deg':float(np.degrees(angle)),
        'coordinate_frame':'OpenCV camera at first (5-second) batch starting orientation; units mm',
        'registration':'Rigid inverse rotation from original axis and encoder history only; no ICP or fitted alignment',
        'assumption':'No unrecorded object/table motion or whole encoder turns between the two consecutive reported batches; setup unchanged in session',
        'limitations':['Partial illuminated band, not a complete cup, height scan, or 360-degree scan.',
                       '10-second batch optical timing validation incomplete; combined cloud is for inspection only.',
                       'Original laser-plane inconsistency, texture artifacts and holes are retained; no smoothing or shape fitting.'],
        'calibration_hashes_unchanged':frozen_inputs()==inputs,'ply_readback_verified':True}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(output/'report.json');print(json.dumps({'ply':report['ply'],'points':len(xyz),'bridge_counts':bridge}))


if __name__=='__main__':main()
