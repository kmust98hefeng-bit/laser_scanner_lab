"""Export conservative quality outputs without admitting baseline-rejected points."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from reconstruct_cup_stream import write_ply


def export_guarded(report_path):
    report_path=Path(report_path);report=json.loads(report_path.read_text(encoding='utf-8'));folder=report_path.parent;exports={}
    for domain in report['domains']:
        path=folder/f'{domain}_quality_points.npz';a=np.load(path);keep=a['accepted_v1']&a['accepted_v2'];u=a['u_xyz_proxy_mm']
        weights=a['quality_weight']/np.maximum(u,.001)**2;weights[~keep]=0
        destination=folder/f'{domain}_quality_guarded.npz'
        np.savez_compressed(destination,xyz_reference_mm=a['xyz_v2'],pixels=a['pixels_v2'],accepted=keep,laser_id=a['laser_id'],frame_index=a['frame_index'],
                            quality_weight=np.where(keep,a['quality_weight'],0),fusion_weight_mm_minus2=weights,
                            u_center_random_px=a['u_center_random_px'],u_center_model_sensitivity_px=a['u_center_model_sensitivity_px'],u_xyz_random_mm=a['u_xyz_random_mm'],
                            u_xyz_proxy_mm=u,covariance_reference_conditional_mm2=a['covariance_reference_conditional_mm2'])
        ply=None
        if domain!='checkerboard':
            ply=folder/f'{domain}_quality_guarded.ply';write_ply(ply,a['xyz_v2'][keep],a['laser_id'][keep])
        exports[domain]={'npz':str(destination),'ply':None if ply is None else str(ply),'candidate_points':len(keep),'accepted_points':int(keep.sum()),
                         'baseline_rejected_not_readmitted':int((~a['accepted_v1']&a['accepted_v2']).sum()),'source_npz_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    result={'status':'experimental_guarded_outputs_not_activated','source_report':str(report_path),'source_report_sha256':hashlib.sha256(report_path.read_bytes()).hexdigest(),'exports':exports,
            'policy':'Keep original image-quality rejection AND new rejection. Zero weight/missing points for failed candidates. Do not re-admit points because the new flexible model fits them.',
            'uncertainty':'Conditional on fixed calibration; no total XYZ accuracy claim. Fusion weights are suggestions only, no fused/smoothed surface produced.',
            'acceptance':'Adaptive centers remain experimental; original online extraction and calibration are unchanged.'}
    (folder/'guarded_exports.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path);args=parser.parse_args();print(json.dumps(export_guarded(args.report)),flush=True)
