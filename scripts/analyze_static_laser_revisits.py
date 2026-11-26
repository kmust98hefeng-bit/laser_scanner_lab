"""Repeat images acquired with no intervening commanded move: descriptive optical drift check."""
import json
from datetime import datetime
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id
from diagnose_gauge_block_errors import checked,metrics
from gauge_block_trial_core import extract_object_stripes,projected_roi,project_reference_patch,stationary_features
from laser_profile_refinement import refine_stripes
from replay_laser_profile_calibration import crossing_ray,depth_gap
from p100s_factory_timed_trial import encoder_phase,_encoder_span


def main():
    pp=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge/protocol.json';gp=json.loads(pp.read_text())
    plan=json.loads(checked(gp['plan']['path'],gp['plan']['sha256']))
    for item in gp['inputs'].values():checked(item['path'],item['sha256'])
    replay=json.loads((ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay/report.json').read_text())
    models={'active':plan['laser_planes'],'candidate':{label:v['candidate_coefficients'] for label,v in replay['lasers'].items()}}
    scenes={'initial_pose':{'angle_deg':0,'groups':[('20261114_175828_62d10269','station_00'),('20261114_175945_9b3eafe8','station_00')]},
            'first_reverse_pose':{'angle_deg':-6.503352969736254,'groups':[('20261114_175945_9b3eafe8','station_01'),('20261114_180225_667ec728','station_01'),('20261114_180337_0cba4a32','station_01')]}}
    output=ROOT/'results/calibration'/(run_id()+'_static_laser_revisits');output.mkdir(parents=True);print(output,flush=True)
    report={'scenes':{},'limitation':'No commanded move between listed bursts, but encoder and printed-text image stability are not independent depth metrology. This bounds short-interval differential line changes only, not drift across laser power cycling.'}
    K=np.array(plan['camera_matrix']);dist=np.array(plan['distortion'])
    for name,scene in scenes.items():
        angle=np.deg2rad(scene['angle_deg']);poly=projected_roi(plan,angle);text=[project_reference_patch(plan,p,angle) for p in plan['texture_reference_polygons_xyz_mm']]
        frames=[];images=[];monitors=[];bursts=[]
        for run,station in scene['groups']:
            stats=[]
            for k in range(3):
                path=ROOT/'captures/gauge_block_trial'/run/f'{station}_{k:02d}.png';meta=json.loads(path.with_suffix('.json').read_text());image=cv2.imdecode(np.frombuffer(checked(path,meta['image_sha256']),np.uint8),0)
                images.append(image);monitors.extend([meta['motor_feedback_before'],meta['motor_feedback_after']])
                refined=refine_stripes(image,extract_object_stripes(image,poly));stripes={label:v['pixels'][v['accepted']] for label,v in refined.items()}
                ray=crossing_ray(stripes,K,dist);row={'image':str(path),'image_sha256':meta['image_sha256'],'utc':meta['trigger_sent_utc'],
                                                  'encoder_phase':encoder_phase(meta['motor_feedback_before']['encoder_words']),
                                                  'counts':{label:len(p) for label,p in stripes.items()},'supported_crossing':ray is not None}
                if ray is not None:row['z_gap_mm']={label:depth_gap(ray,p)['signed_z_gap_mm'] for label,p in models.items()}
                frames.append(row);stats.append(row)
            bursts.append({'run':run,'station':station,'first_utc':stats[0]['utc'],'gaps':{label:metrics([r['z_gap_mm'][label] for r in stats if 'z_gap_mm' in r]) for label in models}})
        try:
            checks=[stationary_features([images[0],image,image],poly,text)[0] for image in images[1:]]
        except ValueError as error:checks=[{'error':str(error)}]
        duration=(datetime.fromisoformat(frames[-1]['utc'])-datetime.fromisoformat(frames[0]['utc'])).total_seconds()
        report['scenes'][name]={'duration_seconds':duration,'encoder_span_counts':_encoder_span(monitors),'printed_texture_checks':checks,'bursts':bursts,'frames':frames,
                                'last_minus_first_mean_gap_mm':{label:bursts[-1]['gaps'][label]['mean']-bursts[0]['gaps'][label]['mean'] for label in models}}
        print(name,json.dumps({k:report['scenes'][name][k] for k in ['duration_seconds','encoder_span_counts','last_minus_first_mean_gap_mm','printed_texture_checks']}),flush=True)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
