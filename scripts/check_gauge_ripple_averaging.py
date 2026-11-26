"""Measure how much fixed-position three-frame averaging reduces gauge stripe ripple."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from adjust_white_board_planes import MASKS, PREVIOUS, rms
from capture_cup_continuous_trial import frozen_inputs
from fit_restricted_joint_planes import GAUGE, LABELS, read, save
from gauge_block_trial_core import reference_points
from laser_profile_refinement import refine_stripes
from reconstruct_gauge_block_trial import plane_fit
from replay_board_dual_laser_check import checked
from scanner_app.core import ROOT, run_id
from scanner_app.reconstruction import intersect_camera_rays


def metrics(residuals):
    average = residuals.mean(axis=0)
    # Same height axis and linear trend operator for all three repeats.
    single = rms(residuals)
    averaged = rms(average)
    dispersion = rms(residuals-average)
    np.testing.assert_allclose(single**2, averaged**2 + dispersion**2)
    return dict(points=len(average), single_rms_mm=single, averaged_rms_mm=averaged,
                within_triplet_rms_mm=dispersion, individual_rms_mm=[rms(r) for r in residuals],
                rms_reduction_percent=100*(1-averaged/single))


def main():
    inputs = frozen_inputs()
    hashes = read(PREVIOUS)['source_hashes_unchanged']
    protocol = json.loads(checked(GAUGE/'protocol.json', hashes[str(GAUGE/'protocol.json')]))
    base_path = Path(protocol['baseline'])
    base = json.loads(checked(base_path, protocol['baseline_sha256']))
    capture = json.loads(checked(base['capture']['path'], base['capture']['sha256']))
    path = base_path.with_name('points.npz')
    checked(path, protocol['baseline_npz_sha256'])
    old = np.load(path)
    for path in (GAUGE/'all_candidates.npz', GAUGE/'points.npz', MASKS):
        checked(path, hashes[str(path)])
    cached = np.load(GAUGE/'all_candidates.npz')
    blank = ~np.load(MASKS)['text_mask']
    normal = plane_fit(np.load(GAUGE/'points.npz')['xyz_reference_mm'])[1][-1]
    camera = read(inputs['intrinsics']['path'])
    k, d = np.array(camera['camera_matrix']), np.array(camera['distortion'])
    planes = read(inputs['laser']['path'])['result']
    axis = read(inputs['axis']['path'])
    out = ROOT/'results/reconstruction'/(run_id()+'_gauge_ripple_averaging')
    out.mkdir()
    shutil.copyfile(__file__, out/'source_check_gauge_ripple_averaging.py')
    save(out/'protocol.json', dict(inputs=inputs, baseline=str(base_path), roi='Archived blank mask',
         support='Identical original raw seeds; accept in all three frames with archived Gaussian profile gates. No geometric rejection. First frame checked against archived refined centers.',
         metric='Per station and laser, remove offset and linear trend using the same first-frame along-stripe coordinate. Pool squared residuals of three individual frames and compare with their pointwise mean.'))
    records, pooled, raw_hashes = [], [[],[]], {}
    for i, frame in enumerate(base['frames']):
        station = old['station_id'] == i
        groups = [np.flatnonzero(station & (old['laser_id']==j)) for j in (0,1)]
        seeds = {label:old['pixels'][ids] for label,ids in zip(LABELS,groups)}
        runs = []
        for entry in capture['groups'][frame['station']]:
            payload = checked(entry['image'], entry['image_sha256'])
            raw_hashes[entry['image']] = entry['image_sha256']
            image = cv2.imdecode(np.frombuffer(payload,np.uint8),0)
            runs.append(refine_stripes(image,seeds,protocol['profile_config']))
        assert len(runs)==3
        for j,(label,ids) in enumerate(zip(LABELS,groups)):
            np.testing.assert_allclose(runs[0][label]['pixels'],cached['pixels'][ids],atol=1e-6,rtol=0)
            use = blank[ids] & np.logical_and.reduce([r[label]['accepted'] for r in runs])
            plane = np.array(planes[label]['laser_plane']['coefficients'])
            xyz = np.array([reference_points(intersect_camera_rays(r[label]['pixels'][use],k,d,plane),
                            np.array(axis['axis_camera']),np.array(axis['point_camera_mm']),
                            np.deg2rad(frame['encoder_predicted_angle_deg'])) for r in runs])
            center,basis,_ = plane_fit(xyz[0])
            along = (xyz[0]-center)@basis[0]
            design = np.column_stack((np.ones(len(along)),along))
            height = (xyz-center)@normal
            residual = height-(design@np.linalg.lstsq(design,height.T,rcond=None)[0]).T
            records.append(dict(station=i,laser=label,**metrics(residual)))
            pooled[j].append(residual)
        print('Station',i+1,flush=True)
    assert len(records)==34 and len(raw_hashes)==51 and inputs==frozen_inputs()
    result = dict(stations=17, input_image_hashes=raw_hashes, by_station=records,
                  channels={label:metrics(np.hstack(v)) for label,v in zip(LABELS,pooled)},
                  overall=metrics(np.hstack(pooled[0]+pooled[1])),
                  limits='Historical gauge face only. Repeated sensor-space samples at stationary poses; reproducible shape can include actual topography, speckle, optics and extraction bias. Not a flatness or size calibration.')
    save(out/'report.json',result)
    print(out,result['overall'],flush=True)


if __name__=='__main__':
    main()
