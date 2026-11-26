"""Experimental axis/encoder relation from a single rigid, laser-off board run.

Angles inferred from camera poses are NOT independent measured table angles.
Held-out poses are predicted with an encoder relation learned on fit frames only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scanner_app.core import ROOT, detect_board, run_id, utc_now
from scanner_app.target_views import grid_orientations
from scanner_app.axis_calibration import rotation_error
from p100s_factory_timed_trial import encoder_phase, encoder_phase_delta, COUNTS_PER_MOTOR_TURN


def fit_observed_axis(observations):
    fit = [r for r in observations if r['role'] == 'fit']
    held = [r for r in observations if r['role'] == 'holdout']
    if len(fit) < 5 or len(held) < 2:
        raise ValueError('Need at least five fit and two held-out poses')
    anchor = fit[0]
    r0, t0, count0 = anchor['rotation'], anchor['translation'], anchor['motor_counts']
    motions = [r['rotation'] @ r0.T for r in fit[1:]]
    _, singular, vectors = np.linalg.svd(np.vstack([m - np.eye(3) for m in motions]))
    if singular[1] < .05:
        raise ValueError('Insufficient observable rotation for an axis')
    axis = vectors[-1]
    rotvecs = np.array([cv2.Rodrigues(m)[0].ravel() for m in motions])
    counts = np.array([r['motor_counts'] - count0 for r in fit[1:]], dtype=float)
    if not np.any(counts) or not np.isfinite(counts).all():
        raise ValueError('Invalid motor count span')
    if np.sum((rotvecs @ axis) * counts) < 0:
        axis = -axis
    angles = rotvecs @ axis
    radians_per_count = float(counts @ angles / (counts @ counts))
    if radians_per_count <= 0 or not np.isfinite(radians_per_count):
        raise ValueError('Could not establish positive encoder-to-optical-angle relation')
    if np.ptp(np.r_[0, angles]) < np.deg2rad(15):
        raise ValueError('Less than 15 degrees observed training span')

    def center_for(angles_to_use):
        motion = [cv2.Rodrigues(axis * a)[0] for a in angles_to_use]
        design = np.vstack([*[np.eye(3) - m for m in motion], axis.reshape(1, 3)])
        target = np.concatenate([*[r['translation'] - m @ t0 for r,m in zip(fit[1:], motion)], [0.]])
        point, _, rank, values = np.linalg.lstsq(design, target, rcond=None)
        if rank != 3:
            raise ValueError('Axis point is not identifiable')
        return point, float(values[0] / values[-1])

    point, condition = center_for(counts * radians_per_count)
    optical_point, _ = center_for(angles)
    result = {'axis_camera': axis.tolist(), 'point_camera_mm': point.tolist(),
              'axis_point_gauge': 'closest point on the axis to the camera origin; dot(axis, point)=0',
              'axis_sign': 'positive motor encoder direction on this run',
              'position_condition_number': condition,
              'optical_only_point_camera_mm': optical_point.tolist(),
              'encoder_angle_model': {'radians_per_count': radians_per_count,
                  'degrees_per_count': float(np.degrees(radians_per_count)),
                  'motor_turns_per_optical_turn': float(2*np.pi/(131072*radians_per_count)),
                  'reference_counts': int(count0), 'reference_frame': anchor['frame_id'],
                  'provenance': 'estimated from training camera poses and motor encoder; not independent output-angle metrology'},
              'training_rotation_span_deg': float(np.degrees(np.ptp(np.r_[0, angles]))),
              'axis_nullspace_singular_values': singular.tolist(), 'frames': []}
    result['frames'] = predict_axis_frames(observations, anchor, axis, point, radians_per_count)
    return result


def predict_axis_frames(observations, anchor, axis, point, radians_per_count):
    r0, t0, count0 = anchor['rotation'], anchor['translation'], anchor['motor_counts']
    frames = []
    for row in observations:
        angle = (row['motor_counts'] - count0) * radians_per_count
        motion = cv2.Rodrigues(axis * angle)[0]
        predicted_r = motion @ r0
        predicted_t = point + motion @ (t0 - point)
        measured_vec = cv2.Rodrigues(row['rotation'] @ r0.T)[0].ravel()
        frames.append({'frame_id': row['frame_id'], 'role': row['role'],
            'encoder_predicted_angle_deg': float(np.degrees(angle)),
            'observed_optical_angle_deg': float(np.degrees(measured_vec @ axis)),
            'angle_residual_deg': float(np.degrees(measured_vec @ axis - angle)),
            'rotation_error_deg': float(np.degrees(rotation_error(row['rotation'], predicted_r))),
            'translation_error_mm': float(np.linalg.norm(row['translation'] - predicted_t)),
            'predicted_rotation': predicted_r.tolist(), 'predicted_translation_mm': predicted_t.tolist()})
    return frames


def sharpest_board_frame(frames):
    centers = np.rint(np.asarray(frames[0]['corners_px'])).astype(int)
    scores = []
    for f in frames:
        if not f.get('board_found') or np.asarray(f['corners_px']).shape != (88,2):
            raise ValueError('Incomplete checkerboard in station repeats')
        image = cv2.imread(f['image'], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError('Cannot read repeat frame')
        values = []
        for x,y in centers:
            patch = image[y-8:y+9,x-8:x+9]
            if patch.shape != (17,17) or patch.var() == 0:
                raise ValueError('Invalid corner contrast or incomplete patch')
            values.append(cv2.Laplacian(patch,cv2.CV_64F)[1:-1,1:-1].var()/patch.var())
        scores.append(float(np.median(values)))
    return frames[int(np.argmax(scores))], scores


def solve(capture_path, intrinsics_path, reverse_axis=None, sharpest_fit=False):
    capture_bytes, intrinsic_bytes = capture_path.read_bytes(), intrinsics_path.read_bytes()
    capture, intr = json.loads(capture_bytes), json.loads(intrinsic_bytes)
    partial = False
    if reverse_axis and capture['status'] == 'failed' and capture.get('axis_return_from'):
        moves = capture['motions']
        partial = (len(capture['stations']) >= 2 and len(moves) == len(capture['stations'])
                   and moves[-1].get('motion_trigger_attempted') is False
                   and moves[-1].get('error','').startswith('零给定使能偏移')
                   and all(m['status'] == 'motor_motion_and_stop_verified' for m in moves[:-1])
                   and all(m['cleanup_stop']['confirmed'] and m.get('restored_parameters')
                           and m['restored_parameters'] == m['original_parameters'] for m in moves))
    if (capture['mode'] != 'axis' or (capture['status'] != 'station_capture_complete' and not partial)
            or capture['laser_state'] != 'off_operator_confirmed'):
        raise ValueError('Need a complete laser-off axis capture with an unchanged rigid board')
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    template = np.zeros((88,3)); template[:,:2] = np.mgrid[:11,:8].T.reshape(-1,2)*10
    observations, audits, selections = [], [], []
    reference_phase = None
    for station in capture['stations']:
        label = station['name']
        if capture.get('secondary_camera'):
            pair = capture['stereo_stations'][label]
            if pair['encoder_span_counts'] > 8:
                raise ValueError('Encoder changed across the stereo pair')
            if intr['serial'] == capture['secondary_camera']['serial']:
                label = pair['secondary_group']
        frames = capture['groups'][label]
        check = capture['stationary_checks'][label]
        if len(frames) != 3 or check['encoder_span_counts'] > 8 or any(s['max_px'] > .5 for s in check['corner_displacement']):
            raise ValueError('Station has not passed original stationary checks')
        for frame in frames:
            image = Path(frame['image']); data = image.read_bytes()
            digest = hashlib.sha256(data).hexdigest(); meta = json.loads(image.with_suffix('.json').read_text())
            if (digest != frame['image_sha256'] or digest != meta['image_sha256']
                    or meta['camera']['serial'] != intr['serial'] or meta['laser_state'] != 'off_operator_confirmed'
                    or meta['settings_readback']['ExposureTime'] != 20000):
                raise ValueError('Source image identity or acquisition settings mismatch')
            for name in ['motor_feedback_before','motor_feedback_after']:
                feedback = meta[name]
                if feedback['speed_rpm'] != 0 or feedback['alarm'] != 0 or feedback['outputs'] != 18:
                    raise ValueError('Capture was not verified disabled and stationary')
            audits.append({'path': str(image), 'sha256': digest})
        frame = frames[0]
        if sharpest_fit and station['role']=='fit':
            frame,scores = sharpest_board_frame(frames)
            selections.append(dict(station=label,scores=scores,selected=frame['image_sha256']))
        gray = cv2.imread(frame['image'], 0)
        first_meta = json.loads(Path(frame['image']).with_suffix('.json').read_text())
        phase = encoder_phase(first_meta['motor_feedback_before']['encoder_words'])
        if reference_phase is None:
            reference_phase = phase
        cumulative = station['cumulative_motor_encoder_counts']
        capture_phase_correction = encoder_phase_delta((reference_phase + cumulative) % COUNTS_PER_MOTOR_TURN, phase)
        if gray is None or list(gray.shape[::-1]) != intr['image_size']:
            raise ValueError('Invalid full-frame image size')
        board = detect_board(gray,11,8)
        if not board['found']:
            raise ValueError('Full checkerboard missing')
        grid = np.array(board['corners']).reshape(8,11,2)
        candidates = []
        variants = grid_orientations(grid) if observations else (grid,)
        for variant in variants:
            corners = variant.reshape(-1,2)
            ok,rv,tv = cv2.solvePnP(template,corners,matrix,distortion)
            if ok:
                rotation = cv2.Rodrigues(rv)[0]
                if np.min((template @ rotation.T + tv.ravel())[:,2]) > 0:
                    candidates.append((rotation,tv.ravel(),corners.copy()))
        if not candidates:
            raise ValueError('Could not determine board pose')
        rotation,translation,corners = min(candidates,key=lambda c: rotation_error(c[0], observations[0]['rotation'])) if observations else candidates[0]
        projected = cv2.projectPoints(template,cv2.Rodrigues(rotation)[0],translation,matrix,distortion)[0].reshape(-1,2)
        observations.append({'frame_id':frame['image_sha256'],'role':station['role'],
            'motor_counts':cumulative + capture_phase_correction,
            'motion_integrated_counts':cumulative, 'capture_phase_correction_counts':capture_phase_correction,
            'rotation':rotation, 'translation':translation,
            'corners':corners,'image':frame['image'],
            'pose_reprojection_rms_px':float(np.sqrt(np.mean(np.sum((projected-corners)**2,axis=1))))})
    if reverse_axis:
        model_bytes = reverse_axis.read_bytes()
        model = json.loads(model_bytes)
        if (capture['direction'] != 'forward' or model['direction'] != 'reverse'
                or model['camera_serial'] != intr['serial']
                or model['inputs']['capture']['sha256'] != capture['outbound_sha256']
                or model['inputs']['intrinsics']['sha256'] != hashlib.sha256(intrinsic_bytes).hexdigest()):
            raise ValueError('Reverse axis does not match the forward validation inputs')
        if {a['sha256'] for a in audits} & {a['sha256'] for a in model['verified_raw_images']}:
            raise ValueError('Forward validation shares images with the reverse run')
        predictions = predict_axis_frames(observations[1:], observations[0], np.array(model['axis_camera']),
                                          np.array(model['point_camera_mm']),
                                          model['encoder_angle_model']['radians_per_count'])
        for row, measured in zip(predictions, observations[1:]):
            rv = cv2.Rodrigues(np.array(row.pop('predicted_rotation')))[0]
            tv = np.array(row.pop('predicted_translation_mm'))
            xy = cv2.projectPoints(template,rv,tv,matrix,distortion)[0].reshape(-1,2)
            row['rigid_prediction_rms_px'] = float(np.sqrt(np.mean(np.sum((xy-measured['corners'])**2,axis=1))))
        result = {
            'status':'completed_station_prefix_validated' if partial else 'forward_stations_validated',
            'camera_serial':intr['serial'], 'verified_raw_images':audits,
            'capture':str(capture_path.resolve()), 'capture_sha256':hashlib.sha256(capture_bytes).hexdigest(),
            'model_path':str(reverse_axis.resolve()), 'model_sha256':hashlib.sha256(model_bytes).hexdigest(),
            'reference_frame':observations[0]['frame_id'], 'frames':predictions,
            'rms':{k:float(np.sqrt(np.mean([r[k]**2 for r in predictions])))
                   for k in ('rotation_error_deg','translation_error_mm','rigid_prediction_rms_px')}}
        output = ROOT/'results/calibration'/(run_id()+'_axis_direction_check')
        output.mkdir()
        path = output/'validation.json'
        path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(path, result['rms'])
        return result
    result = fit_observed_axis(observations)
    if sharpest_fit:
        result['fit_frame_selection'] = {'method':'maximum median contrast-normalized Laplacian variance at 88 fixed 17x17 corner patches; earliest tie', 'stations':selections}
    for row,observed in zip(result['frames'],observations):
        rv = cv2.Rodrigues(np.array(row.pop('predicted_rotation')))[0]
        tv = np.array(row.pop('predicted_translation_mm'))
        predicted = cv2.projectPoints(template,rv,tv,matrix,distortion)[0].reshape(-1,2)
        row.update(image=observed['image'], pose_reprojection_rms_px=observed['pose_reprojection_rms_px'],
                   motion_integrated_counts=observed['motion_integrated_counts'],
                   capture_phase_correction_counts=observed['capture_phase_correction_counts'],
                   observed_motor_counts=observed['motor_counts'],
                   rigid_prediction_rms_px=float(np.sqrt(np.mean(np.sum((predicted-observed['corners'])**2,axis=1)))))
    result.update(status='experimental_fit_completed', created_utc=utc_now(), source='hardware',
        camera_serial=intr['serial'], units='mm', coordinate_frame='OpenCV camera frame',
        board={'inner_columns':11,'inner_rows':8,'square_mm':10}, direction=capture['direction'],
        angle_source='camera-estimated on training images; encoder-predicted on held-out images',
        limitation='No independent output-table angle or absolute XYZ validation; one board installation and direction. Not a verified homing reference.',
        inputs={'capture':{'path':str(capture_path),'sha256':hashlib.sha256(capture_bytes).hexdigest()},
                'intrinsics':{'path':str(intrinsics_path),'sha256':hashlib.sha256(intrinsic_bytes).hexdigest()}},
        verified_raw_images=audits)
    result['validation'] = {}
    for role in ['fit','holdout']:
        rows = [r for r in result['frames'] if r['role']==role]
        result['validation'][role] = {'poses':len(rows), **{key:{'rms':float(np.sqrt(np.mean([r[key]**2 for r in rows]))),
            'max':max(r[key] for r in rows)} for key in ['rotation_error_deg','translation_error_mm','rigid_prediction_rms_px','pose_reprojection_rms_px']}}
    output = ROOT/'results/calibration'/(run_id()+'_observed_axis_solve');output.mkdir()
    path = output/'axis.json';path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(path)
    print(json.dumps({k:result[k] for k in ['axis_camera','point_camera_mm','encoder_angle_model','training_rotation_span_deg','validation']}))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path);parser.add_argument('--intrinsics',required=True,type=Path)
    parser.add_argument('--check-reverse-axis',type=Path)
    parser.add_argument('--sharpest-fit',action='store_true')
    args=parser.parse_args()
    if args.sharpest_fit and args.check_reverse_axis:
        parser.error('Validation uses the original first frame of each station')
    solve(args.capture.resolve(),args.intrinsics.resolve(),args.check_reverse_axis,args.sharpest_fit)
