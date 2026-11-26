"""Compare independent, shared and jointly refined laser planes on the frozen stereo split."""
import json

import cv2
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import match_stripe, project, stereo_board_mesh, triangulate, und
from compare_subpixel_checker_planes import FIT, TEST, PRIOR, extract, score_dist
from diagnose_stereo_stripe_stations import CAL, LABELS, STEREO, digest, intersect, native_plane, rays, read, rms
from scanner_app.core import run_id
from scanner_app.target_views import grid_orientations
from solve_turntable_calibration import laser_free_corners, stereo_board_stripes


BASE = CAL / '20261125_120638_a6cb8871_subpixel_checker_planes/planes.json'
BOARD = np.c_[np.mgrid[:11, :8].T.reshape(-1, 2)*10., np.zeros(88)]


def load_images(base, models, *, supplemental=()):
    prior = read(PRIOR/'manifest.json')
    assert digest(PRIOR/'manifest.json') == base['prior_manifest_sha256']
    corners = {}
    selected = {frame['sha256'] for frame in base['frames']}
    for source in prior['sources']:
        assert digest(source['path']) == source['sha256']
        for group in read(source['path']).get('groups', {}).values():
            for frame in group:
                if frame['image_sha256'] in selected:
                    corners[frame['image_sha256']] = frame['corners_px']
    data = {}
    for frame in base['frames']:
        station, rep, j = (frame[k] for k in ('station', 'repeat', 'camera'))
        assert ((station in FIT and rep==0 and frame['role']=='fit') or
                (station in TEST and frame['role']=='holdout') or
                (station in supplemental and station not in FIT+TEST and frame['role']=='supplemental'))
        assert digest(frame['path']) == frame['sha256']
        im = cv2.imread(frame['path'], cv2.IMREAD_GRAYSCALE)
        grid = np.array(corners[frame['sha256']])
        diag = {}
        old = stereo_board_stripes(im, grid, diagnostics=diag)
        keep = laser_free_corners(grid, old, 26)
        entries = [extract(im, grid, keep, models[j], old[label], diag[label]) for label in LABELS]
        whites = [e['new'][e['new_ok'] & (e['region']=='white')] for e in entries]
        data.setdefault((station, rep), {})[j] = dict(grid=grid, keep=keep, entries=entries, whites=whites,
                                                      rays=[rays(p, models[j]) for p in whites])
    return data


def stereo_board_pose(pair, models, R, t):
    a, b = pair[0], pair[1]
    keep = a['keep']
    ok, rot, trans = cv2.solvePnP(BOARD[keep], a['grid'][keep], *models[0])
    if not ok:
        raise ValueError('Primary board pose failed')
    projected = project((BOARD @ cv2.Rodrigues(rot)[0].T + trans.ravel()) @ R.T + t, models[1])
    variants = zip(grid_orientations(b['grid'].reshape(8,11,2)), grid_orientations(b['keep'].reshape(8,11)))
    grid, mask = min(variants, key=lambda gm: rms((gm[0].reshape(-1,2)-projected)[gm[1].ravel()]))
    pair[0]['target'] = BOARD[keep], a['grid'][keep]
    pair[1]['target'] = BOARD[mask.ravel()], grid.reshape(-1,2)[mask.ravel()]
    return np.r_[rot.ravel(), trans.ravel()]


def robust(residual):
    # Signed square root of twice the soft-L1 cost, transition at one pixel.
    return residual * np.sqrt(2/(1+np.hypot(1, residual)))


def pose_residual(pair, pose, models, R, t):
    board_R = cv2.Rodrigues(pose[:3])[0]
    values = []
    for j in range(2):
        target, obs = pair[j]['target']
        xyz = target @ board_R.T + pose[3:]
        if j:
            xyz = xyz @ R.T + t
        values.append(robust(project(xyz, models[j]) - obs).ravel() / np.sqrt(len(obs)))
    return values


def board_plane(pose):
    n = cv2.Rodrigues(pose[:3])[0][:,2]
    return np.r_[n, -n@pose[3:]]


def line_error(rr, board, plane, model):
    # Project the board/laser intersection line in undistorted image coordinates.
    line = board[3]*plane[:3] - plane[3]*board[:3]
    K = model[0]
    return (rr @ line) / np.hypot(line[0]/K[0,0], line[1]/K[1,1])


def fit(train, poses, models, R, t, baseline, shared, adjust, use_matches=False):
    keys = [(j,k) for j in range(1 if shared else 2) for k in range(2)]
    seeds = np.array([baseline[j,k] for j,k in keys])
    axes = [null_space(p[None,:3]) for p in seeds]
    pivots = []
    for j,k in keys:
        chunks = []
        for pair, pose in zip(train, poses):
            plane = native_plane(board_plane(pose),R,t,True) if j else board_plane(pose)
            chunks.append(intersect(pair[j]['rays'][k],plane).mean(0))
        pivots.append(np.mean(chunks,axis=0))
    def unpack(x):
        planes = {}
        for i,(j,k) in enumerate(keys):
            coeff = seeds[i]
            v = x[3*i:3*i+3]
            n = coeff[:3] + axes[i] @ v[:2]
            n /= np.linalg.norm(n)
            planes[j,k] = np.r_[n, coeff[3] + (coeff[:3]-n)@pivots[i] + v[2]]
            if shared:
                planes[1,k] = native_plane(planes[0,k], R, t, True)
        fitted_poses = x[3*len(keys):].reshape(-1,6) if adjust else poses
        return planes, fitted_poses
    def objective(x):
        planes, fitted_poses = unpack(x)
        values = []
        for pair, pose in zip(train, fitted_poses):
            if adjust:
                values.extend(pose_residual(pair, pose, models, R, t))
            board = board_plane(pose)
            for j in range(2):
                b = native_plane(board,R,t,True) if j else board
                for k,rr in enumerate(pair[j]['rays']):
                    err = line_error(rr, b, planes[j,k], models[j])
                    values.append(robust(err) / np.sqrt(2*len(rr)))
                    if use_matches:
                        src, dest_xy = pair[j]['matches'][k]
                        xyz = intersect(src,planes[j,k])
                        other = (xyz-t)@R if j else xyz@R.T+t
                        predicted = other[:,:2] / other[:,2,None]
                        focal = models[1-j][0].diagonal()[:2]
                        residual = (predicted-dest_xy)*focal
                        values.append(robust(residual).ravel()/np.sqrt(2*len(src)))
        return np.concatenate(values)
    x0 = np.zeros(3*len(keys))
    if adjust:
        x0 = np.r_[x0, np.ravel(poses)]
    opt = least_squares(objective, x0, x_scale='jac', ftol=1e-10, max_nfev=200)
    if not opt.success:
        raise ValueError(opt.message)
    planes, fitted = unpack(opt.x)
    return planes, dict(cost=opt.cost, nfev=opt.nfev, poses=np.asarray(fitted).tolist())


def branch_check(train, poses, models, R,t, baseline):
    checks = []
    for station, pair, pose in zip(FIT,train,poses):
        for j in range(2):
            b = native_plane(board_plane(pose),R,t,True) if j else board_plane(pose)
            for k,rr in enumerate(pair[j]['rays']):
                other = [native_plane(baseline[1-j,m],R,t,bool(j)) for m in range(2)]
                scores = [float(np.median(abs(line_error(rr,b,p,models[j])))) for p in other]
                if scores[k] >= scores[1-k]:
                    raise ValueError('Ambiguous cross-camera laser identity in training')
                checks.append(dict(station=station,camera=j,branch=LABELS[k],same_px=scores[k],swapped_px=scores[1-k]))
    return checks


def crossing(white_rays):
    lines = []
    for rr in white_rays:
        xy = rr[:,:2]
        mean = xy.mean(0)
        normal = np.linalg.svd(xy-mean,full_matrices=False)[2][-1]
        lines.append(np.r_[normal,-mean@normal])
    v = np.cross(*lines)
    v /= v[2]
    for rr in white_rays:
        direction = np.linalg.svd(rr[:,:2]-rr[:,:2].mean(0),full_matrices=False)[2][0]
        span = rr[:,:2]@direction
        if not span.min() <= v[:2]@direction <= span.max():
            return None
    return v[None,:]


def evaluate(data, methods, models, R, t, *, stations=TEST):
    tx,ty,tz = t
    E = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    rows = []
    for (station, rep), pair in data.items():
        if station not in stations:
            continue
        ref = stereo_board_mesh([pair[j]['grid'].reshape(8,11,2) for j in range(2)],
                                [pair[j]['keep'].reshape(8,11) for j in range(2)], models,R,t)
        def add(name, metric, j, branch, err):
            rows.append(dict(station=station,repeat=rep,method=name,metric=metric,camera=j,
                             branch=branch,n=len(err),rms_mm=rms(err) if len(err) else None))
        for j in range(2):
            cross = crossing(pair[j]['rays'])
            for name, planes in methods.items():
                gaps = [] if cross is None else np.linalg.norm(intersect(cross,planes[j,0])-intersect(cross,planes[j,1]),axis=1)
                add(name,'two_laser_crossing',j,'both',gaps)
            for k,label in enumerate(LABELS):
                entry = pair[j]['entries'][k]
                distances = {name:score_dist(entry,planes[j,k],'new',j,models,ref,R,t) for name,planes in methods.items()}
                common = np.logical_and.reduce([np.isfinite(v) for v in distances.values()])
                for name, vals in distances.items():
                    add(name,'mesh_white',j,label,vals[common & (entry['region']=='white')])
                    add(name,'mesh_all',j,label,vals[common])
                # Correspondences depend only on stereo epipolar geometry and continuous white stripe segments.
                src,dest = pair[j]['whites'][k], pair[1-j]['whites'][k]
                ids,xy = match_stripe(src,dest,models[j],models[1-j],E if j==0 else E.T)
                if not len(ids):
                    raise ValueError('No white epipolar matches')
                rr = rays(src[ids],models[j])
                other = np.c_[xy,np.ones(len(xy))]
                a,b = (rr,other) if j==0 else (other,rr)
                stereo_xyz = triangulate(a[:,:2],b[:,:2],R,t)
                assert np.all(stereo_xyz[:,2]>0) and np.all((stereo_xyz@R.T+t)[:,2]>0)
                for name, planes in methods.items():
                    primary = intersect(a,planes[0,k])
                    secondary = (intersect(b,planes[1,k])-t)@R
                    add(name,'cross_camera_gap',j,label,np.linalg.norm(primary-secondary,axis=1))
                    source = primary if j==0 else secondary
                    add(name,'direct_stereo',j,label,np.linalg.norm(source-stereo_xyz,axis=1))
    return pd.DataFrame(rows)


def main():
    base = read(BASE)
    assert tuple(base['fit']) == FIT and tuple(base['heldout']) == TEST and digest(STEREO)==base['stereo_sha256']
    st = read(STEREO)
    R,t = np.array(st['R']),np.array(st['t_mm'])
    models = []
    for path in st['intrinsics_files']:
        d = read(path)
        models.append((np.array(d['camera_matrix']), np.array(d['distortion'])))
    baseline = {(p['camera'],LABELS.index(p['branch'])):np.array(p['coefficients']) for p in base['planes']
                if p['center']=='new' and p['fit_region']=='white'}
    data = load_images(base, models)
    train = [data[s,0] for s in FIT]
    poses = []
    for pair in train:
        x0 = stereo_board_pose(pair,models,R,t)
        opt = least_squares(lambda x:np.concatenate(pose_residual(pair,x,models,R,t)),x0,x_scale='jac')
        assert opt.success
        poses.append(opt.x)
    identity = branch_check(train,poses,models,R,t,baseline)
    tx,ty,tz = t
    essential = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    match_counts = []
    for station,pair in zip(FIT,train):
        for j in range(2):
            pair[j]['matches'] = []
            for k,label in enumerate(LABELS):
                src,dest = pair[j]['whites'][k],pair[1-j]['whites'][k]
                ids,xy = match_stripe(src,dest,models[j],models[1-j],essential if j==0 else essential.T)
                if not len(ids):
                    raise ValueError('Missing training stripe matches')
                pair[j]['matches'].append((pair[j]['rays'][k][ids],xy))
                match_counts.append(dict(station=station,camera=j,branch=label,n=len(ids)))
    methods = {'previous':baseline}
    details = {}
    for name,shared,adjust,use_matches in [('independent',False,False,False),('shared',True,False,False),
            ('joint',True,True,False),('independent_stereo',False,True,True),('joint_stereo',True,True,True)]:
        methods[name],details[name] = fit(train,poses,models,R,t,baseline,shared,adjust,use_matches)
    metrics = evaluate(data,methods,models,R,t)
    out = CAL/(run_id()+'_stereo_joint_planes')
    out.mkdir()
    metrics.to_csv(out/'heldout.csv',index=False)
    keys = ['repeat','metric','camera','branch','method']
    groups = metrics.groupby(keys)
    summary = groups.agg(n=('n','sum'),stations=('rms_mm','count'),rms_mm=('rms_mm',lambda x:rms(x.dropna()) if x.count() else None))
    summary.to_csv(out/'summary.csv')
    report = dict(baseline=str(BASE),baseline_sha256=digest(BASE),stereo=str(STEREO),stereo_sha256=digest(STEREO),
        fit=FIT,heldout=TEST,serials=st['serials'],identity=identity,solver=details,training_matches=match_counts,
        stereo_match_objective='For the two *_stereo variants, identical additional white-stripe epipolar matches in both directions. Project each source ray/plane intersection into the opposite undistorted image and penalize its 2D error in pixels. Both methods adjust all three board poses. Match blocks use the same per-camera and per-branch weights as the board/stripe blocks, with the same 1 px robust loss.',
        protocol='Frozen intrinsics and stereo transform. Same white subpixel samples, first pair at three training stations. Independent controls share stereo board poses and projection objective with the fixed-pose shared-plane model. Final joint solver also adjusts three board poses. Corner residuals in raw pixels, stripe residuals in undistorted pixels. Per station and camera, corner block mean squared vector length and mean of the two stripe blocks, soft-L1 1 px. Held-out associations are purely image-based. Cross-camera gap uses white epipolar matches per source direction. Separate mesh uses stereo triangulated corners. Two-laser crossing is a within-camera projected line intersection interpolated within both observed spans, not a measured centre at the crossing. Equal-station RMS per repeat.',
        planes={name:[dict(camera=j,branch=LABELS[k],native_coefficients_mm=p.tolist()) for (j,k),p in planes.items()]
                for name,planes in methods.items()})
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(out,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
