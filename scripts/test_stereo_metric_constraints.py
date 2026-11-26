"""Offline ablation of checkerboard incidence, matched 3D points and cross-laser closure in mm."""
import json

import cv2
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import match_stripe, project, stereo_board_mesh, triangulate
from compare_stereo_joint_planes import BASE, BOARD, board_plane, crossing, evaluate, load_images
from compare_subpixel_checker_planes import FIT, TEST
from diagnose_stereo_stripe_stations import CAL, LABELS, STEREO, digest, intersect, native_plane, rays, read, rms
from scanner_app.core import run_id


def surface(points):
    center = points.mean(0)
    normal = np.linalg.svd(points-center,full_matrices=False)[2][-1]
    return np.r_[normal,-normal@center]


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(abs(a[:3]@b[:3]),0,1))))


def grid_anchors(info,ids,local,model):
    # Register metric lattice coordinates to measured stereo vertices. Corner IDs
    # follow the local image ordering; reversed board axes do not change distances.
    target = BOARD[ids,:2]
    u,_,v = np.linalg.svd((target-target.mean(0)).T@(local-local.mean(0)),full_matrices=False)
    axes = u@v
    origin = local.mean(0)-target.mean(0)@axes
    observed = rays(info['grid'],model)
    visible = np.zeros(88,bool)
    visible[ids] = True
    anchors = []
    for stripe in info['rays']:
        xy = stripe[:,:2]
        along,normal = np.linalg.svd(xy-xy.mean(0),full_matrices=False)[2]
        line = np.r_[normal,-normal@xy.mean(0)]
        span = xy@along
        items = []
        for a in ids:
            for step,axis,allowed in [(1,1,a%11<10),(11,0,a//11<7)]:
                b = a+step
                if not allowed or not visible[b]:
                    continue
                va,vb = observed[[a,b]]@line
                if va*vb>=0:
                    continue
                hit = observed[a]+(observed[b]-observed[a])*(va/(va-vb))
                if span.min()<=hit[:2]@along<=span.max():
                    items.append((hit,axes[axis],BOARD[a,axis],int(a),int(b)))
        anchors.append(items)
    info.update(axes=axes,origin=origin,anchors=anchors)


def grid_errors(info,k,p):
    items = info['anchors'][k]
    if not items:
        return np.empty(0)
    rr, axes, target,_,_ = zip(*items)
    xyz = intersect(np.array(rr),p)
    return ((xyz-info['origin'])*axes).sum(1)-np.asarray(target)


def prepare(data,models,R,t):
    tx,ty,tz = t
    E = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    checks, counts = [], []
    for (station,rep),pair in data.items():
        grids = [pair[j]['grid'].reshape(8,11,2) for j in range(2)]
        masks = [pair[j]['keep'].reshape(8,11) for j in range(2)]
        _,vertices,_,_,_ = stereo_board_mesh(grids,masks,models,R,t)
        stereo = surface(vertices)
        for j in range(2):
            info = pair[j]
            b = native_plane(stereo,R,t,True) if j else stereo
            keep = info['keep']
            ok,rot,tr = cv2.solvePnP(BOARD[keep],info['grid'][keep],*models[j])
            if not ok:
                raise ValueError('Single-camera board pose failed')
            mono = board_plane(np.r_[rot.ravel(),tr.ravel()])
            local = vertices@R.T+t if j else vertices
            # Recover the observed corner IDs in this camera's native grid order.
            coords = np.flatnonzero(keep)
            dist, nearest = cKDTree(info['grid'][keep]).query(project(local,models[j]),k=2)
            assert (dist[:,0]<.1*dist[:,1]).all() and len(np.unique(nearest[:,0]))==len(local)
            ids = coords[nearest[:,0]]
            grid_anchors(info,ids,local,models[j])
            rr = rays(info['grid'][ids],models[j])
            back = intersect(rr,mono)
            lattice = np.linalg.norm(BOARD[ids,None]-BOARD[None,ids],axis=2)
            edges = np.triu(np.isclose(lattice,10),k=1)
            measured = np.linalg.norm(local[:,None]-local[None,:],axis=2)[edges]
            checks.append(dict(station=station,repeat=rep,role='fit' if station in FIT else 'holdout',
                camera=j,corners=len(local),normal_angle_deg=angle(mono,b),
                stereo_corner_to_mono_plane_mm=rms(local@mono[:3]+mono[3]),
                stereo_corner_to_stereo_plane_mm=rms(local@b[:3]+b[3]),
                mono_ray_to_stereo_corner_mm=rms(np.linalg.norm(back-local,axis=1)),
                adjacent_grid_edges=len(measured),grid_pitch_error_rms_mm=rms(measured-10)))
            info.update(board=b, mono=mono, cross=crossing(info['rays']))
            info['paired_rays'] = []
            if station in FIT:
                for k,label in enumerate(LABELS):
                    src = info['whites'][k]
                    ids, xy = match_stripe(src,pair[1-j]['whites'][k],models[j],models[1-j], E if j==0 else E.T)
                    if not len(ids):
                        raise ValueError('No training matches')
                    a = rays(src[ids],models[j])
                    other = np.c_[xy,np.ones(len(xy))]
                    info['paired_rays'].append((other,a) if j else (a,other))
                    counts.append(dict(station=station,camera=j,branch=label,white=len(src),
                                matches=len(ids),in_span_crossing=info['cross'] is not None))
    return checks, counts


def crossing_line_audit(data,models,R,t):
    # The two physical laser planes intersect along one fixed line in the rig.
    # Triangulate image crossings, learn that line on training only, score all visible crossings.
    rows, points = [], []
    for (station,rep),pair in data.items():
        if any(pair[j]['cross'] is None for j in range(2)):
            continue
        a,b = [pair[j]['cross'][:,:2] for j in range(2)]
        xyz = triangulate(a,b,R,t)[0]
        other = xyz@R.T+t
        assert xyz[2]>0 and other[2]>0
        pred = [project(v[None],mod)[0] for v,mod in zip((xyz,other),models)]
        obs = [project(pair[j]['cross'],models[j])[0] for j in range(2)]
        rows.append(dict(station=station,repeat=rep,role='fit' if station in FIT else 'holdout',
            reprojection_radial_rms_px=rms(np.linalg.norm(np.array(pred)-obs,axis=1)),
            x_mm=xyz[0],y_mm=xyz[1],z_mm=xyz[2]))
        points.append(xyz)
    points = np.array(points)
    train = points[[row['role']=='fit' for row in rows]]
    if len(train)<3:
        raise ValueError('Insufficient stereo crossings for a fixed-line audit')
    center = train.mean(0)
    _,_,axes = np.linalg.svd(train-center,full_matrices=False)
    for row,pt in zip(rows,points):
        row['along_line_mm'] = (pt-center)@axes[0]
        row['distance_to_train_line_mm'] = np.linalg.norm(np.cross(pt-center,axes[0]))
    return rows


def solve(train, base, R,t, shared, matches, cross, board_key, use_grid=False):
    keys = [(j,k) for j in range(1 if shared else 2) for k in range(2)]
    pivots, bases = {},{}
    for j,k in keys:
        pivots[j,k] = np.mean([intersect(pair[j]['rays'][k],pair[j][board_key]).mean(0) for pair in train],axis=0)
        bases[j,k] = null_space(base[j,k][None,:3])
    def decode(x):
        planes = {}
        for i,(j,k) in enumerate(keys):
            ref = base[j,k]
            v = x[3*i:3*i+3]
            n = ref[:3] + bases[j,k]@v[:2]
            n /= np.linalg.norm(n)
            p = np.r_[n,ref[3]+(ref[:3]-n)@pivots[j,k]+v[2]]
            planes[j,k] = p
            if shared:
                planes[1,k] = native_plane(p,R,t,True)
        return planes
    def residual(x):
        planes = decode(x)
        values = []
        for pair in train:
            for j in range(2):
                info = pair[j]
                b = info[board_key]
                for k,rr in enumerate(info['rays']):
                    xyz = intersect(rr,planes[j,k])
                    values.append((xyz@b[:3]+b[3])/np.sqrt(2*len(rr)))
                    if use_grid:
                        offset = grid_errors(info,k,planes[j,k])
                        if len(offset):
                            values.append(offset/np.sqrt(2*len(offset)))
                    if matches:
                        a,c = info['paired_rays'][k]
                        delta = intersect(a,planes[0,k]) - (intersect(c,planes[1,k])-t)@R
                        values.append(delta.ravel()/np.sqrt(2*len(a)))
                if cross and info['cross'] is not None:
                    a,c = [intersect(info['cross'],planes[j,k]) for k in range(2)]
                    values.append((a-c).ravel())
        return np.concatenate(values)
    opt = least_squares(residual,np.zeros(3*len(keys)),x_scale='jac',max_nfev=150,ftol=1e-11)
    if not opt.success or np.linalg.matrix_rank(opt.jac)!=len(opt.x):
        raise ValueError('Nonconvergent or rank-deficient plane fit')
    return decode(opt.x)


def board_coordinates(data,methods,models,R,t):
    tx,ty,tz = t
    E = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    rows = []
    for (station,rep),pair in data.items():
        if station not in TEST:
            continue
        for j in range(2):
            info = pair[j]
            for k,label in enumerate(LABELS):
                src = info['whites'][k]
                ix, xy = match_stripe(src,pair[1-j]['whites'][k],models[j],models[1-j],E if j==0 else E.T)
                other = np.c_[xy,np.ones(len(xy))]
                observed = info['rays'][k][ix,:2]
                primary_xy,secondary_xy = (xy,observed) if j else (observed,xy)
                triangulated = triangulate(primary_xy,secondary_xy,R,t)
                if j:
                    triangulated = triangulated@R.T+t
                assert np.all(triangulated[:,2]>0)
                for name,planes in methods.items():
                    xyz = intersect(info['rays'][k],planes[j,k])
                    dest = intersect(other,planes[1-j,k])
                    dest = dest@R.T+t if j else (dest-t)@R
                    gap = xyz[ix]-dest
                    p_other = native_plane(pair[1-j]['mono'],R,t,bool(j))
                    er = grid_errors(info,k,planes[j,k])
                    rows.append(dict(station=station,repeat=rep,camera=j,branch=label,method=name,
                        white=len(src),matches=len(ix),grid_anchors=len(er),
                        h_stereo_mm=rms(xyz@info['board'][:3]+info['board'][3]),
                        matched_camera_laser_height_mm=rms(xyz[ix]@info['board'][:3]+info['board'][3]),
                        matched_other_laser_height_mm=rms(dest@info['board'][:3]+info['board'][3]),
                        matched_pure_stereo_height_mm=rms(triangulated@info['board'][:3]+info['board'][3]),
                        h_own_mono_mm=rms(xyz@info['mono'][:3]+info['mono'][3]),
                        h_other_mono_mm=rms(xyz@p_other[:3]+p_other[3]),
                        cross_camera_in_plane_mm=rms(np.linalg.norm(gap@info['axes'].T,axis=1)),
                        cross_camera_normal_mm=rms(gap@info['board'][:3]),
                        grid_in_plane_mm=rms(er) if len(er) else None))
    return pd.DataFrame(rows)


def main():
    base = read(BASE)
    assert digest(STEREO)==base['stereo_sha256'] and tuple(base['fit'])==FIT and tuple(base['heldout'])==TEST
    st = read(STEREO)
    R,t = np.array(st['R']),np.array(st['t_mm'])
    models = []
    for path in st['intrinsics_files']:
        d = read(path)
        models.append((np.array(d['camera_matrix']),np.array(d['distortion'])))
    baseline = {(p['camera'],LABELS.index(p['branch'])):np.array(p['coefficients'])
                for p in base['planes'] if p['center']=='new' and p['fit_region']=='white'}
    data = load_images(base,models)
    checks, counts = prepare(data,models,R,t)
    train = [data[s,0] for s in FIT]
    methods = {'previous':baseline}
    for shared,prefix in [(False,'independent'),(True,'shared')]:
        methods[prefix+'_mono_board'] = solve(train,baseline,R,t,shared,False,False,'mono')
        methods[prefix+'_board_grid'] = solve(train,baseline,R,t,shared,False,False,'board',use_grid=True)
        for m,c,suffix in [(False,False,'board'),(False,True,'board_cross'),(True,False,'board_matches'),
                            (True,True,'board_matches_cross')]:
            methods[prefix+'_'+suffix] = solve(train,baseline,R,t,shared,m,c,'board')
    metrics = evaluate(data,methods,models,R,t)
    plane_checks = []
    for (station,rep),pair in data.items():
        if station not in TEST:
            continue
        for j in range(2):
            info = pair[j]
            for name,planes in methods.items():
                points = [intersect(rr,planes[j,k]) for k,rr in enumerate(info['rays'])]
                both = np.concatenate(points)
                plane = surface(both)
                board = info['board']
                plane_checks.append(dict(station=station,repeat=rep,camera=j,method=name,n=len(both),
                    stripe_board_angle_deg=angle(plane,board),
                    centroid_to_board_mm=abs(both.mean(0)@board[:3]+board[3]),
                    stripe_planarity_mm=rms(both@plane[:3]+plane[3]),
                    all_white_to_board_mm=rms(both@board[:3]+board[3])))
    out = CAL/(run_id()+'_stereo_metric_constraints')
    out.mkdir()
    metrics.to_csv(out/'heldout.csv',index=False)
    board_coordinates(data,methods,models,R,t).to_csv(out/'board_coordinates.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'checker_planes.csv',index=False)
    pd.DataFrame(plane_checks).to_csv(out/'two_stripe_planes.csv',index=False)
    pd.DataFrame(crossing_line_audit(data,models,R,t)).to_csv(out/'fixed_crossing_line.csv',index=False)
    groups = metrics.groupby(['repeat','metric','camera','branch','method'])
    groups.agg(n=('n','sum'),stations=('rms_mm','count'),rms_mm=('rms_mm',lambda v:rms(v.dropna()) if v.count() else None)).to_csv(out/'summary.csv')
    report = dict(fit=FIT,heldout=TEST,base=str(BASE),base_sha256=digest(BASE),stereo=str(STEREO),
        stereo_sha256=digest(STEREO),train_counts=counts,serials=st['serials'],
        protocol='Native OpenCV camera coordinates, normalized normals and mm. Fixed stereo and mono board planes from clean corners only. White subpixel stripe centres frozen. Each camera/station contributes the mean of the two mean squared point-to-board distances. Matched-point alternative adds the equally weighted mean squared 3D cross-camera gaps, both epipolar sampling directions. Closure alternative adds one squared 3D cross-laser gap per available camera/station, using a line intersection inside both white-stripe spans. Weight 1 per available block, no further weight selection. No angle positioning or joint intrinsic/extrinsic refinement. Two-stripe plane diagnostics combine all white points from both branches separately in each view. Held-out mesh, corners and board estimates share image/stereo geometry. No operational parameters changed.',
        grid_protocol='Metric in-plane anchors: intersect the fitted white stripe line with an observed adjacent clean-corner segment in undistorted coordinates, inside both line spans. Its point on a row or column must have one known board coordinate. Stereo corner triangulation plus metric rigid grid registration defines that coordinate frame. Grid fits weight each available branch mean squared in-plane scalar error equally with its board height block. These interpolated intersections share optical observations; per-station sample counts recorded.',
        grid_fit_counts=[dict(station=s,camera=j,branch=LABELS[k],n=len(data[s,0][j]['anchors'][k])) for s in FIT for j in range(2) for k in range(2)],
        planes={name:[dict(camera=j,branch=LABELS[k],coefficients=p.tolist()) for (j,k),p in params.items()] for name,params in methods.items()})
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(out)


if __name__=='__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
