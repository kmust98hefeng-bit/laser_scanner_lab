"""Refit four native camera light planes on the original training split and replay held-out stereo meshes."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import project, stereo_board_mesh, surface_distances, und
from diagnose_stereo_stripe_stations import CAL, FOLDERS, LABELS, STEREO, digest, intersect, rays, read, rms
from scanner_app.core import ROOT, run_id
from scanner_app.laser_calibration import _fit_plane
from solve_turntable_calibration import laser_free_corners, stereo_board_stripes


PRIOR = ROOT / 'results/reconstruction/20261125_115837_94f183fd_stripe_station_diagnosis'
FIT = ('163519_station_00', '163519_station_01', '170151_station_00')
TEST = ('170502_station_01', '170502_station_02', '171337_station_01', '171337_station_02')
REGIONS = ('all', 'white', 'black')
X = np.arange(-12., 12.1, .5)
MU = np.arange(-7., 7.01, .125)
WIDTH = np.array([1., 1.5, 2., 2.5, 3., 4., 5., 6.])


def remove_background(a):
    return a - a.mean(axis=-1, keepdims=True) - ((a @ X) / (X @ X))[..., None] * X


def templates():
    profiles = np.exp(-.5 * ((X - MU[:, None]) / WIDTH[:, None, None]) ** 2)
    zeroed = remove_background(profiles.reshape(-1, len(X)))
    norms = np.linalg.norm(zeroed, axis=1)
    return (zeroed / norms[:, None]).T.copy(), norms


TEMPLATES, NORMS = templates()


def classify(im, corners, keep, model, centers, normal, tangent):
    grid = np.mgrid[:11, :8].T.reshape(-1, 2).astype(float)
    mapping, _ = cv2.findHomography(und(corners[keep], model), grid[keep], 0)
    cells = np.mgrid[:10, :7].T.reshape(-1, 2)
    uv = cv2.perspectiveTransform((cells + .5)[:, None], np.linalg.inv(mapping))[:, 0]
    xy = np.rint(project(np.c_[uv, np.ones(len(uv))], model)).astype(int)
    levels = np.array([np.median(im[y-4:y+5, x-4:x+5]) for x, y in xy])
    parity = cells.sum(axis=1) % 2
    med = [np.median(levels[parity == p]) for p in (0, 1)]
    if abs(med[0] - med[1]) < 10:
        raise ValueError('Ambiguous checkerboard polarity')
    def cell(offset):
        return np.floor(cv2.perspectiveTransform(und(centers + offset, model)[:, None], mapping)[:, 0]).astype(int)
    base = cell(0.)
    inside = ((base >= 0) & (base < [10, 7])).all(1)
    for sign in (-1, 1):
        for end in (-1, 1):
            inside &= (cell(sign * 13 * normal + end * 2 * tangent) == base).all(1)
    white = base.sum(1) % 2 == np.argmax(med)
    return np.where(inside, np.where(white, 'white', 'black'), 'edge'), base


def extract(im, corners, keep, model, old, diag):
    center = diag['proposal_centers']
    n = diag['profile_normal']
    tangent = np.array([n[1], -n[0]])
    idx = diag['section_ids']
    region, cell = classify(im, corners, keep, model, center, n, tangent)
    uv = center[:, None, :] + X[None, :, None] * n
    samples = []
    for step in (-1.5, 0., 1.5):
        loc = (uv + step * tangent).astype(np.float32)
        samples.append(cv2.remap(im.astype(np.float32), loc[:, :, 0], loc[:, :, 1], cv2.INTER_LINEAR))
    values = np.median(samples, axis=0)
    y = remove_background(values)
    score = y @ TEMPLATES
    best = np.argmax(score, axis=1)
    peak = score[np.arange(len(y)), best]
    amp = peak / NORMS[best]
    strength = np.maximum(peak, 0) ** 2 / np.maximum((y*y).sum(1), 1e-8)
    delta = MU[best % len(MU)].copy()
    # Local precision proxy for comparing data from the same camera. It excludes
    # systematic shifts, calibration uncertainty and correlations from resampling.
    width = WIDTH[best // len(MU)]
    centered = X[None,:] - delta[:,None]
    slope = amp[:,None] * np.exp(-.5*(centered/width[:,None])**2) * centered/width[:,None]**2
    noise_var = np.maximum(1., ((y*y).sum(1)-peak**2)/(len(X)-4))
    center_var = np.maximum(.125**2,noise_var/np.maximum((remove_background(slope)**2).sum(1),1.e-8))
    good = (amp >= 5) & (strength >= .65) & (np.abs(delta) < MU[-1]) & (values.max(1) < 254)
    # Filter only consecutive accepted sections in the same square. Median suppresses
    # isolated centre jumps and preserves a locally monotone displacement.
    ids = np.flatnonzero(good)
    if len(ids):
        breaks = (np.diff(idx[ids]) != 1) | (np.diff(cell[ids], axis=0) != 0).any(1)
        for group in np.split(ids, np.flatnonzero(breaks) + 1):
            if len(group) >= 5:
                delta[group] = median_filter(delta[group], 5, mode='nearest')
    new = center + delta[:, None] * n
    old_ok = diag['selected_in_proposals']
    base = np.full_like(center, np.nan)
    base[old_ok] = old
    return dict(region=region, cell=cell, old=base, new=new, old_ok=old_ok, new_ok=good,
                amplitude=amp, explained=strength, raw_range=np.ptp(values, axis=1), center_var=center_var,
                ids=idx, normal=n, center=center)


def score_dist(entry, plane, method, cam, models, reference, R, t):
    mask = entry[method + '_ok']
    out = np.full(len(mask), np.nan)
    if mask.any():
        xyz = intersect(rays(entry[method][mask], models[cam]), plane)
        if cam:
            xyz = (xyz - t) @ R
        _, board, center, basis, mesh = reference
        inside, err = surface_distances(xyz, board, mesh, center, basis)
        out[np.flatnonzero(mask)[inside]] = err
    return out


def main():
    prior = read(PRIOR / 'manifest.json')
    assert digest(STEREO) == prior['stereo_sha256']
    st = read(STEREO)
    R, t = np.array(st['R']), np.array(st['t_mm'])
    models, original, poses = [], {}, {}
    for j, folder in enumerate(FOLDERS):
        intr = read(st['intrinsics_files'][j])
        models.append((np.array(intr['camera_matrix']), np.array(intr['distortion'])))
        for label in LABELS:
            path = CAL / folder / f'laser_plane_{label}.json'
            assert digest(path) == next(s['sha256'] for s in prior['plane_sources'] if Path(s['path']) == path)
            plane = read(path)
            assert digest(st['intrinsics_files'][j]) == plane['inputs']['intrinsics']['sha256']
            original[j, label] = np.array(plane['laser_plane']['coefficients'])
        for row in read(CAL / folder / 'report.json')['stripe_checks']:
            if row['role'] == 'fit':
                poses[row['image_sha256']] = np.array(row['board_plane_camera'])
    frames = {}
    for source in prior['sources']:
        assert digest(source['path']) == source['sha256']
        for group in read(source['path']).get('groups', {}).values():
            for frame in group:
                frames[frame['image_sha256']] = frame
    df = pd.read_csv(PRIOR / 'measurements.csv')
    data, refs, provenance = {}, {}, []
    candidates, training, estimates, metrics, jumps, signals = [], {}, {}, [], [], []
    out = CAL / (run_id() + '_subpixel_checker_planes')
    out.mkdir()
    print(out, flush=True)
    for station in FIT + TEST:
        for rep in (range(1) if station in FIT else range(3)):
            grids, masks = [], []
            for j, model in enumerate(models):
                rows = df[(df.station == station) & (df.repeat == rep) & (df.camera == j)]
                row = rows.iloc[0]
                f = frames[row.image_sha256]
                assert digest(row.image) == row.image_sha256
                assert (row.image_sha256 in poses) == (station in FIT)
                im = cv2.imread(row.image, cv2.IMREAD_GRAYSCALE)
                corners = np.array(f['corners_px'])
                diag = {}
                stripes = stereo_board_stripes(im, corners, diagnostics=diag)
                keep = laser_free_corners(corners, stripes, 26)
                grids.append(corners.reshape(8, 11, 2))
                masks.append(keep.reshape(8, 11))
                provenance.append(dict(station=station, repeat=rep, camera=j, role='fit' if station in FIT else 'holdout',
                                       path=row.image, sha256=row.image_sha256))
                for label in LABELS:
                    entry = extract(im, corners, keep, model, stripes[label], diag[label])
                    data[station, rep, j, label] = entry
                    if station in FIT:
                        for region in ('white', 'black', 'edge'):
                            area = entry['region'] == region
                            if area.any():
                                signals.append(dict(station=station, camera=j, branch=label, region=region,
                                    proposals=int(area.sum()), accepted=int(entry['new_ok'][area].sum()),
                                    range_median_dn=float(np.median(entry['raw_range'][area])),
                                    range_p90_dn=float(np.percentile(entry['raw_range'][area],90)),
                                    amplitude_median_dn=float(np.median(entry['amplitude'][area])),
                                    explained_median=float(np.median(entry['explained'][area]))))
                        for method in ('old', 'new'):
                            for region in REGIONS:
                                use = entry[method+'_ok'].copy()
                                if region != 'all':
                                    use &= entry['region'] == region
                                pixels = entry[method][use]
                                span = np.linalg.norm(np.ptp(pixels, axis=0)) if len(pixels) else 0
                                candidates.append(dict(station=station, camera=j, branch=label, method=method, region=region,
                                    proposals=int((entry['region']==region).sum()) if region!='all' else len(use),
                                    points=len(pixels), cells=len(np.unique(entry['cell'][use], axis=0)), span_px=span))
                                if len(pixels) >= 30 and span >= 80:
                                    xyz = intersect(rays(pixels, model), poses[row.image_sha256])
                                    training.setdefault((j, label, method, region), []).append(xyz)
            if station in TEST:
                refs[station, rep] = stereo_board_mesh(grids, masks, models, R, t)
        print('extracted', station, flush=True)
    for key, chunks in training.items():
        if len(chunks) == len(FIT):
            plane, spread = _fit_plane(chunks, 10)
            j, label, method, region = key
            if (method, region) == ('old', 'all'):
                np.testing.assert_allclose(plane, original[j, label], atol=2e-6, rtol=0)
            estimates[key] = dict(coefficients=plane.tolist(), transverse_rms_mm=spread,
                                  fit_points=[len(chunk) for chunk in chunks])
    for (station, rep), ref in refs.items():
        for j in range(2):
            for label in LABELS:
                e = data[station, rep, j, label]
                old = score_dist(e, original[j,label], 'old', j, models, ref, R, t)
                prev = df[(df.station==station)&(df.repeat==rep)&(df.camera==j)&(df.branch==LABELS.index(label))].iloc[0]
                np.testing.assert_allclose(rms(old[np.isfinite(old)]), prev.mesh_rms_mm, atol=1e-7)
                comparisons = {}
                for (cam, branch, method, region), est in estimates.items():
                    if (cam,branch) == (j,label):
                        comparisons[method,region] = score_dist(e, np.array(est['coefficients']), method, j, models, ref, R,t)
                comparisons['new','frozen'] = score_dist(e, original[j,label], 'new', j, models, ref, R,t)
                common = np.logical_and.reduce([np.isfinite(v) for v in comparisons.values()])
                for (method, train_region), vals in comparisons.items():
                    for support, pool in [('own',np.isfinite(vals)), ('paired',common)]:
                        for target in (*REGIONS, 'edge'):
                            use = pool if target=='all' else pool & (e['region']==target)
                            err = vals[use]
                            metrics.append(dict(station=station, repeat=rep, camera=j, branch=label, center=method,
                                plane_fit_region=train_region, support=support, eval_region=target, n=len(err),
                                rms_mm=rms(err) if len(err) else None, p95_mm=np.percentile(err,95) if len(err) else None))
                for target in REGIONS:
                    sel = common if target=='all' else common & (e['region']==target)
                    pairs = sel[1:] & sel[:-1] & (np.diff(e['ids'])==1)
                    for method in ('old','new'):
                        offsets = (e[method]-e['center']) @ e['normal']
                        steps = abs(np.diff(offsets)[pairs])
                        jumps.append(dict(station=station, repeat=rep, camera=j, branch=label, region=target,
                                          center=method, pairs=len(steps), rms_step_px=rms(steps) if len(steps) else None))
    pd.DataFrame(candidates).to_csv(out/'training_support.csv',index=False)
    pd.DataFrame(signals).to_csv(out/'profile_signal.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'heldout_metrics.csv',index=False)
    pd.DataFrame(jumps).to_csv(out/'center_steps.csv',index=False)
    report=dict(coordinate_frame='OpenCV native camera frame; n dot X + d = 0; X and d in mm',
        camera_serials=st['serials'], fit=FIT, heldout=TEST, frames=provenance, prior=str(PRIOR),
        prior_manifest_sha256=digest(PRIOR/'manifest.json'), stereo=str(STEREO), stereo_sha256=digest(STEREO),
        protocol='First exposure per fit station, archived board poses. Four fixed held-out stations with three repeats; repeat 0 primary. Triangle distance on the frozen stereo corner mesh. Paired means identical proposal sections in every evaluated model hull, both estimators valid. Own has independent visibility. Regions classified at proposal, entire +/-13 px normal and +/-2 px tangential footprint in one square. Median of three normal profiles; linear-background Gaussian at 0.125 px centre spacing, widths 1..6 px; amplitude >=5 DN, explained detrended energy >=0.65, fitted centre interior, raw interpolated max <254. Five-section median within each uninterrupted accepted same-cell run. Fit requires three original groups, each >=30 samples spanning >=80 px, and original plane spread criterion. No holdout-based exclusions.',
        planes=[dict(camera=j,branch=b,center=m,fit_region=g,**v) for (j,b,m,g),v in estimates.items()])
    (out/'planes.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    plot_comparison(out, data[FIT[0], 0, 0, LABELS[0]], pd.DataFrame(metrics))
    print('completed', out, flush=True)


def plot_comparison(out, first, measurements):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update({'font.family':font.get_name(), 'axes.unicode_minus':False})
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4), layout='constrained')
    ax, bx = axes
    white = first['region'] == 'white'
    cells, counts = np.unique(first['cell'][white], axis=0, return_counts=True)
    use = white & (first['cell'] == cells[counts.argmax()]).all(1)
    for method, name, color in [('old','原取心','#9a6442'),('new','亚像素取心','#007871')]:
        selected = use & first[method+'_ok']
        axis = (first['ids'] - min(first['ids'][use])) * 1.5
        offset = (first[method] - first['center']) @ first['normal']
        ax.plot(axis[use], np.where(selected, offset, np.nan)[use], '.-', ms=3, lw=1, color=color, label=name)
    ax.set(xlabel='沿光纹距离 (px)', ylabel='相对初始直线的法向中心位置 (px)', title='首个拟合站 · 最长白格内部片段')
    d = measurements[(measurements.camera==0) & (measurements.branch==LABELS[0]) &
                     (measurements.repeat==0) & (measurements.support=='paired') & (measurements.eval_region=='white')]
    for method, region, name, color in [('old','all','原取心＋原光面','#9a6442'),
                                         ('old','white','原取心＋白格重标','#907baa'),
                                         ('new','white','亚像素取心＋白格重标','#007871')]:
        series = d[(d.center==method) & (d.plane_fit_region==region)].set_index('station').loc[list(TEST)]
        bx.plot(range(4),series.rms_mm,'o-',label=name,color=color,ms=5)
    bx.set_xticks(range(4), ['170502\n站 01','170502\n站 02','171337\n站 01','171337\n站 02'])
    bx.set(ylabel='点到双目棋盘网格 RMS (mm)', title='四个留出站 · 相同白格截面', ylim=(0,1.04))
    for a in axes:
        a.grid(alpha=.2)
        a.spines[['top','right']].set_visible(False)
        a.legend(frameon=False,fontsize=9)
    fig.savefig(out/'primary_positive_comparison.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
