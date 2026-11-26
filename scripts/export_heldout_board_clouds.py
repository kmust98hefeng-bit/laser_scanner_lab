"""Export measured stereo and laser points without projecting them onto the reference checkerboard."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_laser_stereo_board import match_stripe, stereo_board_mesh, triangulate
from compare_stereo_joint_planes import BASE, load_images
from compare_subpixel_checker_planes import TEST
from diagnose_stereo_stripe_stations import CAL, LABELS, ROOT, STEREO, digest, intersect, rays, read, rms
from scanner_app.core import run_id


COMPARISON = CAL/'20261125_122504_05eb0db1_stereo_metric_constraints/comparison.json'
LAYERS = ('primary','secondary','stereo')
COLORS = [(213,90,48),(2,132,132),(104,83,170),(157,164,167)]
NAMES = ['主机光面','副机光面','纯双目']


def ply(path, xyz, sources, branches, height, faces=()):
    rgb = np.asarray(COLORS)[sources]
    with path.open('w',encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\ncomment Primary camera coordinates, mm. source 0 primary 1 secondary 2 stereo 3 board. branch 0 positive 1 negative 2 board.\n')
        f.write(f'element vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar source\nproperty uchar branch\nproperty double board_height_mm\n')
        if len(faces):
            f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\n')
        f.write('end_header\n')
        np.savetxt(f,np.c_[xyz,rgb,sources,branches,height],fmt=['%.9f']*3+['%d']*5+['%.9f'])
        for a,b,c in faces:
            f.write(f'3 {a} {b} {c}\n')
    lines = path.read_text(encoding='ascii').splitlines()
    start = lines.index('end_header')+1
    assert len(lines)==start+len(xyz)+len(faces)
    np.testing.assert_allclose(np.loadtxt(lines[start:start+len(xyz)])[:,:3],xyz,atol=1e-8,rtol=0)


def plot_station(out,vertices,faces,coords,profiles):
    font = font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10})
    fig = plt.figure(figsize=(11.4,5.4),layout='constrained')
    gs = fig.add_gridspec(2,2,width_ratios=[1.05,1.3],wspace=.18)
    ax = fig.add_subplot(gs[:,0],projection='3d')
    ax.plot_trisurf(*vertices.T,triangles=faces,color='#d2d7db',alpha=.18,edgecolor='#a8afb2',linewidth=.35,shade=False)
    for j,xyz in enumerate(coords):
        ax.scatter(*xyz.T,s=4,c=[np.array(COLORS[j])/255],depthshade=False)
    ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='原问题站 · 三维点与双目棋盘网格')
    ax.set_box_aspect(np.maximum(np.ptp(vertices,axis=0),1))
    ax.view_init(35,-70)
    limit = max(.1, np.ceil(max(np.max(np.abs(h)) for _,_,_,h in profiles)*10)/10)
    for k in range(2):
        b = fig.add_subplot(gs[k,1])
        b.axhline(0,color='#303638',lw=1)
        for label,j,u,h in profiles:
            if label==k:
                b.scatter(u,h,s=7,color=np.array(COLORS[j])/255,label=NAMES[j],linewidths=0,alpha=.85)
        b.set(ylabel='离板高度 (mm)',title=['正斜光纹','负斜光纹'][k],ylim=(-limit*1.06,limit*1.06))
        if k==1:
            b.set_xlabel('对应点在主相机原图的横坐标 (px)')
        else:
            b.legend(ncol=3,loc='lower right',frameon=False)
        b.grid(alpha=.17)
        b.spines[['right','top']].set_visible(False)
    fig.savefig(out/'cloud_preview.png',dpi=155)
    plt.close(fig)


def main():
    comparison = read(COMPARISON)
    assert digest(BASE)==comparison['base_sha256'] and digest(STEREO)==comparison['stereo_sha256']
    st = read(STEREO)
    R,t = np.array(st['R']),np.array(st['t_mm'])
    tx,ty,tz = t
    E = np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    models = []
    for path in st['intrinsics_files']:
        m = read(path)
        models.append((np.array(m['camera_matrix']),np.array(m['distortion'])))
    base = read(BASE)
    base['frames'] = [f for f in base['frames'] if f['station'] in TEST and f['repeat']==0]
    data = load_images(base,models)
    expected = pd.read_csv(COMPARISON.with_name('board_coordinates.csv'))
    rows = []
    out = ROOT/'results/reconstruction'/(run_id()+'_heldout_board_clouds')
    out.mkdir()
    for station in TEST:
        directory = out/station
        directory.mkdir()
        pair = data[station,0]
        _,v,center,basis,mesh = stereo_board_mesh([pair[j]['grid'].reshape(8,11,2) for j in range(2)],
                [pair[j]['keep'].reshape(8,11) for j in range(2)],models,R,t)
        n = np.cross(*basis)
        if n[2]<0:
            n = -n
        def height(xyz):
            return (xyz-center)@n
        def save(name, xyz, source, branch, faces=()):
            ply(directory/(name+'.ply'),xyz,np.broadcast_to(source,len(xyz)),branch,height(xyz),faces)
        save('board_mesh',v,3,np.full(len(v),2),mesh.simplices)
        matches = []
        for k in range(2):
            src,dst = pair[0]['whites'][k],pair[1]['whites'][k]
            ids,xy = match_stripe(src,dst,*models,E)
            a,b = rays(src[ids],models[0]),np.c_[xy,np.ones(len(xy))]
            stereo = triangulate(a[:,:2],xy,R,t)
            assert np.all(stereo[:,2]>0) and np.all((stereo@R.T+t)[:,2]>0)
            matches.append((src[ids,0],a,b,stereo))
        for method in ('previous','shared_board','shared_board_matches_cross'):
            planes = {(p['camera'],LABELS.index(p['branch'])):np.array(p['coefficients']) for p in comparison['planes'][method]}
            clouds = [[],[],[]]
            branches,profiles = [],[]
            for k,(u,a,b,stereo) in enumerate(matches):
                ex = expected[(expected.station==station)&(expected.repeat==0)&(expected.camera==0)&
                              (expected.branch==LABELS[k])&(expected.method==method)].iloc[0]
                assert len(a)==ex.matches
                branches.extend([k]*len(a))
                for j,xyz in enumerate([intersect(a,planes[0,k]),(intersect(b,planes[1,k])-t)@R,stereo]):
                    h = height(xyz)
                    key = ['matched_camera_laser_height_mm','matched_other_laser_height_mm','matched_pure_stereo_height_mm'][j]
                    np.testing.assert_allclose(rms(h),ex[key],atol=1e-8)
                    clouds[j].append(xyz)
                    profiles.append((k,j,u,h))
                    rows.append(dict(station=station,method=method,source=LAYERS[j],branch=LABELS[k],points=len(u),
                            mean_signed_mm=h.mean(),rms_mm=rms(h),p95_abs_mm=np.percentile(abs(h),95)))
            coords = [np.vstack(parts) for parts in clouds]
            for j,xyz in enumerate(coords):
                if j!=2 or method=='previous':
                    save(('' if j==2 else method+'_')+LAYERS[j],xyz,j,branches)
            if method=='previous':
                for j in range(2):
                    all_xyz,labels = [],[]
                    for k,e in enumerate(pair[j]['entries']):
                        pixels = e['new'][e['new_ok']]
                        xyz = intersect(rays(pixels,models[j]),planes[j,k])
                        all_xyz.append((xyz-t)@R if j else xyz)
                        labels.extend([k]*len(xyz))
                    save('full_'+LAYERS[j],np.vstack(all_xyz),j,labels)
                save('overlay',np.vstack([*coords,v]),np.repeat(range(4),[*(len(x) for x in coords),len(v)]),
                     np.r_[np.tile(branches,3),np.full(len(v),2)])
                if station=='171337_station_01':
                    plot_station(out,v,mesh.simplices,coords,profiles)
    pd.DataFrame(rows).to_csv(out/'measurements.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(units='mm',coordinates='OpenCV primary camera frame, no ICP, no flattening. Height normal points toward increasing primary camera Z.',
        sources=base['frames'],comparison=str(COMPARISON),comparison_sha256=digest(COMPARISON),
        layers='Each station is a distinct pose. overlay = baseline primary (orange), secondary (teal), stereo (purple) at identical white-stripe correspondences plus measured corners (gray). board_mesh triangles only connect measured corners. full_primary/secondary include all accepted stripe centers regardless of color or stereo match. Other files per method on the identical matched support.'),indent=2),encoding='utf-8')
    files = sorted([p for p in out.rglob('*') if p.is_file()])
    with ZipFile(out/'heldout_clouds.zip','w',ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.relative_to(out))
    with ZipFile(out/'heldout_clouds.zip') as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
    print(out)


if __name__=='__main__':
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1):
        main()
