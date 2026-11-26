"""Offline second-camera placement using the active geometry and measured scene samples."""
from pathlib import Path
import shutil

import cv2
import numpy as np

from capture_cup_continuous_trial import frozen_inputs
from fit_restricted_joint_planes import GAUGE, LABELS, digest, read, save
from scanner_app.core import ROOT, run_id
from scanner_app.reconstruction import intersect_camera_rays


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def degrees_asin(a):
    return np.rad2deg(np.arcsin(np.clip(np.abs(a), 0, 1)))


def view(center, aim):
    forward = unit(aim-center)
    right = unit(np.cross([0., 1., 0.], forward))
    return np.array([right, np.cross(forward, right), forward])


def image_direction(points, direction):
    return unit(points[:,2,None]*direction[:,:2] - points[:,:2]*direction[:,2,None])


def assess(center, aim, board, tangent, normals, route, scenes, matrix, dist, size, planes):
    rotation = view(center, aim)
    q = (board-center) @ rotation.T
    tri = degrees_asin(np.sum(unit(board-center)*normals, axis=1))
    stereo = np.rad2deg(np.arccos(np.clip(np.sum(unit(board)*unit(board-center),axis=1),-1,1)))
    angles = []
    for points, along, epi in ((board, tangent, center), (q, tangent@rotation.T, center@rotation.T)):
        a = image_direction(points, along)
        b = image_direction(points, np.broadcast_to(epi, points.shape))
        angles.append(degrees_asin(a[:,0]*b[:,1]-a[:,1]*b[:,0]))
    worst = np.minimum(*angles)
    coverage = {}
    for name, xyz in scenes.items():
        points = (xyz-center) @ rotation.T
        uv = cv2.projectPoints(points, np.zeros(3), np.zeros(3), matrix, dist)[0].reshape(-1,2)
        margins = np.minimum(uv, size-1-uv).min(axis=1)
        coverage[name] = dict(count=len(points), in_view=int(((margins>=0)&(points[:,2]>0)).sum()),
                              min_image_margin_px=float(margins.min()))
    return dict(center_cam1_mm=center.tolist(), rotation_cam1_to_cam2=rotation.tolist(),
                baseline_mm=float(np.linalg.norm(center)), axis_included_angle_deg=float(np.rad2deg(np.arccos(rotation[2,2]))),
                distances_to_planes_mm=np.abs(planes[:,:3]@center+planes[:,3]).tolist(),
                ray_to_sheet_deg_p05=[float(np.percentile(tri[route==j],5)) for j in (0,1)],
                stripe_to_epipolar_deg_p05=[float(np.percentile(worst[route==j],5)) for j in (0,1)],
                stereo_ray_angle_deg_p05_p95=np.percentile(stereo,[5,95]).tolist(), coverage=coverage)


def plot(out, up, right, planes, aim):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x,h=np.meshgrid(np.linspace(-200,200,401),np.linspace(-45,175,221))
    centers=x[:,:,None]*right+h[:,:,None]*up
    rays=unit(aim-centers)
    distances=np.abs(centers@planes[:,:3].T+planes[:,3])
    # Distance to sheet divided by distance to target describes the view angle at a point
    # on the sheet. Use the perpendicular projection of the aim point onto each sheet.
    feet=aim-(planes[:,:3]@aim+planes[:,3])[:,None]*planes[:,:3]
    angles=degrees_asin(distances/np.linalg.norm(feet-centers[:,:,None,:],axis=3))
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    field=ax.contourf(x,h,angles.min(axis=2),levels=np.linspace(0,30,16),cmap='viridis',extend='max')
    for j in (0,1):
        ax.contour(x,h,centers@planes[j,:3]+planes[j,3],levels=[0],colors=['white'],linestyles=['--'])
    ax.plot(0,0,'wo',mec='black'); ax.text(5,4,'Camera 1',color='white')
    ax.plot(0,120,'*',ms=16,color='orange',mec='black'); ax.text(7,123,'Camera 2 start',color='white')
    ax.set(xlabel='Lateral offset (mm), positive toward image right',ylabel='Height above camera 1 (mm)',
           title='Second-camera mount, viewed from behind camera 1',aspect='equal')
    fig.colorbar(field,ax=ax,label='Weaker of two ray-to-sheet angles (degrees)')
    fig.savefig(out/'mount_layout.png',dpi=145)
    plt.close(fig)


def main():
    inputs=frozen_inputs()
    intr=read(inputs['intrinsics']['path'])
    matrix,dist,size=np.array(intr['camera_matrix']),np.array(intr['distortion']),np.array(intr['image_size'])
    laser_path=Path(inputs['laser']['path'])
    laser=read(laser_path)
    planes=np.array([laser['result'][k]['laser_plane']['coefficients'] for k in LABELS])
    planes/=np.linalg.norm(planes[:,:3],axis=1)[:,None]
    board_path=laser_path.with_name('laser_points.npz')
    board_archive=np.load(board_path)
    source_hashes={str(board_path):digest(board_path)}
    board,tangents,route=[],[],[]
    for i,row in enumerate(laser['stripe_checks']):
        for j,label in enumerate(LABELS):
            pts=board_archive[f'frame_{i:02d}_{label}_xyz_mm']
            direction=unit(np.cross(row['board_plane_camera'][:3], planes[j,:3]))
            board.append(pts); tangents.append(np.broadcast_to(direction,pts.shape)); route.extend([j]*len(pts))
    board,tangents,route=np.concatenate(board),np.concatenate(tangents),np.array(route)
    scenes={'checker_stripes':board}
    for name,folder in [('gauge',GAUGE),('cup_5s',ROOT/'results/reconstruction/20261114_192235_2a086df6_cup_5s'),
                        ('cup_10s',ROOT/'results/reconstruction/20261114_192235_04f77d0c_cup_10s')]:
        path=folder/'points.npz'
        source_hashes[str(path)]=digest(path)
        a=np.load(path)
        scenes[name]=np.concatenate([intersect_camera_rays(a['pixels'][a['laser_id']==j],matrix,dist,planes[j]) for j in (0,1)])
        assert len(scenes[name]) == len(a['laser_id'])
    down=unit(np.array(read(inputs['axis']['path'])['axis_camera']))
    if down[1]<0:
        down=-down
    up=-down
    right=unit(np.array([1.,0.,0.])-down*down[0])
    aim=np.array([0.,0.,400.])
    layouts={}
    for lateral,height in [(0,100),(0,120),(0,140),(-20,120),(20,120),(-120,0),(120,0),(-180,0),(180,0),(0,-120)]:
        center=lateral*right+height*up
        layouts[f'x{lateral}_h{height}']=assess(center,aim,board,tangents,planes[route,:3],route,scenes,matrix,dist,size,planes)
    out=ROOT/'results/design'/(run_id()+'_second_camera_layout');out.mkdir(parents=True)
    report=dict(inputs=inputs,sources=source_hashes,aim_cam1_mm=aim.tolist(),rig_up_cam1=up.tolist(),rig_right_cam1=right.tolist(),
                horizontal_sheet_crossings_mm=(-planes[:,3]/(planes[:,:3]@right)).tolist(),
                positive_negative_sheet_coefficients=planes.tolist(),layouts=layouts,
                scene_cam1_z_ranges_mm={k:np.percentile(v[:,2],[0,50,100]).tolist() for k,v in scenes.items()},
                notes=['Right when standing behind camera 1 looking toward object. Up is opposite measured turntable axis, assuming level installation.',
                       'Centers translated in level lateral/vertical directions with zero offset along horizontal viewing direction. C2 aims at (0,0,400) in C1; same intrinsics/distortion assumed.',
                       'Epipolar acute angle is in locally undistorted images, minimum of both camera views per board sample. Optical sheet angles use the modeled sheet normals and measured board samples.',
                       'Coverage of archived illuminated points is projection only. Laser source bodies, illumination cone, occlusion, clearance, focus, specular response and absolute accuracy not observed.'])
    save(out/'report.json',report)
    shutil.copyfile(__file__,out/'source_design_second_camera_layout.py')
    plot(out,up,right,planes,aim)
    assert inputs==frozen_inputs()
    print(out,report['horizontal_sheet_crossings_mm'],report['scene_cam1_z_ranges_mm'])
    for k,v in layouts.items():
        print(k,round(v['axis_included_angle_deg'],2),np.round(v['ray_to_sheet_deg_p05'],1),
              np.round(v['stripe_to_epipolar_deg_p05'],1), min(e['min_image_margin_px'] for e in v['coverage'].values()))


if __name__=='__main__':
    main()
