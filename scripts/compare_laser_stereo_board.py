"""Compare a saved laser-plane cloud with same-pair stereo geometry on a checkerboard."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

from scanner_app.core import ROOT, run_id
from scanner_app.target_views import grid_orientations
from solve_turntable_calibration import detect_stripe_masked_board, laser_free_corners, stereo_board_stripes


def summary(d):
    d = np.asarray(d)
    if not len(d):
        return {'n': 0}
    return dict(n=len(d), rms_mm=float(np.sqrt(np.mean(d*d))), median_mm=float(np.median(d)),
                p95_mm=float(np.percentile(d,95)), max_mm=float(np.max(d)))


def und(uv, model):
    k,d = model
    return cv2.undistortPoints(np.ascontiguousarray(uv).reshape(-1,1,2), k, d).reshape(-1,2)


def triangulate(a,b,R,t):
    h=cv2.triangulatePoints(np.eye(3,4),np.column_stack((R,t)),a.T,b.T)
    xyz=(h[:3]/h[3]).T
    return xyz


def project(xyz,model):
    return cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),*model)[0].reshape(-1,2)


def match_stripe(source, dest, src_model, dst_model, E):
    a=und(source,src_model)
    b=und(dest,dst_model)
    lines=np.column_stack((a,np.ones(len(a))))@E.T
    valid_segment=np.linalg.norm(np.diff(dest,axis=0),axis=1)<2.9
    idx=[];crossings=[]
    for i,line in enumerate(lines):
        residual=b@line[:2]+line[2]
        edges=np.flatnonzero(valid_segment & ((residual[:-1]>0)!=(residual[1:]>0)))
        if len(edges)==1:
            j=edges[0]
            frac=residual[j]/(residual[j]-residual[j+1])
            crossings.append(b[j]+frac*(b[j+1]-b[j]))
            idx.append(i)
    return np.asarray(idx,dtype=int),np.asarray(crossings).reshape(-1,2)


def surface_distances(xyz, vertices, mesh, center, basis):
    # Only score queries inside the observed corner hull. Compare to the nearest
    # point on any triangle, including its edges, with distances in physical mm.
    inside=mesh.find_simplex((xyz-center)@basis.T)>=0
    q=xyz[inside,None,:]
    tri=vertices[mesh.simplices]
    a,b,c=tri.transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    signed=np.sum((q-a)*normal,axis=2)
    foot=q-signed[:,:,None]*normal
    contained=np.ones(signed.shape,bool)
    distance=np.full(signed.shape,np.inf)
    for u,v in ((a,b),(b,c),(c,a)):
        edge=v-u
        contained &= np.sum(np.cross(edge,foot-u)*normal,axis=2)>=-1e-10
        w=np.clip(np.sum((q-u)*edge,axis=2)/np.sum(edge**2,axis=1),0,1)
        distance=np.minimum(distance,np.linalg.norm(q-(u+w[:,:,None]*edge),axis=2))
    distance=np.where(contained,np.abs(signed),distance)
    return inside,distance.min(axis=1)


def stereo_board_mesh(grids,masks,models,R,t):
    a=grids[0].reshape(-1,2)
    variants=[]
    for j,g in enumerate(grid_orientations(grids[1])):
        b=g.reshape(-1,2)
        xyz=triangulate(und(a,models[0]),und(b,models[1]),R,t)
        secondary=xyz@R.T+t
        if (xyz[:,2]<=0).any() or (secondary[:,2]<=0).any():
            continue
        errors=np.stack([np.linalg.norm(project(x,mod)-uv,axis=1)
                         for x,mod,uv in zip((xyz,secondary),models,(a,b))])
        shared=(masks[0]&grid_orientations(masks[1])[j]).ravel()
        rms=float(np.sqrt(np.mean(errors[:,shared]**2)))
        variants.append((rms,xyz[shared]))
    rms,board=min(variants,key=lambda v:v[0])
    center=board.mean(axis=0)
    basis=np.linalg.svd(board-center,full_matrices=False)[2][:2]
    return rms,board,center,basis,Delaunay((board-center)@basis.T)


def main(report_path):
    read=lambda p:json.loads(Path(p).read_bytes())
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    src=read(report_path); ply=report_path.with_name('stereo_board_profile.ply')
    if digest(ply)!=src['ply_sha256'] or digest(src['stereo'])!=src['stereo_sha256']:
        raise ValueError('Calibration or reference cloud hash mismatch')
    text=ply.read_text().splitlines();cloud=np.loadtxt(text[text.index('end_header')+1:])
    assert len(cloud)==src['point_count']
    st=read(src['stereo']); batch=read(src['station_report'])
    assert batch['status']=='station_capture_complete' and batch['stereo_stations']['station_01']['encoder_span_counts']<=8
    R,t=np.array(st['R']),np.array(st['t_mm']);tx,ty,tz=t
    E=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])@R
    models=[]; grids=[]; stripes=[]; masks=[]
    order=('image_slope_positive','image_slope_negative')
    for j,sn in enumerate(st['serials']):
        item=next(row for row in src['sources'] if row['camera']==sn)
        p=Path(item['image']);meta=read(p.with_suffix('.json'))
        assert digest(p)==meta['image_sha256']==item['image_sha256'] and meta['camera']['serial']==sn
        assert meta['laser_state']==batch['laser_state']=='both_on_operator_confirmed'
        intr=read(st['intrinsics_files'][j]);assert intr['serial']==sn
        models.append((np.array(intr['camera_matrix']),np.array(intr['distortion'])))
        im=cv2.imread(str(p),0)
        board=detect_stripe_masked_board(im); assert board['found']
        pts=np.array(board['corners'])
        stripe=stereo_board_stripes(im,pts)
        grids.append(pts.reshape(8,11,2));stripes.append(stripe)
        masks.append(laser_free_corners(pts,stripe,26).reshape(8,11))
    reproj,board,center,basis,mesh=stereo_board_mesh(grids,masks,models,R,t)
    count=len(board)
    groups=[];direct_points=[];plot_data=[]
    for j,sn in enumerate(st['serials']):
        for k,branch in enumerate(order):
            pts=cloud[(cloud[:,3]==j)&(cloud[:,4]==k),:3]
            pix=stripes[j][branch]
            other=stripes[1-j][branch]
            u=project(pts if j==0 else pts@R.T+t,models[j])
            if len(pts)!=len(pix) or np.max(np.linalg.norm(u-pix,axis=1))>.02:
                raise ValueError('Saved cloud does not correspond to the regenerated image stripe')
            idx,v=match_stripe(pix,other,models[j],models[1-j],E if j==0 else E.T)
            rays=und(pix,models[j])[idx]
            xyz=triangulate(rays,v,R,t) if j==0 else triangulate(v,rays,R,t)
            good=(xyz[:,2]>0)&((xyz@R.T+t)[:,2]>0)&np.isfinite(xyz).all(axis=1)
            idx,xyz=idx[good],xyz[good]
            direct_points.append(xyz)
            inside,distance=surface_distances(pts,board,mesh,center,basis)
            _,stereo_to_mesh=surface_distances(xyz,board,mesh,center,basis)
            delta=np.linalg.norm(pts[idx]-xyz,axis=1)
            groups.append(dict(camera=sn,branch=branch,laser_points=len(pts),
                               outside_board_hull=int((~inside).sum()),laser_to_stereo_mesh=summary(distance),
                               laser_vs_stereo_same_ray=summary(delta),stereo_stripe_to_mesh=summary(stereo_to_mesh)))
            plot_data.append(distance)
    out=ROOT/'results/reconstruction'/(run_id()+'_same_pair_stereo_laser');out.mkdir()
    points=np.vstack([board,cloud[:,:3],*direct_points])
    kinds=np.repeat([0,1,2],[len(board),len(cloud),sum(map(len,direct_points))])
    colors=np.array([[88,115,139],[227,118,39],[0,131,144]])[kinds]
    output=out/'comparison.ply'
    with output.open('x',encoding='ascii',newline='\n') as f:
        f.write('ply\nformat ascii 1.0\ncomment units mm; OpenCV primary camera; kind 0 stereo corners, 1 laser-plane, 2 stereo stripe\n')
        f.write(f'element vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar kind\nelement face {len(mesh.simplices)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(f,np.column_stack((points,colors,kinds)),fmt=['%.8f']*3+['%d']*4)
        np.savetxt(f,mesh.simplices,fmt='3 %d %d %d')
    report=dict(source_report=str(report_path.resolve()),source_report_sha256=digest(report_path),
                units='mm',frame='primary OpenCV camera',same_image_sources=src['sources'],
                images_per_camera=1,total_input_laser_points=len(cloud),stereo_corners=count,
                stereo_corner_reprojection_rms_px=reproj,corner_exclusion_px=26,
                triangle_count=len(mesh.simplices),max_secondary_interpolation_gap_px=2.9,
                method='Stereo XYZ uses only K, distortion, R and t. Stereo corners outside both stripe bands form a local triangular mesh. For each camera, intersect each epipolar line with contiguous samples of the same slope stripe in the other image; discard absent or ambiguous crossings. No cloud alignment or plane projection.',
                groups=groups,pooled_mesh=summary(np.concatenate(plot_data)),ply_sha256=digest(output))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return out,board,mesh,cloud,direct_points,plot_data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('laser_cloud_report',type=Path)
    args=parser.parse_args()
    print(main(args.laser_cloud_report)[0])
