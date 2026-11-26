"""Read-only optical envelope and load estimate; no device APIs or motion commands.

Dimensions not measured on site are explicit assumptions. Projection feasibility
does not establish focus, collision clearance, calibration conditioning or load
capacity. Active calibration is read and hash-checked, never modified.
"""
import hashlib
import json
from pathlib import Path
from itertools import product
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scanner_app.core import ROOT, run_id


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths={
        'intrinsics':ROOT/'results/calibration/20261114_171540_4bca8bcc_current_intrinsics_final/20261114_171552_cd47c893/intrinsics.json',
        'laser_report':ROOT/'results/calibration/20261114_173326_15d65164_laser_solve/report.json',
        'axis':ROOT/'results/calibration/20261114_174143_46480153_observed_axis_solve/axis.json'}
    hashes={k:dict(path=str(p),sha256=digest(p)) for k,p in paths.items()}
    data={k:json.loads(p.read_text(encoding='utf-8')) for k,p in paths.items()}
    K=np.array(data['intrinsics']['camera_matrix']);D=np.array(data['intrinsics']['distortion'])
    width,height=data['intrinsics']['image_size'];axis=np.array(data['axis']['axis_camera']);axis/=np.linalg.norm(axis)
    origin=np.array(data['axis']['point_camera_mm'])
    planes=np.array([f['board_plane_camera'] for f in data['laser_report']['stripe_checks']])
    # Local slide direction lies in turntable plane, pointing approximately along camera Z.
    local_x=np.array([1.,0,0]);local_x-=axis*(local_x@axis);local_x/=np.linalg.norm(local_x)
    local_z=np.cross(local_x,axis)
    # Set board center at Y=0 and Z=410mm by a fixed initial bracket height and slide datum.
    nominal_z=410.
    axial,lateral,radial=np.linalg.solve(np.array([axis,local_x,local_z]).T,np.array([0.,0.,nominal_z])-origin)
    yaw_center=origin+axial*axis
    board_y=np.array([0.,1,0]);board_y-=local_x*(board_y@local_x);board_y/=np.linalg.norm(board_y)
    board_normal=np.cross(local_x,board_y);basis=np.array([local_x,board_y,board_normal]).T
    xx,yy=np.meshgrid(np.arange(11)*10.-50,np.arange(8)*10.-35)
    corners=np.c_[xx.ravel(),yy.ravel(),np.zeros(88)]
    outer=np.array([[-90,-70,0],[90,-70,0],[90,70,0],[-90,70,0]],float)
    rows=[];pixels=[];large_rows=[];large_pixels=[]
    for slide,yaw,pitch in product([-60.,0.,60.],[-30.,-15.,0.,15.,30.],[-25.,0.,25.]):
        Ry=cv2.Rodrigues(axis*np.deg2rad(yaw))[0]
        Rp=cv2.Rodrigues(local_x*np.deg2rad(pitch))[0]
        center=yaw_center+Ry@(local_x*lateral+local_z*(radial+slide))
        R=Ry@Rp@basis
        xyz=corners@R.T+center;body=outer@R.T+center
        uv=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        body_uv=cv2.projectPoints(body,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        inside=np.all((uv>40)&(uv<[width-40,height-40])) and np.min(xyz[:,2])>0
        pixels.append(uv)
        rows.append(dict(slide_mm=slide,yaw_deg=yaw,pitch_deg=pitch,board_center_camera_mm=center.tolist(),
                         corner_z_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())],
                         all_inner_corners_in_40px_margin=bool(inside),
                         assumed_180x140_body_in_image=bool(np.all((body_uv>0)&(body_uv<[width,height]))),
                         pixel_bbox=[*uv.min(0).tolist(),*uv.max(0).tolist()]))
        # Optional 20mm-pitch board, same 11x8 corner count, assumed 240x180 pattern.
        large=corners*2@R.T+center
        large_uv=cv2.projectPoints(large,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        big_outer=np.array([[-120,-90,0],[120,-90,0],[120,90,0],[-120,90,0]],float)@R.T+center
        big_outer_uv=cv2.projectPoints(big_outer,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        visible=bool(np.all((large_uv>40)&(large_uv<[width-40,height-40])) and np.all((big_outer_uv>20)&(big_outer_uv<[width-20,height-20])))
        large_rows.append(dict(slide_mm=slide,yaw_deg=yaw,pitch_deg=pitch,pattern_and_corners_visible=visible))
        large_pixels.append(large_uv)
    out=ROOT/'results/design'/(run_id()+'_calibration_positioner');out.mkdir(parents=True)
    uv=np.concatenate([p for p,r in zip(pixels,rows) if r['all_inner_corners_in_40px_margin']])
    grid=np.zeros((3,3),int)
    for x,y in uv:
        grid[min(2,int(y/height*3)),min(2,int(x/width*3))]+=1
    large_uv=np.concatenate([p for p,r in zip(large_pixels,large_rows) if r['pattern_and_corners_visible']])
    big_grid=np.zeros((3,3),int)
    for x,y in large_uv:big_grid[min(2,int(y/height*3)),min(2,int(x/width*3))]+=1
    fov=[dict(z_mm=z,width_mm=float(width*z/K[0,0]),height_mm=float(height*z/K[1,1]),
              mm_per_pixel_near_principal_point=float(z/((K[0,0]+K[1,1])/2))) for z in [350.,400.,410.,470.]]
    report=dict(status='design_only_not_purchase_release_or_motion_authorization',input_hashes=hashes,
        facts=dict(image_size=[width,height],fx_px=float(K[0,0]),fy_px=float(K[1,1]),inner_corner_span_mm=[100,70],
                   historical_board_plane_optical_axis_intercepts_mm=[float(np.min(-planes[:,3]/planes[:,2])),float(np.max(-planes[:,3]/planes[:,2]))],
                   intercept_warning='Plane intersection with camera Z axis, not board-center measurement or certified working volume.',
                   camera_axis_to_turntable_axis_complement_deg=float(np.rad2deg(np.arcsin(abs(axis[2]))))),
        assumptions=dict(board_and_holder_mass_kg=1.,pitch_center_of_mass_offset_m=.05,body_envelope_mm=[180,140],
                         linear_moving_load_kg=4.,linear_load_lever_m=.08,nominal_board_center_z_mm=410.,
                         turntable_payload_and_table_diameter='unknown; user cannot supply yet',
                         fixed_bracket_lateral_offset_mm=float(lateral),
                         neutral_board_orientation='approximately image-parallel using fixed bracket; pitch axis through board center',
                         stack='fixed existing yaw turntable -> radial slide -> horizontal-axis pitch stage -> board'),
        recommended_purchase_targets=dict(linear_stroke_mm=150,linear_initial_usable_range_mm=[-60,60],
                  linear_bidirectional_repeatability_mm=.05,linear_command_increment_mm=.01,linear_coarse_position_error_mm=.5,
                  pitch_range_deg=[-30,30],pitch_initial_range_deg=[-20,20],pitch_repeatability_deg=.05,pitch_command_increment_deg=.01,
                  pitch_coarse_position_error_deg=.2,pitch_output_continuous_torque_Nm=2.,
                  linear_centered_load_kg=5.,linear_allowable_overturning_moment_Nm=7.,
                  note='Engineering targets for pose placement, not metrology accuracy. Actual motor limits require separate acceptance.'),
        calculations=dict(pinhole_fov=fov,pitch_gravity_torque_Nm=1.*9.81*.05,pitch_gravity_times_three_Nm=3*1.*9.81*.05,
                          linear_overturning_moment_Nm=4.*9.81*.08,linear_moment_times_two_Nm=2*4.*9.81*.08,
                          transverse_displacement_for_0p1px_at_400mm=400/K[0,0]*.1,
                          angular_drift_at_75mm_for_0p1px_deg=float(np.rad2deg((400/K[0,0]*.1)/75)),
                          all_pose_center_z_mm=[min(r['board_center_camera_mm'][2] for r in rows),max(r['board_center_camera_mm'][2] for r in rows)],
                          all_pose_corner_z_mm=[min(r['corner_z_mm'][0] for r in rows),max(r['corner_z_mm'][1] for r in rows)]),
        projection=dict(candidate_poses=len(rows),inner_corner_visible_poses=sum(r['all_inner_corners_in_40px_margin'] for r in rows),
                        corner_pixel_bbox=[*uv.min(0).tolist(),*uv.max(0).tolist()],corner_counts_3x3=grid.tolist(),
                        note='Geometric projection under assumed mounting; not observed coverage, optical focus, laser intersection coverage or calibration information gain.'),
        optional_large_board_projection=dict(square_mm=20,inner_corner_span_mm=[200,140],pattern_size_mm=[240,180],
                        candidate_poses=len(large_rows),pattern_and_corner_visible_poses=sum(r['pattern_and_corners_visible'] for r in large_rows),
                        visible_corner_counts_3x3=big_grid.tolist(),poses=large_rows,
                        note='Different physical board needed; do not rescale current 10mm board configuration. Optical projection alone does not prove focus or conditioning.'),
        poses=rows,hardware_access=False,active_parameters_changed=False)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'source_design_calibration_positioner.py').write_bytes(Path(__file__).read_bytes())
    fig,axs=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
    for p,r in zip(pixels,rows):
        axs[0].scatter(p[:,0],p[:,1],s=1,c={-60.:'#2979b8',0.:'#f09835',60.:'#47a270'}[r['slide_mm']],alpha=.25)
    for x in [width/3,2*width/3]:axs[0].axvline(x,color='gray',ls='--',lw=.6)
    for y in [height/3,2*height/3]:axs[0].axhline(y,color='gray',ls='--',lw=.6)
    axs[0].set(xlim=(0,width),ylim=(height,0),xlabel='Image x (px)',ylabel='Image y (px)',title='Assumed 45 poses: corner coverage remains central')
    axs[0].set_aspect('equal')
    axs[1].scatter(large_uv[:,0],large_uv[:,1],s=1,c='#2979b8',alpha=.25)
    for x in [width/3,2*width/3]:axs[1].axvline(x,color='gray',ls='--',lw=.6)
    for y in [height/3,2*height/3]:axs[1].axhline(y,color='gray',ls='--',lw=.6)
    axs[1].set(xlim=(0,width),ylim=(height,0),xlabel='Image x (px)',ylabel='Image y (px)',title=f'Optional larger board: {sum(r["pattern_and_corners_visible"] for r in large_rows)} / 45 poses visible')
    axs[1].set_aspect('equal')
    for z,color in [(350,'#2979b8'),(400,'#f09835'),(470,'#47a270')]:
        w,h=width*z/K[0,0],height*z/K[1,1]
        axs[2].add_patch(plt.Rectangle((-w/2,-h/2),w,h,fill=False,color=color,label=f'FOV at Z={z} mm'))
    axs[2].add_patch(plt.Rectangle((-50,-35),100,70,fill=False,color='black',lw=2,label='Current inner-corner span'))
    axs[2].add_patch(plt.Rectangle((-100,-70),200,140,fill=False,color='#965dba',lw=2,label='Larger inner-corner span'))
    axs[2].set(xlim=(-180,180),ylim=(-150,150),xlabel='Width (mm)',ylabel='Height (mm)',title='Pinhole FOV estimate; distortion not included here')
    axs[2].legend(fontsize=8);axs[2].set_aspect('equal');axs[2].grid(alpha=.2)
    fig.suptitle('Design envelope only: existing camera + turntable, proposed pitch and slide\nNo collision, stiffness, focus or hardware acceptance implied')
    fig.savefig(out/'coverage_and_fov.png',dpi=150);plt.close(fig)
    for k,p in paths.items():assert digest(p)==hashes[k]['sha256']
    assert len(rows)==45 and np.all(np.isfinite(uv))
    print(out,flush=True);print(json.dumps({k:report[k] for k in ['facts','calculations','projection']}),flush=True)
    print('larger_board_visible',report['optional_large_board_projection']['pattern_and_corner_visible_poses'],big_grid.tolist(),flush=True)


if __name__=='__main__':main()
