"""Summarize frozen multi-station results and localize error by checkerboard cell."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from compare_laser_stereo_board import und,project
from diagnose_stereo_stripe_stations import STEREO,read,rms
from replay_board_white_patches import transform
from solve_turntable_calibration import stereo_board_stripes


def cell_regions(data, corners, im, model):
    grid=np.mgrid[:11,:8].T.reshape(-1,2).astype(float)
    H,_=cv2.findHomography(und(corners,model),grid,0)
    cells=np.mgrid[:10,:7].T.reshape(-1,2)
    centers=transform(cells+.5,np.linalg.inv(H))
    xy=np.rint(project(np.c_[centers,np.ones(len(centers))],model)).astype(int)
    levels=np.array([np.median(im[y-4:y+5,x-4:x+5]) for x,y in xy])
    parity=cells.sum(1)%2
    medians=np.array([np.median(levels[parity==i]) for i in range(2)])
    if abs(np.diff(medians)[0])<10:
        raise ValueError('Unidentified white-square parity')
    bc=transform(und(data['pixels'],model),H)
    frac=bc-np.floor(bc)
    edge=np.minimum(frac,1-frac).min(1)<.15
    white=np.floor(bc).sum(1).astype(int)%2==np.argmax(medians)
    return np.where(edge,'edge',np.where(white,'white','black'))


def main(out):
    d=pd.read_csv(out/'measurements.csv')
    f=d[d.repeat==0].copy()
    prim=f[(f.camera==0)&(f.branch==0)].copy()
    prim['record_id']=np.arange(1,len(prim)+1)
    st=read(STEREO);intr=read(st['intrinsics_files'][0]);model=(np.array(intr['camera_matrix']),np.array(intr['distortion']))
    frames={}
    for source in read(out/'manifest.json')['sources']:
        for batch_group in read(source['path']).get('groups',{}).values():
            for frame in batch_group:
                frames[frame['image_sha256']]=frame
    detail=[];neighbors=[]
    for row in prim.itertuples():
        raw=np.load(out/f'{row.station}_primary_positive.npz')
        im=cv2.imread(row.image,0)
        corners=np.array(frames[row.image_sha256]['corners_px'])
        region=cell_regions(raw,corners,im,model)
        diagnostics={}
        measured=stereo_board_stripes(im,corners,diagnostics=diagnostics)
        name='image_slope_positive'
        np.testing.assert_allclose(measured[name],raw['pixels'],atol=1e-6,rtol=0)
        diag=diagnostics[name]
        adjacent=np.flatnonzero(abs(np.diff(diag['section_coordinate'])-1.5)<.01)
        for i in adjacent:
            neighbors.append(dict(station=row.station,peak_step_px=abs(diag['peak_offset'][i+1]-diag['peak_offset'][i]),
                board_step_mm=abs(raw['signed'][i+1]-raw['signed'][i]),
                centroid_step_px=abs(diag['centroid_offset'][i+1]-diag['centroid_offset'][i])))
        for i,r in enumerate(region):
            detail.append(dict(station=row.station,region=r,center_u=raw['pixels'][i,0],center_v=raw['pixels'][i,1],
                               signed_board_mm=raw['signed'][i],wide_signed_board_mm=raw['refined'][i],
                               wide_center_shift_px=raw['offset'][i],in_hull=bool(raw['inside'][i]),
                               peak_to_centroid_px=float(diag['centroid_offset'][i]-diag['peak_offset'][i])))
    local=pd.DataFrame(detail)
    local.to_csv(out/'primary_positive_samples.csv',index=False)
    pd.DataFrame(neighbors).to_csv(out/'adjacent_profile_steps.csv',index=False)
    prim.to_csv(out/'primary_positive_stations.csv',index=False)
    font=Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False,'font.size':10})
    fig,(ax,b)=plt.subplots(2,1,figsize=(10.6,7.2),gridspec_kw={'height_ratios':[1.3,1]},layout='constrained')
    for j,k,name,color in [(0,0,'主机正斜','#ba4a24'),(0,1,'主机负斜','#2b748c'),(1,0,'副机正斜','#796c98'),(1,1,'副机负斜','#547453')]:
        rows=f[(f.camera==j)&(f.branch==k)].set_index('station').loc[prim.station]
        ax.plot(prim.record_id,rows.mesh_rms_mm,marker='o',ms=4,label=name,color=color,linewidth=1.5)
    ax.set_xticks(prim.record_id)
    ax.set(xlabel='按采集顺序排列的站位记录（含拟合站和复拍）',ylabel='点到双目网格 RMS (mm)',title='同一套标定在 14 条站位记录上的结果')
    ax.legend(ncol=4,loc='upper right',fontsize=9)
    original=local[local.station=='171337_station_01']
    for attr,name,color in [('white','白格内部','#2b748c'),('edge','格边附近','#ba4a24'),('black','黑格内部','#544859')]:
        pts=original[original.region==attr]
        if len(pts):
            b.scatter(pts.center_u,pts.signed_board_mm,s=12,lw=0,c=color,alpha=.85,label=name)
    b.set(xlabel='主相机原图横坐标 (px)',ylabel='有符号板法向偏差 (mm)',title='原问题站（记录 13）主机正斜光纹的逐点偏差')
    b.axhline(0,color='#666',lw=.75);b.legend(ncol=3)
    for a in (ax,b):
        a.set_axisbelow(True);a.grid(alpha=.18);a.spines[['right','top']].set_visible(False)
    fig.savefig(out/'station_diagnosis.png',dpi=145);plt.close(fig)
    for group in [local,original]:
        print([(region,len(x),round(rms(x.signed_board_mm),3),round(rms(x.wide_signed_board_mm),3)) for region,x in group.groupby('region')])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
