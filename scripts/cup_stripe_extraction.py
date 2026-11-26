"""Two curved mono laser branches on the visible paper-cup body.

Polynomial curves propose image search locations only. Final centers come from
independent intensity-profile fits and are never projected onto those curves.
No calibration, dimensions, or 3D surface residuals enter extraction/selection.
"""
from copy import deepcopy
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from laser_profile_refinement import DEFAULTS,fit_profile

ROI=[1100,825,1700,1260]
PROFILE=deepcopy(DEFAULTS)
PROFILE.update(sigma_bounds_px=[.6,6.],accepted_sigma_bounds_px=[.8,5.],min_amplitude_gray=15.)
LABELS=('image_slope_positive','image_slope_negative')


def extract_curved_stripes(gray,roi=ROI,step=6,profile=PROFILE):
    x0,y0,x1,y1=roi;crop=gray[y0:y1,x0:x1]
    response=cv2.subtract(crop,cv2.medianBlur(crop,21))
    smooth=cv2.GaussianBlur(response.astype(np.float32),(3,3),.7)
    binary=np.uint8(response>=12)*255
    segments=cv2.HoughLinesP(binary,1,np.pi/360,threshold=30,minLineLength=80,maxLineGap=40)
    if segments is None:raise ValueError('No laser branch proposals')
    segments=segments.reshape(-1,4).astype(float)
    delta=segments[:,2:]-segments[:,:2];length=np.linalg.norm(delta,axis=1)
    slopes=delta[:,1]/np.where(abs(delta[:,0])>1,delta[:,0],np.nan)
    columns=np.arange(16,crop.shape[1]-16,step)
    candidates=[]
    for x in columns:
        peaks,info=find_peaks(smooth[:,x],height=12,prominence=8,distance=8)
        for y,strength in zip(peaks,info['peak_heights']):
            if 16<=y<crop.shape[0]-16:candidates.append([x,y,strength])
    candidates=np.asarray(candidates,float)
    if len(candidates)<30:raise ValueError('Too few image ridge candidates')
    xm=crop.shape[1]/2;xs=xm
    def design(x):
        u=(x-xm)/xs
        return np.c_[u*u,u,np.ones(len(u))]
    curves={}
    for label,sign in zip(LABELS,(1,-1)):
        eligible=np.flatnonzero((slopes*sign>.25)&(slopes*sign<1.3))
        if not len(eligible):raise ValueError('Missing signed branch: '+label)
        best=segments[eligible[np.argmax(length[eligible])]]
        slope=(best[3]-best[1])/(best[2]-best[0]);intercept=best[1]-slope*best[0]
        parameters=np.array([0,slope*xs,intercept+slope*xm])
        selected=None
        for radius in (30,18,8,5):
            selected=[]
            for x in columns:
                options=candidates[candidates[:,0]==x]
                expected=float(design(np.array([x]))@parameters)
                options=options[np.abs(options[:,1]-expected)<radius]
                if len(options):
                    selected.append(options[np.argmax(options[:,2]/(1+(.15*(options[:,1]-expected))**2))])
            selected=np.asarray(selected)
            if len(selected)<25:raise ValueError('Insufficient branch coverage: '+label)
            A=design(selected[:,0])
            fit=least_squares(lambda p:A@p-selected[:,1],parameters,loss='soft_l1',f_scale=2.)
            parameters=fit.x
        curves[label]=parameters
    result={}
    offsets=np.arange(-profile['half_window_px'],profile['half_window_px']+.1,profile['sample_step_px'])
    for label,sign in zip(LABELS,(1,-1)):
        parameters=curves[label];other=curves[LABELS[1] if label==LABELS[0] else LABELS[0]]
        points=[];normals=[];tangents=[]
        for x in columns:
            expected=float(design(np.array([x]))@parameters)
            other_y=float(design(np.array([x]))@other)
            if abs(expected-other_y)<32:continue
            options=candidates[candidates[:,0]==x]
            options=options[abs(options[:,1]-expected)<=5]
            if not len(options):continue
            y=options[np.argmin(abs(options[:,1]-expected)),1]
            slope=(2*parameters[0]*(x-xm)/xs+parameters[1])/xs
            if not .2<slope*sign<1.5:continue
            tangent=np.array([1,slope])/np.sqrt(1+slope*slope)
            points.append([x+x0,y+y0]);tangents.append(tangent);normals.append([-tangent[1],tangent[0]])
        points=np.asarray(points);normals=np.asarray(normals);tangents=np.asarray(tangents)
        if len(points)<20:raise ValueError('Insufficient separated profile positions: '+label)
        profiles=[]
        for along in profile['tangent_offsets_px']:
            grid=(points[:,None,:]+offsets[None,:,None]*normals[:,None,:]+along*tangents[:,None,:]).astype(np.float32)
            profiles.append(cv2.remap(gray.astype(np.float32),grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR))
        values=np.mean(profiles,axis=0)
        rows=[fit_profile(offsets,v,profile) for v in values]
        refined=points+np.array([r['offset_px'] for r in rows])[:,None]*normals
        result[label]={'pixels':refined,'accepted':np.array([r['accepted'] for r in rows]),
                       'profiles':rows,'seed_pixels':points,'proposal_coefficients':parameters.tolist()}
    return result
