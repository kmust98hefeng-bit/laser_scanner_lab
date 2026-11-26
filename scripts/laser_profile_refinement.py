"""Image-only Gaussian stripe profiles with linear background and explicit quality flags.

Uses existing stripe proposals; does not impose a plane, straight centerline,
known dimension, camera model, or turntable model on the refined centers.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares


DEFAULTS={
    'half_window_px':12.0,'sample_step_px':0.5,'tangent_offsets_px':[-1.0,0.0,1.0],
    'center_bound_px':5.0,'sigma_bounds_px':[1.0,6.0],'robust_scale_gray':1.5,
    'min_amplitude_gray':25.0,'max_relative_rmse':0.06,
    'max_background_change_over_fwhm_fraction':0.25,
    'accepted_sigma_bounds_px':[1.5,5.0],'max_center_standard_error_px':0.15,
    'saturation_gray':254.0,'max_nfev':80,
}


def fit_profile(offsets, values, config=None):
    cfg=DEFAULTS if config is None else config
    x=np.asarray(offsets,dtype=float);y=np.asarray(values,dtype=float)
    if not np.isfinite(y).all():raise ValueError('Nonfinite image profile')
    edge=(abs(x)>=cfg['half_window_px']-2)
    slope,background=np.polyfit(x[edge],y[edge],1)
    background=float(np.clip(background,0,255));amplitude=float(np.clip(y.max()-background,1,255))
    initial=[amplitude,0,3.4,background,float(np.clip(slope,-8,8))]
    def model(p):
        a,mu,sigma,b,c=p
        return a*np.exp(-.5*((x-mu)/sigma)**2)+b+c*x
    lower=[0,-cfg['center_bound_px'],cfg['sigma_bounds_px'][0],0,-8]
    upper=[255,cfg['center_bound_px'],cfg['sigma_bounds_px'][1],255,8]
    fit=least_squares(lambda p:model(p)-y,initial,bounds=(lower,upper),loss='soft_l1',
                      f_scale=cfg['robust_scale_gray'],max_nfev=cfg['max_nfev'])
    a,mu,sigma,b,c=fit.x;residual=model(fit.x)-y;rmse=float(np.sqrt(np.mean(residual**2)))
    covariance=np.linalg.pinv(fit.jac.T@fit.jac)*float(np.sum(residual**2)/max(1,len(y)-5))
    uncertainty=float(np.sqrt(max(0,covariance[1,1])))
    relative=rmse/max(a,1e-9);background_fraction=abs(c)*2.355*sigma/max(a,1e-9)
    reasons=[]
    if not fit.success:reasons.append('fit_not_converged')
    if y.max()>=cfg['saturation_gray']:reasons.append('saturated')
    if a<cfg['min_amplitude_gray']:reasons.append('low_contrast')
    if relative>cfg['max_relative_rmse']:reasons.append('non_gaussian_profile')
    if background_fraction>cfg['max_background_change_over_fwhm_fraction']:reasons.append('strong_background_gradient')
    if not cfg['accepted_sigma_bounds_px'][0]<=sigma<=cfg['accepted_sigma_bounds_px'][1]:reasons.append('width_outside_range')
    if uncertainty>cfg['max_center_standard_error_px']:reasons.append('uncertain_center')
    if abs(mu)>=cfg['center_bound_px']-.05:reasons.append('center_at_search_boundary')
    return {'offset_px':float(mu),'sigma_px':float(sigma),'amplitude_gray':float(a),
            'background_gray':float(b),'background_slope_gray_per_px':float(c),'fit_rmse_gray':rmse,
            'relative_rmse':float(relative),'background_fraction':float(background_fraction),
            'center_standard_error_px':uncertainty,'accepted':not reasons,'reasons':reasons}


def refine_stripes(gray,stripes,config=None):
    cfg=DEFAULTS if config is None else config
    offsets=np.arange(-cfg['half_window_px'],cfg['half_window_px']+cfg['sample_step_px']/2,cfg['sample_step_px'])
    result={}
    for label,points in stripes.items():
        points=np.asarray(points,dtype=float)
        _,_,basis=np.linalg.svd(points-points.mean(0),full_matrices=False)
        direction=basis[0];normal=basis[1]
        samples=[]
        for along in cfg['tangent_offsets_px']:
            grid=(points[:,None,:]+offsets[None,:,None]*normal+along*direction).astype(np.float32)
            samples.append(cv2.remap(gray.astype(np.float32),grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR))
        profiles=np.mean(samples,axis=0)
        rows=[fit_profile(offsets,y,cfg) for y in profiles]
        refined=points+np.array([r['offset_px'] for r in rows])[:,None]*normal
        result[label]={'pixels':refined,'accepted':np.array([r['accepted'] for r in rows]),'profiles':rows}
    return result
