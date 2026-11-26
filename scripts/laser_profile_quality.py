"""Image-only adaptive profiles and conditional uncertainty. No shape/calibration fit.

Uncertainty is conditional on fixed calibration and a local stripe normal. Model
sensitivity is a diagnostic proxy, not a certified total measurement uncertainty.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

CONFIG=dict(proposal_radius_px=45.,full_half_window_px=18.,sample_step_px=.5,
            center_bound_px=4.,sigma_bounds_px=[.65,6.],min_amplitude_gray=15.,
            min_snr=8.,max_relative_rmse=.08,max_center_uncertainty_px=.20,
            max_asymmetry=.25,max_model_shift_px=.3,saturation_gray=254.,
            multi_peak_relative_height=.25,background_bic_improvement=6.)


def fit_section(x,y,degree=1,initial=None):
    x=np.asarray(x,float);y=np.asarray(y,float);h=max(abs(x));edge=abs(x)>=h*.7
    coeff=np.polynomial.polynomial.polyfit(x[edge]/h,y[edge],degree)
    b=np.polynomial.polynomial.polyval(x/h,coeff);signal=y-b
    peak=int(np.argmax(np.where(abs(x)<=4,signal,-np.inf)));amp=max(1.,float(signal[peak]));mu=float(x[peak])
    above=np.flatnonzero((signal>=amp*.5)&(abs(x-mu)<8));sigma=np.clip((np.ptp(x[above]) if len(above)>1 else 4)/2.355,.8,5.)
    start=np.r_[min(amp,300),mu,sigma,np.clip(coeff[0],-10,255),np.clip(coeff[1:],-100,100)]
    if initial is not None:
        start[:3]=initial[:3]
    def model(p):return p[0]*np.exp(-.5*((x-p[1])/p[2])**2)+np.polynomial.polynomial.polyval(x/h,p[3:])
    lo=np.r_[0,-4,.65,-30,[-150]*degree];hi=np.r_[400,4,6,285,[150]*degree]
    start=np.clip(start,lo+1e-6,hi-1e-6)
    fit=least_squares(lambda p:model(p)-y,start,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=65)
    e=model(fit.x)-y;rss=max(float(e@e),1e-12);bic=len(x)*np.log(rss/len(x))+len(start)*np.log(len(x))
    return dict(p=fit.x,h=h,e=e,bic=bic,success=fit.success,model=model(fit.x))


def analyze_section(x,y,cfg=CONFIG):
    x=np.asarray(x,float);y=np.asarray(y,float)
    linear=fit_section(x,y,1);quad=fit_section(x,y,2,linear['p'])
    selected=quad if linear['bic']-quad['bic']>cfg['background_bic_improvement'] else linear
    degree=len(selected['p'])-4;half=float(np.clip(3.5*selected['p'][2]+2,6,cfg['full_half_window_px']))
    mask=abs(x)<=half;final=fit_section(x[mask],y[mask],degree,selected['p']);p=final['p'];a,mu,sigma=p[:3]
    xf=x[mask];yf=y[mask];h=final['h'];background=np.polynomial.polynomial.polyval(xf/h,p[3:]);z=yf-background
    noise=max(.5,1.4826*float(np.median(abs(np.diff(final['e'])-np.median(np.diff(final['e'])))))/np.sqrt(2))
    # Ordinary model Jacobian plus an effective-sample correction for resampling.
    g=np.exp(-.5*((xf-mu)/sigma)**2)
    J=np.column_stack([g,a*g*(xf-mu)/sigma**2,a*g*(xf-mu)**2/sigma**3,*[(xf/h)**k for k in range(degree+1)]])
    noise=max(noise,float(np.sqrt(np.mean(final['e']**2))))
    covariance=np.linalg.pinv(J.T@J)*noise**2/max(cfg['sample_step_px'],1e-6)
    u_random=float(np.sqrt(max(0,covariance[1,1])))
    window_shift=float(mu-selected['p'][1]);background_shift=float(quad['p'][1]-linear['p'][1])
    # Do not interpret this sensitivity as an independently calibrated variance.
    u_model=float(np.hypot(window_shift,background_shift if abs(linear['bic']-quad['bic'])<10 else 0)/np.sqrt(3))
    u_proxy=float(np.hypot(u_random,u_model))
    positive=np.maximum(z,0);positive[abs(xf-mu)>min(half,3*sigma)]=0
    left=float(positive[xf<mu].sum());right=float(positive[xf>=mu].sum());asym=(right-left)/max(left+right,1e-9)
    smooth=cv2.GaussianBlur(z.reshape(1,-1).astype(np.float32),(5,1),.7).ravel()
    peaks,props=find_peaks(smooth,prominence=max(4*noise,.15*a),height=max(.25*a,4*noise),distance=max(2,int(.8/config_step(cfg))))
    central=[int(k) for k in peaks if abs(xf[k]-mu)<=min(half-1,3.5*sigma)]
    reasons=[];warnings=[]
    if not final['success']:reasons.append('fit_not_converged')
    if yf.max()>=cfg['saturation_gray']:reasons.append('saturated')
    if a<cfg['min_amplitude_gray']:reasons.append('low_contrast')
    snr=float(a/noise)
    if snr<cfg['min_snr']:reasons.append('low_snr')
    relative=float(np.sqrt(np.mean(final['e']**2))/max(a,1e-9))
    if relative>cfg['max_relative_rmse']:reasons.append('profile_model_mismatch')
    if len(central)>1:reasons.append('multiple_peaks')
    if abs(asym)>cfg['max_asymmetry']:reasons.append('asymmetric_profile')
    if abs(window_shift)>cfg['max_model_shift_px']:reasons.append('window_sensitive_center')
    if u_proxy>cfg['max_center_uncertainty_px']:reasons.append('uncertain_center')
    if abs(mu)>3.95:reasons.append('center_at_search_boundary')
    if sigma<.7 or sigma>5.95:reasons.append('width_at_fit_boundary')
    if abs(background_shift)>.1:warnings.append('background_model_sensitive')
    if abs(asym)>.10:warnings.append('moderate_asymmetry')
    confidence=float(1/(1+(u_proxy/.1)**2)/(1+(asym/.15)**2)/(1+(relative/.04)**2))
    return dict(offset_px=float(mu),sigma_px=float(sigma),amplitude_gray=float(a),background_degree=degree,
                background_coefficients=p[3:].tolist(),half_window_px=float(h),noise_gray=noise,snr=snr,relative_rmse=relative,
                peak_count=len(central),area_asymmetry=float(asym),window_center_shift_px=window_shift,
                background_center_shift_px=background_shift,u_center_random_px=u_random,u_center_model_sensitivity_px=u_model,
                u_center_proxy_px=u_proxy,accepted=not reasons,reasons=reasons,warnings=warnings,quality_weight=confidence if not reasons else 0.)


def config_step(cfg):return cfg['sample_step_px']


def local_frames(points,radius=45):
    points=np.asarray(points,float);_,_,basis=np.linalg.svd(points-points.mean(0),full_matrices=False);direction=basis[0]
    if direction[0]<0:direction=-direction
    normal=np.array([-direction[1],direction[0]]);t=(points-points.mean(0))@direction;v=(points-points.mean(0))@normal
    tangents=[]
    for i in range(len(points)):
        m=abs(t-t[i])<=radius
        if m.sum()<7:m=np.argsort(abs(t-t[i]))[:min(9,len(points))]
        u=(t[m]-t[i])/radius;A=np.c_[np.ones(len(u)),u,u*u];p0=np.linalg.lstsq(A,v[m],rcond=None)[0]
        fit=least_squares(lambda p:A@p-v[m],p0,loss='soft_l1',f_scale=.5,max_nfev=25)
        tangent=direction+normal*fit.x[1]/radius;tangent/=np.linalg.norm(tangent);tangents.append(tangent)
    tangents=np.asarray(tangents);return tangents,np.c_[-tangents[:,1],tangents[:,0]]


def refine_quality(gray,stripes,cfg=CONFIG):
    result={};image=gray.astype(np.float32);x=np.arange(-cfg['full_half_window_px'],cfg['full_half_window_px']+.1,cfg['sample_step_px'])
    for label,points in stripes.items():
        points=np.asarray(points,float);t,n=local_frames(points,cfg['proposal_radius_px']);sampled=[]
        for along in (-1.,0.,1.):
            grid=(points[:,None,:]+x[None,:,None]*n[:,None,:]+along*t[:,None,:]).astype(np.float32)
            sampled.append(cv2.remap(image,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR))
        profile=np.mean(sampled,axis=0);rows=[analyze_section(x,y,cfg) for y in profile]
        # Detect image-background/printing transitions across the local tangent.
        banks=[]
        for along in (-4.,4.):
            side=[]
            for side_sign in (-1.,1.):
                offsets=np.array([max(6.,min(16.,3.5*r['sigma_px'])) for r in rows])*side_sign
                pos=(points+offsets[:,None]*n+along*t).astype(np.float32)
                side.append(cv2.remap(image,pos[:,0,None],pos[:,1,None],cv2.INTER_LINEAR).ravel())
            banks.append(np.mean(side,axis=0))
        edge=np.abs(banks[1]-banks[0])
        for i,r in enumerate(rows):
            r['background_tangent_change_gray']=float(edge[i]);r['normal_xy']=n[i].tolist()
            if edge[i]>max(10.,.25*r['amplitude_gray']):
                r['warnings'].append('possible_print_or_reflectance_edge');r['quality_weight']*=.25
                if edge[i]>max(25.,.6*r['amplitude_gray']):r['reasons'].append('strong_print_or_reflectance_edge')
            r['accepted']=not r['reasons']
            if not r['accepted']:r['quality_weight']=0.
        pixels=points+np.array([r['offset_px'] for r in rows])[:,None]*n
        result[label]={'pixels':pixels,'accepted':np.array([r['accepted'] for r in rows]),'profiles':rows,'normals':n}
    return result


def propagate_center_uncertainty(pixels,normals,uncertainties,K,dist,plane):
    """Rank-one camera XYZ covariance from center motion along the local normal."""
    def xyz(uv):
        rays=cv2.undistortPoints(np.asarray(uv,float)[:,None,:],K,dist).reshape(-1,2);rays=np.c_[rays,np.ones(len(rays))]
        return rays*(-plane[3]/(rays@plane[:3]))[:,None]
    eps=.001;derivative=(xyz(pixels+eps*normals)-xyz(pixels-eps*normals))/(2*eps)
    covariance=derivative[:,:,None]*derivative[:,None,:]*np.asarray(uncertainties)[:,None,None]**2
    u_norm=np.linalg.norm(derivative,axis=1)*uncertainties
    return {'xyz_camera_mm':xyz(pixels),'dxyz_dcenter_mm_per_px':derivative,'covariance_xyz_conditional_mm2':covariance,
            'u_xyz_norm_conditional_mm':u_norm,'inverse_variance_weight_mm_minus2':1/np.maximum(u_norm,.001)**2}
