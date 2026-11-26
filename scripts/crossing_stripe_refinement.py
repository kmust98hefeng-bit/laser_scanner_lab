"""Experimental measured crossing recovery. Never changes calibration or fills surfaces.

The old extractor supplies image-only curve/width proposals. Each new column is
measured from its own native-pixel patch; no 3D closure enters acceptance.
"""
from copy import deepcopy
import cv2
import numpy as np
from scipy.optimize import least_squares
from cup_stripe_extraction import LABELS, PROFILE, ROI
from laser_profile_refinement import fit_profile

CONFIG = dict(min_angle_deg=20., min_amplitude=15., min_snr=8., max_relative_rmse=.08,
              max_center_u_px=.20, max_window_shift_px=.30, max_center_correlation=.95,
              min_arm_pixels=12, max_nfev=100, saturation=254, max_patch_radius=26,
              geometry_prior_sigma_px=.5)


def acute_angle(slopes):
    return float(np.degrees(np.arccos(np.clip(abs((1+slopes[0]*slopes[1])/
             np.sqrt((1+slopes[0]**2)*(1+slopes[1]**2))),0,1))))


def separation_rule(slopes, widths):
    """Required perpendicular separation for single-ridge windows and arm extent."""
    angle=acute_angle(slopes);sin=max(np.sin(np.radians(angle)),1e-6)
    cos=abs(np.cos(np.radians(angle)))
    half=np.clip(3*np.asarray(widths)+2,6,12)
    required=np.array([half[j]*cos+3*widths[1-j]+2*sin for j in range(2)])
    return dict(angle_deg=angle, half_windows_px=half.tolist(),
                required_other_normal_separation_px=required.tolist(),
                overlap_arm_extent_px=float((3*max(widths)+2)/sin))


def model(parameters, X, Y, radius):
    # Independent local curved ridges, widths and longitudinal amplitudes;
    # linear illumination background. X/Y are native pixel coordinates.
    p=parameters;out=p[0]+p[1]*X/radius+p[2]*Y/radius
    for j in range(2):
        a,mu,sigma,m,c,g=p[3+6*j:9+6*j]
        d=(Y-mu-m*X-c*X*X)/np.sqrt(1+m*m)
        if len(p)>15:
            # Seven fixed log-amplitude knots, central coefficient fixed zero.
            # Nuisance radiometry only; no interpolation of measured XYZ.
            knots=np.linspace(-1,1,7)[[0,1,2,4,5,6]]
            B=np.maximum(1-abs(X[:,None]/radius-knots)*3,0)
            strength=np.exp(B@p[15+6*j:21+6*j])
        else:strength=1+g*X/radius
        out=out+a*strength*np.exp(-.5*(d/sigma)**2)
    return out


def _fit(gray, origin, intercepts, slopes, curvatures, widths, amplitudes, radius, amplitude_model='linear'):
    ox,oy=np.rint(origin).astype(int);h,w=gray.shape
    if ox-radius<0 or oy-radius<0 or ox+radius>=w or oy+radius>=h:
        raise ValueError('patch_outside_image')
    yy,xx=np.mgrid[oy-radius:oy+radius+1,ox-radius:ox+radius+1]
    X=(xx-origin[0]).ravel();Y=(yy-origin[1]).ravel();data=gray[yy,xx].astype(float).ravel()
    start=[float(np.percentile(data,20)),0.,0.];lo=[-20,-100,-100];hi=[260,100,100]
    for mu,m,c,s,a in zip(intercepts,slopes,curvatures,widths,amplitudes):
        start.extend([a,mu,s,m,c,0]);lo.extend([0,mu-4,.65,m-.12,c-.002,-.7]);hi.extend([350,mu+4,6,m+.12,c+.002,.7])
    if amplitude_model=='knots':
        start.extend([0.]*12);lo.extend([-1.6]*12);hi.extend([1.6]*12)
        # The linear amplitude slope is unused in this variant; constrain it.
        for index in (8,14):lo[index]=-1e-9;hi[index]=1e-9
    elif amplitude_model!='linear':raise ValueError('Unknown amplitude model')
    margin=np.minimum(1e-6,(np.array(hi)-np.array(lo))/4)
    start=np.clip(start,np.array(lo)+margin,np.array(hi)-margin)
    train=((xx+yy)%2==0).ravel() # Held-out native pixels, never used to fit.
    active=np.array([i for i in range(len(start)) if amplitude_model!='knots' or i not in (8,14)])
    def expand(v):
        p=np.array(start);p[active]=v;return p
    fit=least_squares(lambda v:model(expand(v),X[train],Y[train],radius)-data[train],start[active],
                      bounds=(np.array(lo)[active],np.array(hi)[active]),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=CONFIG['max_nfev'])
    p=expand(fit.x);e=model(p,X,Y,radius)-data
    # Ordinary finite-difference Jacobian: robust optimizer Jacobian is not a
    # calibrated covariance. Spatially correlated image noise remains excluded.
    eps=1e-5;J=np.column_stack([(model(p+np.eye(len(p))[i]*eps,X[train],Y[train],radius)-
                                model(p-np.eye(len(p))[i]*eps,X[train],Y[train],radius))/(2*eps) for i in range(len(p))])
    noise=max(.5,float(np.sqrt(np.mean(e[train]**2))))
    covariance=np.linalg.pinv(J.T@J,rcond=1e-12)*noise**2
    support=[]
    d=[(Y-p[4+6*j]-p[6+6*j]*X-p[7+6*j]*X*X)/np.sqrt(1+p[6+6*j]**2) for j in range(2)]
    for j in range(2):
        isolated=(abs(d[j])<2*p[5+6*j])&(abs(d[1-j])>3*p[5+6*(1-j)])
        support.append([int((isolated&(X<-radius/3)).sum()),int((isolated&(X>radius/3)).sum())])
    return dict(p=p,cov=covariance,residual=e,noise=noise,train=train,data=data,X=X,Y=Y,
                arm_support=support,success=fit.success,radius=radius,
                validation_rmse=float(np.sqrt(np.mean(e[~train]**2))))


def patch_measurement(gray, origin, intercepts, slopes, curvatures, widths, amplitudes, amplitude_model='linear'):
    rule=separation_rule(slopes,widths)
    if rule['angle_deg']<CONFIG['min_angle_deg']:
        return {'accepted':[False,False],'reasons':[['small_crossing_angle']]*2,'rule':rule}
    radius=int(np.clip(np.ceil(rule['overlap_arm_extent_px']+max(abs(np.asarray(intercepts)))+4),12,CONFIG['max_patch_radius']))
    try:
        a=_fit(gray,origin,intercepts,slopes,curvatures,widths,amplitudes,radius,amplitude_model)
        b=_fit(gray,origin,intercepts,slopes,curvatures,widths,amplitudes,max(9,radius-3),amplitude_model)
    except ValueError as exc:return {'accepted':[False,False],'reasons':[[str(exc)]]*2,'rule':rule}
    p=a['p'];cov=a['cov'];u=np.sqrt(np.maximum(0,np.diag(cov)[[4,10]]))/np.sqrt(1+p[[6,12]]**2)
    sensitivity=abs(p[[4,10]]-b['p'][[4,10]])/np.sqrt(1+p[[6,12]]**2)
    proxy=np.hypot(u,sensitivity/np.sqrt(3))
    corr=float(cov[4,10]/max(np.sqrt(cov[4,4]*cov[10,10]),1e-12))
    reasons=[]
    for j in range(2):
        r=[];base=3+6*j;amplitude=p[base];sigma=p[base+2]
        if not a['success'] or not b['success']:r.append('fit_not_converged')
        if a['data'].max()>=CONFIG['saturation']:r.append('saturated_patch')
        if amplitude<CONFIG['min_amplitude']:r.append('weak_branch')
        if amplitude/a['noise']<CONFIG['min_snr']:r.append('low_snr')
        if a['validation_rmse']/max(amplitude,1)>CONFIG['max_relative_rmse']:r.append('heldout_image_mismatch')
        if min(a['arm_support'][j])<CONFIG['min_arm_pixels']:r.append('missing_separated_arms')
        if abs(corr)>CONFIG['max_center_correlation']:r.append('coupled_centers')
        if proxy[j]>CONFIG['max_center_u_px']:r.append('uncertain_center')
        if sensitivity[j]>CONFIG['max_window_shift_px']:r.append('window_sensitive_center')
        if not .7<sigma<5.95:r.append('width_at_boundary')
        if abs(p[base+1]-intercepts[j])>3.9 or abs(p[base+3]-slopes[j])>.119:r.append('center_or_slope_at_boundary')
        reasons.append(r)
    return dict(accepted=[not r for r in reasons],reasons=reasons,rule=rule,
                pixels=np.c_[np.full(2,origin[0]),origin[1]+p[[4,10]]].tolist(),
                normals=np.c_[-p[[6,12]],np.ones(2)]/np.sqrt(1+p[[6,12]]**2)[:,None],
                u_center_random_px=u.tolist(),u_center_proxy_px=proxy.tolist(),window_shift_px=sensitivity.tolist(),
                center_correlation=corr,validation_rmse_gray=a['validation_rmse'],arm_support=a['arm_support'],
                parameters=p.tolist(),parameter_covariance=cov.tolist(),patch_origin=list(origin),patch_radius=radius,amplitude_model=amplitude_model)


def measured_intersection(measurement):
    """Crossing of image-fitted local ridges and its conditional pixel covariance."""
    if 'parameters' not in measurement:return None
    def point(p):
        coeff=[p[4]-p[10],p[6]-p[12],p[7]-p[13]]
        roots=np.polynomial.polynomial.polyroots(coeff)
        roots=[float(x.real) for x in roots if abs(x.imag)<1e-8 and abs(x.real)<measurement['patch_radius']*.7]
        if len(roots)!=1:return None
        x=roots[0];return np.asarray(measurement['patch_origin'])+[x,p[4]+p[6]*x+p[7]*x*x]
    p=np.array(measurement['parameters']);pixel=point(p)
    if pixel is None:return None
    J=[]
    for i in range(len(p)):
        step=np.eye(len(p))[i]*1e-6;plus=point(p+step);minus=point(p-step)
        if plus is None or minus is None:return None
        J.append((plus-minus)/2e-6)
    J=np.asarray(J).T;cov=J@np.array(measurement['parameter_covariance'])@J.T
    return dict(pixel=pixel.tolist(),covariance_pixel_conditional=cov.tolist(),
                image_accepted=bool(all(measurement['accepted'])),reasons=measurement['reasons'])


def closure_diagnostic(pixel,covariance,K,dist,planes):
    """Use plane intersection only as a diagnostic, never to accept/cloud points.

    For z_j=-d_j/(n_j.r), z_1=z_2 iff (d_2*n_1-d_1*n_2).r=0.
    This gives one image-line constraint, not an independent depth observation.
    """
    pixel=np.asarray(pixel,float);covariance=np.asarray(covariance,float);p1,p2=map(np.asarray,planes)
    line=np.linalg.inv(K).T@(p2[3]*p1[:3]-p1[3]*p2[:3]);norm=np.linalg.norm(line[:2])
    if norm<1e-12:raise ValueError('Degenerate projected plane intersection')
    line/=norm
    def rect(uv):return cv2.undistortPoints(np.asarray(uv,float).reshape(1,1,2),K,dist,P=K).ravel()
    def raw(uv):
        ray=np.linalg.inv(K)@np.r_[uv,1.]
        return cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),K,dist)[0].ravel()
    def gap(uv):
        r=np.r_[cv2.undistortPoints(np.asarray(uv,float).reshape(1,1,2),K,dist).ravel(),1.]
        z=[-p[3]/np.dot(p[:3],r) for p in (p1,p2)]
        return float(z[1]-z[0])
    q=rect(pixel);h=float(line@np.r_[q,1]);eps=.001
    gradient=np.array([(line[:2]@(rect(pixel+np.eye(2)[j]*eps)-rect(pixel-np.eye(2)[j]*eps)))/(2*eps) for j in range(2)])
    variance=float(gradient@covariance@gradient);prior=CONFIG['geometry_prior_sigma_px']
    soft=pixel-covariance@gradient*h/max(variance+prior**2,1e-12)
    hard=raw(q-h*line[:2])
    return dict(free_signed_z_gap_mm=gap(pixel),projected_plane_intersection_distance_px=h,
                image_only_line_uncertainty_px=float(np.sqrt(max(variance,0))),
                hard_constraint_required_pixel_shift=float(np.linalg.norm(hard-pixel)),hard_pixel=hard.tolist(),
                hard_signed_z_gap_mm=gap(hard),soft_prior_sigma_px=prior,soft_pixel=soft.tolist(),
                soft_pixel_shift=float(np.linalg.norm(soft-pixel)),soft_signed_z_gap_mm=gap(soft),
                constraint_used_in_pointcloud=False,
                interpretation='Hard closure is tautological. Soft prior sigma is illustrative, not measured calibration uncertainty.')


def recover_crossing(gray, baseline, roi=ROI, step=6, amplitude_model='linear'):
    """Recover only previously excluded gap columns; preserve all baseline points."""
    x0,y0,x1,y1=roi;xm=(x1-x0)/2;xs=xm
    coefficients=[np.array(baseline[k]['proposal_coefficients']) for k in LABELS]
    widths=[];amplitudes=[]
    for k in LABELS:
        rows=[p for p in baseline[k]['profiles'] if p['accepted']]
        if len(rows)<8:raise ValueError('Insufficient reliable flank width/amplitude measurements')
        widths.append(float(np.median([r['sigma_px'] for r in rows])))
        amplitudes.append(float(np.median([r['amplitude_gray'] for r in rows])))
    columns=np.arange(16,x1-x0-16,step);records=[]
    def values(x):
        u=(x-xm)/xs
        return [float(p@[u*u,u,1])+y0 for p in coefficients],[(2*p[0]*u+p[1])/xs for p in coefficients],[p[0]/xs**2 for p in coefficients]
    for x in columns:
        ys,slopes,curvatures=values(x)
        if abs(ys[0]-ys[1])>=32:continue # Scope only: preserve old accepted/rejected points outside original gap.
        rule=separation_rule(slopes,widths);origin=[float(x+x0),float(np.mean(ys))];joint=None
        for j,k in enumerate(LABELS):
            separation=abs(ys[j]-ys[1-j])/np.sqrt(1+slopes[1-j]**2)
            if separation>rule['required_other_normal_separation_px'][j]:
                half=rule['half_windows_px'][j];cfg=deepcopy(PROFILE);cfg['half_window_px']=half
                offsets=np.arange(-half,half+.01,cfg['sample_step_px']);t=np.array([1,slopes[j]])/np.sqrt(1+slopes[j]**2);n=np.array([-t[1],t[0]])
                center=np.array([x+x0,ys[j]]);samples=[]
                for along in (-1,0,1):
                    uv=(center+offsets[:,None]*n+along*t).astype(np.float32)
                    samples.append(cv2.remap(gray.astype(np.float32),uv[:,0,None],uv[:,1,None],cv2.INTER_LINEAR).ravel())
                fit=fit_profile(offsets,np.mean(samples,axis=0),cfg);uv=center+fit['offset_px']*n
                record=dict(method='adaptive_single',pixel=uv.tolist(),normal=n.tolist(),accepted=fit['accepted'],reasons=fit['reasons'],
                            u_center_proxy_px=fit['center_standard_error_px'],profile=fit)
            else:
                if joint is None:joint=patch_measurement(gray,origin,np.array(ys)-origin[1],slopes,curvatures,widths,amplitudes,amplitude_model)
                record=dict(method='joint_2d',pixel=joint.get('pixels',[[x+x0,ys[0]],[x+x0,ys[1]]])[j],
                            normal=np.asarray(joint.get('normals',[[0,1],[0,1]]))[j].tolist(),accepted=joint['accepted'][j],reasons=joint['reasons'][j],
                            u_center_proxy_px=joint.get('u_center_proxy_px',[None,None])[j],measurement=joint)
            record.update(laser=j,column_x=float(x+x0),rule=rule,other_normal_separation_px=float(separation));records.append(record)
    # Separate intersection measurement at the proposal crossing; no 3D constraint in the fit.
    roots=np.polynomial.polynomial.polyroots(coefficients[0][::-1]-coefficients[1][::-1]);cross=None
    valid=[float(r.real*xs+xm) for r in roots if abs(r.imag)<1e-8 and 16<r.real*xs+xm<x1-x0-16]
    if len(valid)==1:
        x=valid[0];ys,m,c=values(x);origin=[x+x0,float(np.mean(ys))]
        measurement=patch_measurement(gray,origin,np.array(ys)-origin[1],m,c,widths,amplitudes,amplitude_model)
        cross={'measurement':measurement,'intersection':measured_intersection(measurement)}
    return dict(candidates=records,crossing=cross,flank_sigma_px=widths,config=CONFIG)
