"""Pure image/geometry helpers for a bounded planar-face scan experiment."""
import cv2
import numpy as np
from solve_turntable_calibration import cross_stripes
from scanner_app.reconstruction import intersect_camera_rays


def move_points(points, axis, center, angle):
    rotation = cv2.Rodrigues(np.asarray(axis)*angle)[0]
    return (np.asarray(points)-center) @ rotation.T + center


def reference_points(points, axis, center, angle):
    rotation = cv2.Rodrigues(np.asarray(axis)*angle)[0]
    return (np.asarray(points)-center) @ rotation + center


def project_reference_patch(plan, reference_xyz, angle):
    points=move_points(np.array(reference_xyz),np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
    pixels=cv2.projectPoints(points,np.zeros(3),np.zeros(3),np.array(plan['camera_matrix']),np.array(plan['distortion']))[0].reshape(-1,2)
    width,height=plan['image_size']
    if not np.isfinite(pixels).all() or np.any(points[:,2]<=0) or np.any(pixels<20) or np.any(pixels>[width-20,height-20]):
        raise ValueError('Predicted object patch is outside the verified full image')
    return pixels


def projected_roi(plan, angle):
    return project_reference_patch(plan,plan['roi_reference_xyz_mm'],angle)


def extract_object_stripes(gray, polygon):
    return cross_stripes(gray,np.asarray(polygon,dtype=np.float64),background_kernel=21)


def reconstruct_stripes(stripes, plan):
    points={}
    for label,pixels in stripes.items():
        xyz=intersect_camera_rays(pixels,np.array(plan['camera_matrix']),np.array(plan['distortion']),np.array(plan['laser_planes'][label]))
        if len(xyz)!=len(pixels) or not np.isfinite(xyz).all():
            raise ValueError('Invalid laser ray intersections')
        points[label]=xyz
    return points


def stationary_features(images, polygon, texture_polygons=None):
    if len(images)!=3:
        raise ValueError('Three stationary frames required')
    mask=np.zeros(images[0].shape,np.uint8)
    cv2.fillConvexPoly(mask,np.rint(polygon).astype(np.int32),255)
    mask=cv2.erode(mask,np.ones((11,11),np.uint8))
    if texture_polygons is not None:
        text_mask=np.zeros_like(mask)
        for patch in texture_polygons:cv2.fillConvexPoly(text_mask,np.rint(patch).astype(np.int32),255)
        mask=cv2.bitwise_and(mask,text_mask)
    for gray in images:
        ridges=cv2.subtract(gray,cv2.medianBlur(gray,9))
        bright=np.uint8(ridges>=10)*255
        mask[cv2.dilate(bright,np.ones((21,21),np.uint8))!=0]=0
    # Use strong printed-character corners; weak polished-surface texture was
    # unstable in the initial no-motion camera check.
    features=cv2.goodFeaturesToTrack(images[0],maxCorners=80,qualityLevel=.1,minDistance=7,mask=mask,blockSize=5)
    if features is None or len(features)<12:
        raise ValueError('Insufficient laser-free object texture for stationary verification')
    checks=[]
    for gray in images[1:]:
        moved,status,_=cv2.calcOpticalFlowPyrLK(images[0],gray,features,None,winSize=(21,21),maxLevel=2)
        if moved is None:
            raise ValueError('Object texture tracking failed')
        back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,images[0],moved,None,winSize=(21,21),maxLevel=2)
        valid=(status.ravel()!=0)&(back_status.ravel()!=0)&(np.linalg.norm((back-features).reshape(-1,2),axis=1)<=.25)
        if valid.sum()<12 or valid.sum()<.8*len(features):
            raise ValueError('Object texture tracking lost too many features')
        distances=np.linalg.norm((moved-features).reshape(-1,2)[valid],axis=1)
        checks.append({'tracked':int(valid.sum()),'detected':len(features),'max_px':float(distances.max()),'rms_px':float(np.sqrt(np.mean(distances**2)))})
    return checks
