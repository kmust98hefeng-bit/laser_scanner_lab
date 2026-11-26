"""Explain frozen texture-QC failures using images only; never relax acceptance."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from scanner_app.core import ROOT,run_id


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path);args=parser.parse_args()
    source=json.loads(args.report.read_text(encoding='utf-8'))
    camera=json.loads(Path(source['camera_report']).read_text(encoding='utf-8'))
    frames=camera['frames'];images=[cv2.imread(r['image'],0) for r in frames]
    mask=np.zeros_like(images[0]);mask[1300:1640,1150:1660]=255
    mask[cv2.dilate((images[0]>100).astype('uint8'),np.ones((25,25),np.uint8))>0]=0
    initial=cv2.goodFeaturesToTrack(images[0],maxCorners=180,qualityLevel=.02,minDistance=12,mask=mask,blockSize=7)
    points=initial.copy();valid=np.ones(len(points),bool);trajectory=[points[:,0].copy()];survival=[]
    for i in range(1,len(images)):
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(images[i-1],images[i],points,None,winSize=(25,25),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
        back,ok2,_=cv2.calcOpticalFlowPyrLK(images[i],images[i-1],nxt,None,winSize=(25,25),maxLevel=3)
        fb=np.linalg.norm((back-points)[:,0],axis=1)
        valid&=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(fb<.5)
        survival.append({'index':i,'phase':frames[i]['capture_phase'],'remaining_chain_tracks':int(valid.sum())})
        points=nxt;trajectory.append(nxt[:,0].copy())
    direct,ok,_=cv2.calcOpticalFlowPyrLK(images[0],images[-1],initial,None,winSize=(31,31),maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,.001))
    back,ok2,_=cv2.calcOpticalFlowPyrLK(images[-1],images[0],direct,None,winSize=(31,31),maxLevel=4)
    direct_fb=np.linalg.norm((back-initial)[:,0],axis=1)
    disagreement=np.linalg.norm(direct[:,0]-points[:,0],axis=1)
    direct_valid=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(direct_fb<.5)
    final=valid&direct_valid&(disagreement<.5)
    report={'source_report':str(args.report.resolve()),'initial_features':len(initial),
        'chain_survivors':int(valid.sum()),'direct_endpoint_fb_survivors':int(direct_valid.sum()),
        'chain_and_direct_fb_survivors':int((valid&direct_valid).sum()),
        'final_agreeing_survivors':int(final.sum()),'required':40,'survival_by_frame':survival,
        'chain_vs_direct_endpoint_disagreement_px_median':float(np.median(disagreement[valid])),
        'scope':'Diagnostic correspondence breakdown only, no new acceptance metrics and no refitting time/geometry',
        'interpretation_limit':'Failure of long-baseline image correspondence does not itself prove encoder timing or mechanical error.'}
    output=ROOT/'results/scans'/(run_id()+'_cup_texture_diagnosis');output.mkdir(parents=True)
    tiles=[]
    for i in [0,len(images)//2,len(images)-1]:
        image=cv2.cvtColor(images[i],cv2.COLOR_GRAY2BGR)
        for point,good in zip(trajectory[i],final):
            cv2.circle(image,tuple(np.rint(point).astype(int)),5,(0,255,0) if good else (50,90,255),2)
        tiles.append(cv2.resize(image,(480,402)))
    cv2.imwrite(str(output/'track_inspection.jpg'),np.hstack(tiles))
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(output/'report.json');print(json.dumps({k:v for k,v in report.items() if k!='survival_by_frame'}))


if __name__=='__main__':main()
