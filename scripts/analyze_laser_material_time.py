"""Existing-data profile-shape and acquisition-time diagnostics; no tuning or calibration activation."""
import csv,hashlib,json
from datetime import datetime,timedelta,timezone
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id
from scanner_app.laser_calibration import _fit_plane
from diagnose_gauge_block_errors import checked,metrics
from replay_laser_profile_calibration import crossing_ray,depth_gap


def profile_descriptors(gray,seeds,centers,quality):
    _,_,basis=np.linalg.svd(seeds-seeds.mean(0),full_matrices=False);normal=basis[1];direction=basis[0]
    sign=1 if normal[0]>=0 else -1;normal=normal*sign
    x=np.arange(-12,12.01,.25);images=[]
    for t in (-1,0,1):
        grid=(centers[:,None,:]+x[None,:,None]*normal+t*direction).astype(np.float32)
        images.append(cv2.remap(gray.astype(np.float32),grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR))
    profiles=np.mean(images,axis=0)
    result=[]
    for i,(y,q) in enumerate(zip(profiles,quality)):
        mu=float(q['offset_px']);b=float(q['background_gray'])+float(q['background_slope_gray_per_px'])*mu
        slope=float(q['background_slope_gray_per_px'])*sign;sigma=float(q['sigma_px'])
        z=y-(b+slope*x);peak_index=np.flatnonzero(abs(x)<=5)[np.argmax(z[abs(x)<=5])];peak=z[peak_index]
        row={'sigma_px':sigma,'background_gray':b,'amplitude_gray':float(q['amplitude_gray']),
             'seed_minus_gaussian_px':float((seeds[i]-centers[i])@normal)}
        for fraction in (.3,.5,.7):
            target=peak*fraction;left=np.flatnonzero(z[:peak_index]<=target);right=np.flatnonzero(z[peak_index+1:]<=target)
            value=None
            if len(left) and len(right) and peak>0:
                lo=left[-1];hi=peak_index+1+right[0]
                xl=x[lo]+(target-z[lo])/(z[lo+1]-z[lo])*(x[lo+1]-x[lo])
                xr=x[hi-1]+(target-z[hi-1])/(z[hi]-z[hi-1])*(x[hi]-x[hi-1])
                value=float((xl+xr)/2)
            row[f'half_{int(fraction*100)}_offset_px']=value
        weight=np.maximum(z,0);weight[abs(x)>min(12,3*sigma)]=0
        row['centroid_offset_px']=float(weight@x/weight.sum()) if weight.sum()>0 else None
        row['area_asymmetry']=float((weight[x>0].sum()-weight[x<0].sum())/weight.sum()) if weight.sum()>0 else None
        result.append(row)
    return normal,result


def main():
    replay_dir=ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay';replay=json.loads((replay_dir/'report.json').read_text())
    protocol=json.loads((replay_dir/'protocol.json').read_text());original=json.loads(checked(protocol['original_report'],protocol['original_sha256']))
    intr=json.loads(checked(protocol['intrinsics']['path'],protocol['intrinsics']['sha256']));K=np.array(intr['camera_matrix']);dist=np.array(intr['distortion']);labels=list(original['result'])
    cal=np.load(replay_dir/'profile_points.npz');cq=list(csv.DictReader((replay_dir/'profile_quality.csv').open()))
    gauge_dir=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge';gp=json.loads((gauge_dir/'protocol.json').read_text())
    gr=json.loads(checked(gp['baseline'],gp['baseline_sha256']));ga=np.load(gauge_dir/'all_candidates.npz');go=np.load(Path(gp['baseline']).parent/'points.npz');gq=list(csv.DictReader((gauge_dir/'profile_quality.csv').open()))
    text=np.load(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')['text_mask']
    model_sets={'active':{label:np.array(original['result'][label]['laser_plane']['coefficients']) for label in labels},
                'candidate':{label:np.array(replay['lasers'][label]['candidate_coefficients']) for label in labels}}
    output=ROOT/'results/calibration'/(run_id()+'_material_time');output.mkdir(parents=True);print(output,flush=True)
    methods=['gaussian','half_30','half_50','half_70','centroid'];all_rows=[];crossings=[];frame_infos=[]
    for domain,frames in [('checkerboard',original['stripe_checks']),('metal',gr['frames'])]:
        for i,f in enumerate(frames):
            path=f['image_path'] if domain=='checkerboard' else f['image'];gray=cv2.imdecode(np.frombuffer(checked(path,f['image_sha256']),np.uint8),0)
            meta=json.loads(Path(path).with_suffix('.json').read_text());utc=meta['trigger_sent_utc'];local=datetime.fromisoformat(utc).astimezone(timezone(timedelta(hours=8))).isoformat()
            group=('initial' if i<7 else 'far' if i<14 else 'near') if domain=='checkerboard' else 'metal'
            sets={name:{} for name in methods}
            for j,label in enumerate(labels):
                if domain=='checkerboard':
                    seeds=cal[f'frame_{i:02d}_{label}_old_pixels'];centers=cal[f'frame_{i:02d}_{label}_new_pixels'];keep=cal[f'frame_{i:02d}_{label}_accepted']
                    quality=[q for q in cq if int(q['frame'])==i and q['laser']==label];letter=np.zeros(len(seeds),bool)
                else:
                    mask=(ga['station_id']==i)&(ga['laser_id']==j);seeds=go['pixels'][mask];centers=ga['pixels'][mask];keep=ga['accepted'][mask]
                    quality=[q for q in gq if int(q['station'])==i and int(q['laser'])==j];letter=text[mask]
                normal,desc=profile_descriptors(gray,seeds,centers,quality)
                valid=keep.copy()
                for k,row in enumerate(desc):
                    valid[k]&=all(row[name+'_offset_px'] is not None for name in methods if name!='gaussian')
                    if keep[k]:all_rows.append(dict(row,domain=domain,group=group,frame=i,laser=label,letter_region=bool(letter[k]),common_methods_valid=bool(valid[k])))
                for name in methods:
                    offsets=np.zeros(len(centers)) if name=='gaussian' else np.array([r[name+'_offset_px'] if r[name+'_offset_px'] is not None else 0 for r in desc])
                    sets[name][label]=(centers+offsets[:,None]*normal)[valid]
            info={'domain':domain,'frame':i,'group':group,'utc':utc,'local_time':local,'role':f.get('role','not_used_in_fit')};frame_infos.append(info)
            for name,stripes in sets.items():
                ray=crossing_ray(stripes,K,dist)
                if ray is None:continue
                crossings.append(dict(info,method=name,gaps={label:depth_gap(ray,planes)['signed_z_gap_mm'] for label,planes in model_sets.items()}))
            print(f'{domain} frame {i+1}/{len(frames)}',flush=True)
    categories={'checker_initial':lambda r:r['domain']=='checkerboard' and r['group']=='initial',
                'checker_far':lambda r:r['domain']=='checkerboard' and r['group']=='far',
                'checker_near':lambda r:r['domain']=='checkerboard' and r['group']=='near',
                'metal_blank':lambda r:r['domain']=='metal' and not r['letter_region'],
                'metal_letter':lambda r:r['domain']=='metal' and r['letter_region']}
    distributions={}
    for category,select in categories.items():
        distributions[category]={}
        for label in labels:
            rows=[r for r in all_rows if select(r) and r['laser']==label and r['common_methods_valid']]
            distributions[category][label]={key:metrics([r[key] for r in rows]) for key in ['sigma_px','background_gray','amplitude_gray','area_asymmetry','seed_minus_gaussian_px','half_30_offset_px','half_50_offset_px','half_70_offset_px','centroid_offset_px']}
    gap_summary={}
    for domain in ('checkerboard','metal'):
        ids=set.intersection(*[{r['frame'] for r in crossings if r['domain']==domain and r['method']==method} for method in methods])
        gap_summary[domain]={'common_supported_frames':sorted(ids),'methods':{}}
        for method in methods:
            rows=[r for r in crossings if r['domain']==domain and r['method']==method and r['frame'] in ids]
            gap_summary[domain]['methods'][method]={model:metrics([r['gaps'][model] for r in rows]) for model in model_sets}
    # Whole-setup fitting is diagnostic: setup, time, depth, pose and width are confounded.
    groups={'initial':range(0,7),'far':range(7,14),'near':range(14,22)};group_models={}
    gauge_rays=json.loads((ROOT/'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json').read_text())['same_image_crossing_depth_checks']
    gauge_rays=[np.r_[r['normalized_intersection'],1.] for r in gauge_rays if r['inside_both_measured_line_spans']]
    for group,indices in groups.items():
        planes={};entry={'lasers':{}}
        for label in labels:
            bad=set(replay['lasers'][label]['excluded_fit_frames_due_to_image_coverage']);ids=[i for i in indices if original['stripe_checks'][i]['role']=='fit' and i not in bad]
            clouds=[cal[f'frame_{i:02d}_{label}_new_board_xyz_mm'][cal[f'frame_{i:02d}_{label}_accepted']] for i in ids]
            try:
                plane,spread=_fit_plane(clouds,10);planes[label]=plane
                entry['lasers'][label]={'fit_frames':ids,'transverse_spread_mm':spread,'coefficients':plane.tolist()}
            except ValueError as error:entry['lasers'][label]={'fit_frames':ids,'error':str(error)}
        if len(planes)==2:entry['gauge_prediction_gap_mm']=metrics([depth_gap(ray,planes)['signed_z_gap_mm'] for ray in gauge_rays])
        group_models[group]=entry
    report={'status':'offline_material_time_diagnostics_complete','distributions':distributions,'crossing_method_comparison':gap_summary,
            'crossing_records':crossings,'frame_times':frame_infos,'setup_model_diagnostics':group_models,
            'limitations':['No material-matched contemporaneous reference exists; material, depth/pose and elapsed time are confounded.',
                          'Lasers were turned off during intervening rotary-axis calibration and on again before gauge captures; continuous thermal drift cannot be inferred.',
                          'Center estimators are descriptive alternatives, not independent physical center truth. No estimator selected for lower 3D error.',
                          'Profile summaries use image-quality accepted samples and pre-existing lettering regions; common valid samples are used across alternative centers.',
                          'Per-setup planes use only original fit roles, fewer depth/pose constraints; far-group predictions at gauge depth are extrapolations. No activation or geometry overwrite.']}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (output/'profile_descriptors.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    for path,digest in protocol['frozen_original_files'].items():checked(path,digest)
    for item in gp['inputs'].values():checked(item['path'],item['sha256'])
    print(json.dumps({'gap_summary':gap_summary,'setup_models':group_models,'shape_shift_means_px':{k:{label:{q:v[q]['mean'] for q in ['area_asymmetry','half_30_offset_px','half_50_offset_px','half_70_offset_px','centroid_offset_px']} for label,v in d.items()} for k,d in distributions.items()}}),flush=True)


if __name__=='__main__':main()
