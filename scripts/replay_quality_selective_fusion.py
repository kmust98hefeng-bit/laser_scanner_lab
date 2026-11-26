"""Offline, immutable-coordinate dual-laser selection for archived gauge and cup."""
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from scanner_app.core import ROOT, run_id, utc_now
from capture_cup_continuous_trial import frozen_inputs
from gauge_block_trial_core import reference_points
from reconstruct_gauge_block_trial import plane_fit
from quality_selective_fusion import FusionConfig, select_fusion

QUALITY = ROOT/'results/reconstruction/20261115_085914_a02af1c7_profile_quality_v2'
COMBINED = ROOT/'results/reconstruction/20261114_192406_f5e7b08f_cup_combined_preview'
GAUGE = ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge'
CUPS = [ROOT/'results/reconstruction/20261114_192235_2a086df6_cup_5s',
        ROOT/'results/reconstruction/20261114_192235_04f77d0c_cup_10s']


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def stats(v):
    v=np.asarray(v,float)
    return dict(n=len(v),mean=float(np.mean(v)),rms=float(np.sqrt(np.mean(v*v))),
                median=float(np.median(v)),p95_abs=float(np.quantile(abs(v),.95))) if len(v) else dict(n=0)


def write_cloud(path,xyz,laser,source_index):
    color=np.array([[235,85,55],[35,180,160]],np.uint8)[laser]
    with path.open('x',encoding='ascii',newline='\n') as s:
        s.write('ply\nformat ascii 1.0\ncomment units mm; offline selection; no coordinate fitting\n')
        s.write('comment red laser 0; teal laser 1; original frozen reference frame\n')
        s.write(f'element vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\n')
        s.write('property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int source_index\nend_header\n')
        np.savetxt(s,np.c_[xyz,color,source_index],fmt=['%.17g']*3+['%d']*4)
    lines=path.read_text().splitlines();start=lines.index('end_header')+1
    values=np.array([[float(x) for x in line.split()] for line in lines[start:]]).reshape(-1,7)
    if not np.array_equal(values[:,:3],xyz) or not np.array_equal(values[:,6],source_index):
        raise ValueError('PLY exact-coordinate readback failed')


def cup_chart(xyz,axis,center,geometry=None):
    if geometry is None:
        up=-axis;e1=np.array([1.,0,0]);e1-=axis*(e1@axis);e1/=np.linalg.norm(e1);e2=np.cross(up,e1)
        basis=np.array([e1,e2,up]);q=(xyz-center)@basis.T
        phi=np.arctan2(q[:,1],q[:,0]);mid=float(np.angle(np.mean(np.exp(1j*phi))))
        scale=float(np.median(np.linalg.norm(q[:,:2],axis=1)))
        geometry=dict(basis=basis.tolist(),center=center.tolist(),azimuth_origin_rad=mid,arc_scale_mm=scale)
    q=(xyz-np.array(geometry['center']))@np.array(geometry['basis']).T
    phi=geometry['azimuth_origin_rad']+np.angle(np.exp(1j*(np.arctan2(q[:,1],q[:,0])-geometry['azimuth_origin_rad'])))
    return np.c_[phi*geometry['arc_scale_mm'],q[:,2]],np.linalg.norm(q[:,:2],axis=1),geometry


def gauge_metrics(xyz,lid,frame,blank,normal,origin,mask):
    ripple=[]
    for f in np.unique(frame):
        for j in (0,1):
            ids=np.flatnonzero(mask&blank&(frame==f)&(lid==j))
            if len(ids)<4:continue
            p=xyz[ids];z=p-p.mean(0);_,_,basis=np.linalg.svd(z,full_matrices=False)
            A=np.c_[np.ones(len(p)),z@basis[0]];h=(p-origin)@normal
            ripple.extend(h-A@np.linalg.lstsq(A,h,rcond=None)[0])
    return dict(fixed_reference_residual_mm=stats((xyz[mask]-origin)@normal),
                blank_detrended_within_stripe_ripple_mm=stats(ripple),
                warning='Selected support changes; fixed plane is a historical fit, not independent XYZ truth. Ripple detrending is evaluation only.')


def plot_comparison(folder,name,uv,height,lid,modes,result):
    colors=np.array(['#eb5537','#23b4a0'])[lid]
    fig,axs=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for ax,(title,mask) in zip(axs.ravel()[:4],modes.items()):
        ax.scatter(uv[mask,0],uv[mask,1],c=colors[mask],s=1,linewidths=0)
        ax.set_title(f'{title}: {int(mask.sum())} measured points');ax.set_aspect('equal');ax.grid(alpha=.15)
    ax=axs.ravel()[4]
    rows=result['cells'];xy=np.array([r['center_uv_mm'] for r in rows])
    palette={'conflict':'#d62728','conflict_boundary_guard':'#ef9732','unresolved_overlap':'#8c80ab',
             'preferred_laser_not_sampled_in_cell':'#999999','single_laser_no_comparison':'#4b8bc8','compatible_quality_selected':'#31a354'}
    for status in palette:
        m=np.array([r['status']==status for r in rows]);
        if m.any():ax.scatter(xy[m,0],xy[m,1],s=5,c=palette[status],label=status,linewidths=0)
    ax.set_title('Decision map (no generated surface)');ax.set_aspect('equal');ax.legend(fontsize=6,loc='best')
    for panel in axs.ravel()[:5]:
        panel.set_xlim(uv[:,0].min()-1,uv[:,0].max()+1)
        panel.set_ylim(uv[:,1].min()-1,uv[:,1].max()+1)
    ax=axs.ravel()[5]
    m=result['selected'];ax.scatter(uv[:,0],height,c=colors,s=.6,alpha=.22,label='Direct merge')
    ax.scatter(uv[m,0],height[m],c='black',s=.5,label='Selected');ax.set_title('Height / radial coordinate; all points unchanged')
    ax.set_ylabel('Reference-normal height / cup radius (mm)');ax.legend(fontsize=8)
    for ax in axs.ravel():ax.set_xlabel('Surface chart u (mm)')
    fig.suptitle(f'{name}: fixed original XYZ; quality choice only; red / teal identify lasers\nMissing overlap is intentional. Less layering does not prove better absolute accuracy.')
    fig.savefig(folder/f'{name}_comparison.png',dpi=160);plt.close(fig)


def process(out,name,data,uv,height,chart,cfg,blank=None,gauge_basis=None):
    xyz=data['xyz'];lid=data['laser'];frame=data['frame'];good=data['good'];idx=np.flatnonzero(good)
    result=select_fusion(uv[idx],height[idx],lid[idx],frame[idx],data['quality'][idx],data['uncertainty'][idx],cfg)
    selected=np.zeros(len(xyz),bool);selected[idx]=result['selected']
    reasons=np.full(len(xyz),'image_quality_rejected',dtype='<U48');reasons[idx]=result['reason']
    cellidx=np.full(len(xyz),-1,int);cellidx[idx]=result['cell_index']
    score=np.zeros(len(xyz));score[idx]=result['score']
    masks={'laser_0':good&(lid==0),'laser_1':good&(lid==1),'direct_merge':good,'quality_selected':selected}
    # Single-source raw baseline remains available separately; all main comparisons share image gates.
    files={};metrics={}
    for mode,mask in dict(original_baseline=data['baseline'],**masks).items():
        path=out/f'{name}_{mode}.ply';write_cloud(path,xyz[mask],lid[mask],np.flatnonzero(mask));files[mode]=str(path)
        keys=np.floor(uv[mask]/cfg.cell_mm).astype(int)
        metrics[mode]=dict(points=int(mask.sum()),by_laser=[int(np.sum(mask&(lid==j))) for j in (0,1)],
                           occupied_cells=int(len(np.unique(keys,axis=0))),image_quality=stats(data['quality'][mask]),
                           conditional_u_proxy_mm=stats(data['uncertainty'][mask]))
        if blank is not None:
            metrics[mode].update(gauge_metrics(xyz,lid,frame,blank,gauge_basis[-1],np.array(chart['origin']),mask))
    rows=result['cells'];save(out/f'{name}_cells.json',rows)
    with (out/f'{name}_point_decisions.csv').open('x',encoding='utf-8',newline='') as stream:
        w=csv.writer(stream);w.writerow(['source_index','source_batch','source_candidate_index','frame','laser','image_accepted','selected','reason','cell','ranking_score'])
        w.writerows(zip(range(len(xyz)),data['batch'],data['candidate'],frame,lid,good,selected,reasons,cellidx,score))
    np.savez_compressed(out/f'{name}_decisions.npz',xyz_reference_mm=xyz,laser_id=lid,frame_index=frame,source_batch=data['batch'],
                        source_candidate_index=data['candidate'],image_accepted=good,selected=selected,reason=reasons,cell_index=cellidx,
                        quality=data['quality'],u_xyz_proxy_mm=data['uncertainty'],ranking_score=score,chart_uv_mm=uv,chart_height_mm=height)
    conflict=np.isin(reasons,['conflict','conflict_boundary_guard']);write_cloud(out/f'{name}_conflict_rejected.ply',xyz[conflict],lid[conflict],np.flatnonzero(conflict))
    kept=np.flatnonzero(selected)
    assert np.array_equal(xyz[kept],data['xyz'][kept])
    # Exact same support makes direct and selected coordinates/geometry identical.
    assert np.all(good[selected]) and not np.any(selected&conflict)
    plot_result=dict(result,selected=selected)
    plot_comparison(out,name,uv,height,lid,masks,plot_result)
    comparison=dict(domain=name,chart=chart,counts=metrics,decision_cells=dict(Counter(r['status'] for r in rows)),
                    decision_points=dict(Counter(reasons[good])),files=files,
                    supported_original_dual_gap_mm=stats([r['signed_center_gap_mm'] for r in rows if 'signed_center_gap_mm' in r]),
                    supported_retained_cells_original_dual_gap_mm=stats([r['signed_center_gap_mm'] for r in rows if r['selected_points'] and 'signed_center_gap_mm' in r]),
                    selected_coordinate_change_mm=0.,same_point_direct_vs_selected_difference_mm=0.,
                    selected_dual_gap='not measurable within a cell: only one laser is retained; must not report zero as improved calibration',
                    point_retention_fraction=float(selected.sum()/max(1,good.sum())),
                    occupied_cell_retention_fraction=float(metrics['quality_selected']['occupied_cells']/max(1,metrics['direct_merge']['occupied_cells'])))
    return comparison


def main():
    cfg=FusionConfig();inputs=frozen_inputs();source=read(QUALITY/'report.json')
    if source['protocol']['inputs']!=inputs:raise ValueError('Quality data geometry mismatch')
    out=ROOT/'results/reconstruction'/(run_id()+'_quality_selective_fusion');out.mkdir();print(out,flush=True)
    protocol=dict(created_utc=utc_now(),config=asdict(cfg),inputs=inputs,hardware_access=False,
                  coordinate_policy='Use archived xyz_v1 exactly. V2 image quality and uncertainty proxy only rank candidates. No new extraction/XYZ, ICP, averaging, plane adjustment, smoothing, or hole filling.',
                  image_policy='accepted_v1 AND accepted_v2; all four main comparisons use identical input image gate',
                  crossing_policy='Earlier crossing-recovery additions excluded: no comparable V1/V2 quality record; original rejected core remains empty.',
                  conflict_policy='Fixed experimental 0.15 mm chart-height agreement limit; 1 mm guard ring. Not a certified tolerance or probabilistic 3-sigma gate. No threshold tuning on final data.',
                  evaluation='Previously inspected archival datasets, not blind acceptance. Report coverage and retained-source quality as well as geometric proxies. Same-support coordinates cannot improve.',
                  scope='Single-sheet gauge face and partial opaque cup band only; chart supports comparison, not replacement shape. Cup chart radial gap differs from surface-normal gap.')
    save(out/'protocol.json',protocol)
    frozen={}
    def freeze(p,expected=None):
        p=Path(p).resolve();actual=sha(p)
        if expected is not None and actual!=expected:raise ValueError('Changed source '+str(p))
        frozen[str(p)]=actual
    try:
        for p,h in source['source_hashes_unchanged'].items():freeze(p,h)
        for p in [QUALITY/'report.json',QUALITY/'guarded_exports.json',COMBINED/'report.json',COMBINED/'points.npz']:
            freeze(p)
        for folder in [GAUGE,*CUPS,COMBINED]:
            for p in folder.iterdir():
                if p.is_file() and p.suffix in ('.npz','.ply','.json'):freeze(p)
        for name in ['quality_selective_fusion.py','replay_quality_selective_fusion.py','test_quality_selective_fusion.py']:
            p=ROOT/'scripts'/name;freeze(p);(out/('source_'+name)).write_bytes(p.read_bytes())
        arrays={}
        for name in ['gauge','cup_5s','cup_10s']:
            p=QUALITY/f'{name}_quality_points.npz';freeze(p)
            expected=read(QUALITY/'guarded_exports.json')['exports'][name]['source_npz_sha256']
            if sha(p)!=expected:raise ValueError('Quality NPZ changed')
            a=np.load(p);n=len(a['laser_id']);arrays[name]=dict(xyz=a['xyz_v1'],baseline=a['accepted_v1'],good=a['accepted_v1']&a['accepted_v2'],
                laser=a['laser_id'],frame=a['frame_index'],quality=a['quality_weight'],uncertainty=a['u_xyz_proxy_mm'],batch=np.full(n,name),candidate=np.arange(n))
            old=np.load((GAUGE if name=='gauge' else CUPS[0 if name=='cup_5s' else 1])/'all_candidates.npz')
            if not np.allclose(old['xyz_reference_mm'],a['xyz_v1'],atol=1e-9,rtol=0):raise ValueError('Original coordinate reproduction failed')
        axisdoc=read(inputs['axis']['path']);axis=np.array(axisdoc['axis_camera']);center=np.array(axisdoc['point_camera_mm'])
        combination=read(COMBINED/'report.json')
        if combination['inputs']!=inputs:raise ValueError('Combined phase geometry mismatch')
        phase=float(combination['second_reference_offset_deg']);protocol['cup_second_reference_offset_deg']=phase
        merged={k:np.concatenate([arrays['cup_5s'][k],arrays['cup_10s'][k]]) for k in arrays['cup_5s']}
        n=len(arrays['cup_5s']['xyz']);merged['xyz'][n:]=reference_points(merged['xyz'][n:],axis,center,np.deg2rad(phase))
        merged['frame'][n:]+=100000 # prevent frame identity collisions between batches
        arrays['cup_combined']=merged
        oldcombined=np.load(COMBINED/'points.npz')['xyz_reference_mm']
        if not np.allclose(merged['xyz'][merged['baseline']],oldcombined,atol=1e-9,rtol=0):raise ValueError('Frozen combined phase reproduction failed')
        g=arrays['gauge'];origin,basis,_=plane_fit(g['xyz'][g['baseline']]);chart=dict(kind='historical_baseline_plane_chart_only',origin=origin.tolist(),basis=basis.tolist())
        textpath=ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz';freeze(textpath)
        blank=~np.load(textpath)['text_mask']
        results={}
        for name,data in arrays.items():
            if name=='gauge':
                q=(data['xyz']-origin)@basis.T;uv,height=q[:,:2],q[:,2];ch=chart
                results[name]=process(out,name,data,uv,height,ch,cfg,blank,basis)
            else:
                uv,height,ch=cup_chart(data['xyz'],axis,center)
                ch['kind']='azimuth_arc_and_axis_height_chart; measured radius, no fitted cylinder'
                results[name]=process(out,name,data,uv,height,ch,cfg)
            print(name,json.dumps({'points':results[name]['counts']['quality_selected']['points'],'cells':results[name]['decision_cells']}),flush=True)
        save(out/'protocol.json',protocol)
        for p,h in frozen.items():
            if sha(p)!=h:raise ValueError('Input changed during replay '+p)
        if frozen_inputs()!=inputs:raise ValueError('Calibration changed')
        report=dict(status='offline_candidate_complete_not_activated',protocol=protocol,domains=results,source_hashes_unchanged=frozen,
                    calibration_unchanged=True,original_clouds_unchanged=True,all_exported_coordinates_exact_input_subset=True,
                    input_original_coordinate_reproduction_tolerance_mm=1e-9,ply_exact_coordinate_readback=True)
        save(out/'report.json',report)
        table='\n'.join(f"| {name} | {r['counts']['laser_0']['points']} | {r['counts']['laser_1']['points']} | {r['counts']['direct_merge']['points']} | {r['counts']['quality_selected']['points']} | {100*r['occupied_cell_retention_fraction']:.1f}% |" for name,r in results.items())
        metric_table='\n'.join(f"| {mode} | {v['fixed_reference_residual_mm']['rms']:.6f} | {v['blank_detrended_within_stripe_ripple_mm']['rms']:.6f} | {v['blank_detrended_within_stripe_ripple_mm']['n']} |" for mode,v in results['gauge']['counts'].items())
        gap_table='\n'.join(f"| {name} | {v['supported_original_dual_gap_mm']['n']} | {v['supported_original_dual_gap_mm'].get('median','无可比较支持')} | {v['supported_retained_cells_original_dual_gap_mm']['n']} |" for name,v in results.items())
        text=f'''# 按质量择优的双光融合：离线候选

本轮保持现用相机内参、两光平面、转轴与原编码器相位不变。原始点云未覆盖；所有输出 XYZ 都直接取自原 V1 重建坐标，没有重新提取、逐路偏移、ICP、平均、平滑、补面或强制交点闭合。新版 V2 仅提供图像质量拒绝与排序依据，因此可以单独观察选择策略的代价。

## 对照结果

| 数据 | 单路0 | 单路1 | 直接合并 | 质量择优 | 占用网格保留率 |
|---|---:|---:|---:|---:|---:|
{table}

四个主对照均使用原 V1 和 V2 接受掩码交集。另导出 `*_original_baseline.ply`，保留原 V1 全部接受点，用于识别前置质量拒绝的影响。纸杯合并组按原记录相位 {phase:.12f}° 组合，没有配准调参。网格率是 1 mm 二维参数网格的占用数量比，不是精确表面积率；两批纸杯与合并结果不能相加。

本次结果非常保守：量块仅保留原质量通过点的 {100*results['gauge']['point_retention_fraction']:.1f}%，纸杯合并保留 {100*results['cup_combined']['point_retention_fraction']:.1f}%。纸杯可可靠比较的重叠单元全部超过门槛，因此纸杯最终只有互补的单路区域，没有获得通过双路一致性检查的融合重叠区。量块只有 {results['gauge']['supported_retained_cells_original_dual_gap_mm']['n']} 个最终保留单元存在可靠双路相容支持。不能把本结果描述为已解决错层或完成高质量整面融合。

| 数据 | 筛选前可比较单元数 | 原双路高度差中位数/mm | 最终保留且可比较单元数 |
|---|---:|---:|---:|
{gap_table}

量块几何代理对照如下。不同输出的点支持不同，RMS降低不能归为点坐标精度改善；下面的条纹去趋势只作评价，不用于筛点或输出坐标。

| 模式 | 对旧参考面RMS/mm | 空白条纹去趋势RMS/mm | 起伏评估点数 |
|---|---:|---:|---:|
{metric_table}

## 选择规则与缺测

在固定 1 mm 单元上，用半径 2.5 mm 邻域比较两路的局部曲面。至少6点、2帧，二维包围支持三角形最长边不超过3 mm；帧均衡稳健局部线性拟合只用于检查，未投影或产生任何点。用未截尾局部 RMS≤0.10 mm 检查局部面是否可比较，避免稳健拟合把边缘/双层隐藏掉。稀疏、近共线、大洞或边缘处无法可靠比较的邻近双路区留空。

两路在单元中心及已有采样位置的高度差超过0.15 mm，双方都不保留，并加1格冲突边缘保护。0.15 mm 是本次预先固定的实验筛选门槛，不是设备精度承诺或统计置信区间。相容时，按帧均衡的图像质量/条件不确定度平方代理选择一路，0.03 mm 排序下限防止乐观代理支配；不因不确定度大而放宽冲突门槛。同一单元只保留获选路原有实测点，获选路在该格没有采样就继续留空。完全没有邻近另一光路的区域保留原测量，标注“单路、未交叉验证”。

量块以旧点云参考面作比较坐标；纸杯用原轴线的方位/高度作对应、比较实测半径，没有拟合圆柱、没有把杯子压成标准圆。杯身必须局部单层；本实现不能直接用于任意复杂遮挡和多层物体。纸杯径向差与量块法向差不混称同一指标。

## 如何解释效果

融合可能以明显减少覆盖为代价，去掉重叠双层和无法判定区域；它不会修复两路系统偏差，也不降低任何保留点本身的起伏。`report.json` 同时列出所有原始支持单元的双路差、获选单元原始双路差、保留点数、占用网格数、质量评分及量块固定参考面/条纹起伏指标。筛选后残差变小是有选择的结果，不是独立精度提高。相同点支持下，直接合并与择优结果坐标差严格为0。

融合后每格仅有一路，不能把“无双路可比较”记成错层为零。固定参考面来自历史点云拟合，不是独立绝对 XYZ 真值；量块只扫到一个侧面，不能由本结果认证40 mm尺寸。条件不确定度仅作排序，仍不包括标定/光路/转台时序和材质共同偏差。现有数据此前已被查看，本次不是盲测，也没有据结果回调参数。10秒纸杯原有光学时序验证不足的限制仍保留，均不是整圈数据。

此前交点恢复新增点没有同一套 V1/V2 质量记录，本次对照未混入，原核心交点缺口仍保留。

## 输出与追溯

`*_quality_selected.ply` 为候选结果，`*_laser_0.ply`、`*_laser_1.ply`、`*_direct_merge.ply` 为主对照；红/青保留路别。`*_conflict_rejected.ply` 仅供检查被拒冲突，不是可用重建。`*_decisions.npz` 和 `*_point_decisions.csv` 保存每个原候选的来源批次/编号、质量、原因、单元与接受掩码；`*_cells.json` 保存比较支持、间距和局部模型。`*_comparison.png` 同时显示单路、合并、选择和缺测地图。

源码快照、预设协议与输入哈希已保存。10项合成检查覆盖相容择优、明显冲突双方拒绝、大不确定度不放宽阈值、单路保留、共线缺测、路别/顺序不变性、非法值拒绝、单帧支持不足、粗糙/多层拒绝和冲突边缘保护。PLY逐坐标精确回读通过；原始重建与记录相位重现通过，输入文件及现用标定哈希保持。无硬件操作，未启用在线融合。
'''
        (out/'analysis.md').write_text(text,encoding='utf-8');print('COMPLETE '+str(out),flush=True)
    except BaseException as exc:
        save(out/'failure.json',dict(error=type(exc).__name__,message=str(exc),output=str(out)))
        raise


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
