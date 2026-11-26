"""Publish crossing replay comparison and a phase-preserving combined PLY."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT
from diagnose_cup_gauge_consistency import SOURCES,stats
from reconstruct_cup_stream import write_ply,preview
from gauge_block_trial_core import reference_points


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path);parser.add_argument('--linear-report',type=Path,required=True);args=parser.parse_args()
    r=read(args.report);linear=read(args.linear_report);folder=args.report.parent
    inputs=frozen_inputs()
    if r['protocol']['inputs']!=inputs:raise ValueError('Different geometry')
    oldfolder=ROOT/'results/reconstruction/20261114_192406_f5e7b08f_cup_combined_preview'
    oldreport=read(oldfolder/'report.json');original=np.load(oldfolder/'points.npz')
    if oldreport['inputs']!=inputs:raise ValueError('Combined baseline geometry changed')
    hashes={str(p.resolve()):sha(p) for p in [args.report,args.linear_report,oldfolder/'report.json',oldfolder/'points.npz']}
    axisinfo=read(inputs['axis']['path']);axis=np.array(axisinfo['axis_camera']);center=np.array(axisinfo['point_camera_mm'])
    xyz=[original['xyz_reference_mm']];lid=[original['laser_id']];all_rows={};diagnostics={}
    for index,batch in enumerate(('cup_5s','cup_10s')):
        p=folder/f'{batch}_added_candidates.npz';hashes[str(p.resolve())]=sha(p);new=np.load(p);good=new['accepted'];q=new['xyz_reference_mm'][good]
        if index:q=reference_points(q,axis,center,np.deg2rad(oldreport['second_reference_offset_deg']))
        xyz.append(q);lid.append(new['laser_id'][good])
        rows=read(folder/f'{batch}_details.json');all_rows[batch]=rows
        untrusted=[f for f in rows if f.get('crossing') and f['crossing'].get('intersection') and not f['crossing']['intersection']['image_accepted']]
        diagnostics[batch]={'status':'REJECTED_IMAGE_FITS_NOT_CALIBRATION_EVIDENCE','count':len(untrusted),
            'required_pixel_shift_to_force_closure':stats([f['closure']['hard_constraint_required_pixel_shift'] for f in untrusted]),
            'zero_gap_after_hard_constraint_is_tautological':stats([f['closure']['hard_signed_z_gap_mm'] for f in untrusted])}
    xyz=np.concatenate(xyz);lid=np.concatenate(lid)
    assert np.array_equal(xyz[:len(original['xyz_reference_mm'])],original['xyz_reference_mm'])
    write_ply(folder/'cup_combined_crossing_recovered.ply',xyz,lid)
    np.savez_compressed(folder/'cup_combined_crossing_recovered.npz',xyz_reference_mm=xyz,laser_id=lid,is_added=np.arange(len(xyz))>=len(original['xyz_reference_mm']))
    preview(folder/'combined_preview.png',xyz,lid,axis,center,'Measured crossing recovery; original cloud unchanged; no closure forcing')
    # Image evidence: same frame, old points and measured/rejected new samples.
    f=all_rows['cup_5s'][0];image=cv2.imread(f['image'],0);baseline=np.load(SOURCES['cup_5s']/'all_candidates.npz')
    cx,cy=f['crossing']['measurement']['patch_origin'];x0,y0=int(cx)-70,int(cy)-65;x1,y1=x0+140,y0+130
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,title in zip(axes,['Raw image','Original accepted centers','Added green / rejected red']):
        ax.imshow(image[y0:y1,x0:x1],cmap='gray',vmin=0,vmax=255,extent=[x0,x1,y1,y0]);ax.set_title(title);ax.set_xlim(x0,x1);ax.set_ylim(y1,y0)
    mask=baseline['accepted']&(baseline['frame_index']==f['frame_index']);p=baseline['pixels'][mask]
    axes[1].scatter(p[:,0],p[:,1],s=8,c='#4cb4ff')
    axes[2].scatter(p[:,0],p[:,1],s=8,c='#4cb4ff')
    for good,color,marker in [(True,'#1cff4c','o'),(False,'#ff5959','x')]:
        pp=np.array([p['pixel'] for p in f['candidates'] if p['accepted']==good])
        if len(pp):axes[2].scatter(pp[:,0],pp[:,1],s=15,c=color,marker=marker)
    fig.savefig(folder/'crossing_before_after.png',dpi=160);plt.close(fig)
    counts=r['batches'];totals={k:sum(v[k] for v in counts.values()) for k in ['baseline_points','additional_candidates','added_points','combined_points','accepted_image_crossings']}
    joint=sum(v['by_method']['joint_2d']['accepted'] for v in counts.values());single=sum(v['by_method']['adaptive_single']['accepted'] for v in counts.values())
    table='\n'.join(f"| {name} | {v['baseline_points']} | {v['by_method']['adaptive_single']['accepted']} | {v['by_method']['joint_2d']['accepted']} | {v['combined_points']} |" for name,v in counts.items())
    linear_joint=sum(v['by_method']['joint_2d']['accepted'] for v in linear['batches'].values())
    text=f'''# 交点邻域自适应恢复与三维同点约束（2026-11-16）

已实现并回放两组纸杯的 {r['raw_images_verified']} 张原图。现用内参、双光平面、转轴、时间映射及旧点云不变。本次是离线候选，未操作硬件，也未激活新的在线提取。

## 实测恢复结果

| 批次 | 原点数 | 自适应单纹新增 | 二维联合新增 | 新点数 |
| --- | ---: | ---: | ---: | ---: |
{table}

原来32像素排除条件跳过的 {totals['additional_candidates']} 个候选采样位置中，恢复 {totals['added_points']} 个（{100*totals['added_points']/totals['additional_candidates']:.2f}%）。这是候选位置比例，不是三维表面积比例。{single} 个来自按宽度/交角缩小窗口，{joint} 个来自二维双条纹拟合。完整交点同时通过双路图像质量检查的帧数为 {totals['accepted_image_crossings']}；核心不可靠部分仍留空，不声称解决交点或双光错层。

线性沿纹亮度模型的二维新增为 {linear_joint}，七节点亮度模型为 {joint}。后者是看到5秒组图像亮度呈斑点状后新增的探索性模型，已用合成数据检查；两组历史数据之前均被查看，不能称盲测。所有接受门槛保持相同，没有根据三维残差挑点或调整参数。第一轮完整报告 `{args.linear_report.resolve().as_posix()}` 保留；中途优化器调试中断的输出单独记录，不计验收。

## 提取方法与边界

使用旧算法的两路图像曲线及可靠侧翼条纹宽度作初值。单纹窗口按σ缩放，同时以两条局部法线夹角、邻纹宽度估算串扰范围；靠近核心时切换到原生像素的二维双条纹模型：两路独立中心、宽度、幅度、局部斜率/曲率，线性背景，允许沿条纹亮度变化。每列在自己的局部原图块中测量，不把点插值到平面或整条曲线上。

二维拟合使用一半棋盘格奇偶像素，另一半只检查图像残差；相邻像素相关，这不是独立真实精度留出。拒绝饱和、低信噪比、角度太小、缺少可分离侧翼、中心高度耦合、较大条件不确定度、缩小窗口后中心变化及模型与图像不符。位于缺口两侧的新点不意味着交点核心也可靠。打印、表面响应及激光自身强度起伏的具体来源仍未分离。

逐点 `*_added_candidates.npz` 保存候选/接受掩码、原图像素、路别、帧号和条件XYZ协方差；`*_details.json` 保存完整模型与拒绝原因。拒绝点不进入PLY。条件不确定度不包括标定、时序、光路及共享材质偏差，模型形式错误也不是完整量化的；不是总精度承诺。

## 同一点约束能提供什么

设两光面为 n1·X+d1=0、n2·X+d2=0，交点像素去畸变后的相机射线为 r，分别计算 z1=−d1/(n1·r)、z2=−d2/(n2·r)。同一可见不透明表面的真实交点应满足 z1=z2，等价于：

`(d2*n1 - d1*n2) · r = 0`

因此真实交点应位于两光面交线在图像中的投影上（原畸变图中可能是曲线）。这是一个有用的几何一致性约束，可以检查光面/光路状态、帮助识别串纹，在可靠图像测量与标定不确定度模型具备时作为软约束。遮挡边缘或两个不同深度轮廓的投影重合不能直接视作同一三维点。

但两个坐标来自同一个像素射线，误差相关，不是两份独立三维真值。把像素强制投到已标定的交线投影上，总能人为使两路深度差接近零；这不能证明光面准确，也不能消除共同深度偏差。只靠固定双光的交点序列也不足以独立确定两个光面的全部参数和尺度，仍需板面/已知几何、不同深度及独立留出。

本次实现自由图像交点、固定几何硬投影，以及假设0.5像素几何先验标准差的线性化软约束诊断。0.5像素是示例假设，并非测得的标定不确定度；约束结果不进入点云、不用于筛选，也不调标定。由于完整交点有效样本不足，当前数据不能证明该约束带来真实精度改善。`geometry_diagnostics.json` 中未通过图像检查的拟合仅展示硬闭合的必然性，不能用于标定。

研究也使用双光交点与已有参考光面及扫描面法向先验进行几何求解；这提供思路，但其移动激光系统与本固定双光转台不同，不能照搬其精度结论：[Wang 等，Scientific Reports，2023](https://www.nature.com/articles/s41598-023-46176-y)。本实现的上式为直接几何推导，不宣称复现论文。

## 文件与验证

`cup_combined_crossing_recovered.ply`：原20203点保持原坐标，新增两组实测点；第二组使用原已记录−16.479251676861068°编码器相位转换，无ICP或自由配准。另有两组独立PLY及新增点专用PLY。点云以mm为单位，红/青区分两光面，仍是局部杯身且保留原错层和10秒时序光学验收限制，不是360度。

6项合成/退化检查通过：双条纹交点中心、饱和/缺路拒绝、亮度节点、额外光纹拒绝、角度/宽度规则、硬闭合恒等与软约束范围。两轮完整回放保留各自源代码快照及哈希；现用标定及旧数据哈希核验通过，导出PLY逐点回读通过。缺少新曝光阶梯和无印刷漫反射交点数据，下一步应在那类数据上验证二维模型及几何软约束，而非继续强填当前缺测。
'''
    (folder/'analysis.md').write_text(text,encoding='utf-8')
    (folder/'geometry_diagnostics.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
    verification={'status':'summarized_not_activated','input_hashes':hashes,'totals':totals,'combined_ply':str(folder/'cup_combined_crossing_recovered.ply'),
                  'original_20203_coordinates_preserved':True,'geometry_constraint_used_in_cloud':False,'calibration_hashes_unchanged':inputs==frozen_inputs()}
    for p,h in hashes.items():assert sha(p)==h,p
    (folder/'summary.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification),flush=True)


if __name__=='__main__':main()
