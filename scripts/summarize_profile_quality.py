"""Summarize frozen quality replay and repeat validation; no geometry changes."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('repeats', type=Path)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text(encoding='utf-8'))
    repeats = json.loads(args.repeats.read_text(encoding='utf-8'))
    domains = replay['domains']
    surface = domains['gauge']['surface_comparison']
    summary = repeats['summary']
    rows = []
    def pair(label, a, b):
        rows.append((label, a, b))
    pair('量块空白区去趋势起伏 RMS / mm', *[surface[m]['outside_text_ripple_mm']['rms'] for m in ('v1_common','v2_common')])
    pair('量块固定参考面残差 RMS / mm', *[surface[m]['fixed_reference_plane_mm']['rms'] for m in ('v1_common','v2_common')])
    pair('量块两路拟合面中心间距 / mm', *[surface[m]['outside_text_channel_separation_mm'] for m in ('v1_common','v2_common')])
    for domain, label in [('gauge','量块'),('cup_5s','纸杯 5 秒'),('cup_10s','纸杯 10 秒')]:
        cross = domains[domain]['crossings']['evaluation']
        pair(label+' 同射线负路减正路深度差均值 / mm', *[cross[m]['mean'] for m in ('v1_common','v2_common')])
    pair('棋盘 5 姿态留出同射线差 RMS / mm', *[domains['checkerboard']['crossings']['holdout'][m]['rms'] for m in ('v1_common','v2_common')])
    pair('17 站静态重复中心 RMS / px', *[summary[m]['center_px']['rms'] for m in ('v1','v2')])
    pair('17 站静态重复法向 RMS / mm', *[summary[m]['normal_mm']['rms'] for m in ('v1','v2')])
    table = '\n'.join(f'| {label} | {a:.6f} | {b:.6f} |' for label,a,b in rows)
    folder = args.replay.parent
    text = f'''# 光条质量改进离线验证（2026-11-15）

新增自适应宽度、局部法线、线性/二次背景选择、多峰/不对称/印刷或反射边缘/低信噪比检测，逐点保存拒绝原因、质量权重与条件三维不确定度。原在线提取及现用相机内参、双光平面、转轴均未修改；新方法仍为实验候选。

结果是小幅降低局部起伏，没有消除双光错层。量块相同 4344 个空白支持点的去趋势 RMS 从 0.068460 降至 0.065620 mm（约 4.15%）；静态重复法向 RMS 约改善 0.92%。这不足以证明绝对精度提升，不能通过重拟合面、平滑或删掉已知误差来宣布成功。

## 同点比较

| 指标 | V1 | V2 |
| --- | ---: | ---: |
{table}

固定原标定，回放 {replay['raw_images_verified']} 张原图；分别包含 22 张棋盘、17 张量块、46+91 张纸杯代表帧。另核验 17 站 × 3 张共 {repeats['raw_images_verified']} 张静态量块原图，其中代表帧与前一回放重叠。重复性比较要求两种方法在三帧均接受且位于既有空白掩码，12999 个残差来自 4333 个位置；相邻点及同帧残差相关，不视作独立样本。上述不同对象的指标不可混作同一个误差定义。

棋盘法向残差也没有改善：留出正路 0.346909→0.359429 mm，负路 0.250407→0.251934 mm。这是固定 PnP 板面与重建点的差，不是激光平面入射残差，也不是独立绝对 XYZ 真值。

## 原有质量拒绝仍需保留

V2 灵活背景拟合重新接纳了一些 V1 拒绝的点。若全部接纳，量块固定参考面 RMS 从原 V1 全点 0.161733 恶化至 V2 全点 0.202567 mm。实验原始输出与完整失败记录保留，同时另存 `*_quality_guarded.ply` / `*_quality_guarded.npz`，使用 V1 与 V2 接受掩码的交集；拒绝位置仍保留候选记录且融合权重为零。量块、纸杯 5 秒、纸杯 10 秒分别保留 5378、6889、13295 点，未覆盖原 PLY。没有融合、补洞、ICP 或表面平滑。

## 不确定度不能当总精度

输出分别保存中心随机标准误、背景/窗口敏感性代理，经固定几何的中心方向数值导数传播到 XYZ，得到条件秩一协方差。模型敏感性不是经过验证的系统误差上界，未覆盖内参、板面、光面、转轴、时序及共享材质偏差。三帧重复检验中，V2 标准化残差 RMS 为 {summary['v2']['standardized_proxy']['rms']:.3f}，代理 ±2σ 覆盖率仅 {100*summary['v2']['proxy_two_sigma_coverage']:.2f}%（V1 为 {100*summary['v1']['proxy_two_sigma_coverage']:.2f}%），说明当前代理仍偏乐观，不能称为 95% 置信区间。未根据这组评估数据回调权重或阈值；导出的融合权重仅为实验建议，尚未投入在线融合。

## 待摆板后完成的验证

用户目前尚未摆好标定板，故未拍新图、未转台。已实现静态检查与固定曝光阶梯入口：8000→2000→4000→8000→12000→16000→8000 µs，每档 1 张过渡图加 5 张测量图；同时比较重复 8 ms 的角点/光条位移和同点中心随曝光改变，不能只看亮度。该入口仅控制相机，结束恢复既有 8 ms/0 dB 与原 GammaEnable；实机设置恢复仍待验证。板面与相机/双光固定，棋盘印刷仍非均匀反射。单一板姿态不能建立全体积精度。

GUI 的自动流程及 MCP 已接入上述检查、分析和回放入口，采集/求解/验证分别记录，不以执行完成自动判为精度通过。当前板未摆好的状态保留。

## 可追溯文件

- `report.json`：全部分组/同点/全点数值和原始输入哈希。
- `profile_quality.json`：逐点截面拟合、拒绝/警告及条件不确定度。
- `guarded_exports.json`：保守掩码、PLY/NPZ 路径和原始报告哈希。
- 静态重复报告：`{args.repeats.resolve().as_posix()}`。
- `comparison.png`：同点起伏、重复性及双光差的固定标定对照。
'''
    (folder/'analysis.md').write_text(text, encoding='utf-8')
    fig, axes = plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    panels = [(['Blank ripple','Static repeats'], [rows[0][1],rows[8][1]],[rows[0][2],rows[8][2]],'Local RMS (mm)'),
              (['Gauge','Cup 5s','Cup 10s'], [abs(rows[i][1]) for i in (3,4,5)],[abs(rows[i][2]) for i in (3,4,5)],'Absolute dual-laser mean gap (mm)'),
              (['Fixed plane','Board holdout'],[rows[1][1],rows[6][1]],[rows[1][2],rows[6][2]],'Residual RMS (mm)')]
    for ax,(labels,a,b,title) in zip(axes,panels):
        x=list(range(len(labels)));ax.bar([v-.18 for v in x],a,.36,label='V1',color='#4361a8');ax.bar([v+.18 for v in x],b,.36,label='V2',color='#df9141')
        ax.set_xticks(x,labels);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for pos,val in zip([v-.18 for v in x],a):ax.text(pos,val,f'{val:.4f}',ha='center',va='bottom',fontsize=8)
        for pos,val in zip([v+.18 for v in x],b):ax.text(pos,val,f'{val:.4f}',ha='center',va='bottom',fontsize=8)
        ax.set_ylim(0,max(a+b)*1.22)
    axes[0].legend();fig.suptitle('Same-point comparison; original calibration fixed; experimental centers',fontsize=12)
    fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
    print(folder/'analysis.md')


if __name__=='__main__':main()
