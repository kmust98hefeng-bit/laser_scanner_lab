"""Conservative dual-laser selection. Fits diagnose support; output XYZ is untouched.

Input chart coordinates must describe one visible surface sheet. This is not a
generic registration/meshing algorithm. Uncertainty proxies rank image quality,
never enlarge the geometric agreement threshold or certify absolute accuracy.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.spatial import cKDTree, Delaunay, QhullError


@dataclass(frozen=True)
class FusionConfig:
    cell_mm: float = 1.0
    neighborhood_mm: float = 2.5
    max_support_edge_mm: float = 3.0
    min_neighbors: int = 6
    min_frames: int = 2
    max_neighbors: int = 100
    max_condition: float = 30.0
    max_local_rms_mm: float = 0.10
    agreement_mm: float = 0.15
    huber_mm: float = 0.05
    ranking_u_floor_mm: float = 0.03
    conflict_halo_cells: int = 1


def image_score(quality, uncertainty, cfg):
    return quality / np.maximum(uncertainty, cfg.ranking_u_floor_mm)**2


class LocalBranch:
    def __init__(self, uv, height, frame, score, cfg):
        self.uv, self.z, self.frame, self.score, self.cfg = uv, height, frame, score, cfg
        self.tree = cKDTree(uv) if len(uv) else None
        try:
            self.tri = Delaunay(uv) if len(uv) >= 3 else None
        except QhullError:
            self.tri = None

    def at(self, point):
        cfg = self.cfg
        result = dict(supported=False, nearby=False, reason='no_opposite_measurements')
        if self.tree is None:
            return result
        ids = np.asarray(self.tree.query_ball_point(point, cfg.neighborhood_mm), int)
        result['nearby'] = bool(len(ids))
        result['neighbors'] = int(len(ids))
        if self.tri is None:
            result['reason'] = 'no_2d_support'
            return result
        simplex = int(self.tri.find_simplex(point))
        if simplex < 0:
            result['reason'] = 'outside_measured_hull'
            return result
        vertices = self.uv[self.tri.simplices[simplex]]
        edge = float(max(np.linalg.norm(vertices[i]-vertices[(i+1)%3]) for i in range(3)))
        result['support_edge_mm'] = edge
        if edge > cfg.max_support_edge_mm:
            result['reason'] = 'large_support_hole'
            return result
        if len(ids) > cfg.max_neighbors:
            ids = ids[np.argsort(np.linalg.norm(self.uv[ids]-point, axis=1))[:cfg.max_neighbors]]
        if len(ids) < cfg.min_neighbors or len(np.unique(self.frame[ids])) < cfg.min_frames:
            result['reason'] = 'insufficient_spatial_or_frame_support'
            return result
        d = self.uv[ids]-point
        A = np.c_[np.ones(len(ids)), d]
        condition = float(np.linalg.cond(A))
        result['condition'] = condition
        if condition > cfg.max_condition:
            result['reason'] = 'nearly_collinear_support'
            return result
        # Equal total influence per frame, and image quality within each frame.
        w = self.score[ids].copy()
        for f in np.unique(self.frame[ids]):
            mask = self.frame[ids] == f
            w[mask] /= np.sum(w[mask])
        base = w.copy()
        beta = np.zeros(3)
        for _ in range(5):
            beta = np.linalg.lstsq(A*np.sqrt(w[:,None]), self.z[ids]*np.sqrt(w), rcond=None)[0]
            residual = self.z[ids]-A@beta
            w = base*np.minimum(1., cfg.huber_mm/np.maximum(np.abs(residual), 1e-12))
        # Untrimmed RMS: robust fit must not hide edges or two sheets.
        rms = float(np.sqrt(np.mean(residual**2)))
        quality = float(np.median([np.median(self.score[ids][self.frame[ids]==f])
                                   for f in np.unique(self.frame[ids])]))
        result.update(beta=beta.tolist(), rms_mm=rms, score=quality)
        if rms > cfg.max_local_rms_mm:
            result['reason'] = 'locally_unresolved_surface'
            return result
        result.update(supported=True, reason='supported')
        return result


def select_fusion(uv, height, laser, frame, quality, uncertainty, cfg=FusionConfig()):
    uv, height = np.asarray(uv, float), np.asarray(height, float)
    laser, frame = np.asarray(laser, int), np.asarray(frame, int)
    quality, uncertainty = np.asarray(quality, float), np.asarray(uncertainty, float)
    n = len(uv)
    if uv.shape != (n,2) or any(len(a)!=n for a in (height,laser,frame,quality,uncertainty)):
        raise ValueError('Inconsistent candidate arrays')
    if not np.all(np.isfinite(np.c_[uv,height,quality,uncertainty])) or np.any(quality<=0) or np.any(uncertainty<0):
        raise ValueError('Nonfinite or invalid accepted image measurement')
    if not np.all(np.isin(laser,[0,1])):
        raise ValueError('Unknown laser identity')
    scores = image_score(quality, uncertainty, cfg)
    bins = np.floor(uv/cfg.cell_mm).astype(np.int64)
    keys, inverse = np.unique(bins, axis=0, return_inverse=True)
    groups = [[] for _ in keys]
    for i,k in enumerate(inverse):
        groups[k].append(i)
    branches = [LocalBranch(uv[laser==j],height[laser==j],frame[laser==j],scores[laser==j],cfg) for j in (0,1)]
    rows, selected = [], np.zeros(n,bool)
    reasons = np.full(n,'unresolved_overlap',dtype='<U48')
    for k,(key,ids) in enumerate(zip(keys,groups)):
        ids=np.asarray(ids,int); center=(key+.5)*cfg.cell_mm
        local=[b.at(center) for b in branches]
        present=np.unique(laser[ids])
        row=dict(cell_id=k,cell_key=key.tolist(),center_uv_mm=center.tolist(),input_points=len(ids),
                 branch=local,status='unresolved_overlap',selected_laser=None)
        if all(v['supported'] for v in local):
            delta=np.array(local[1]['beta'])-np.array(local[0]['beta'])
            # Test full occupied footprint, not only the cell center.
            differences=np.c_[np.ones(len(ids)),uv[ids]-center]@delta
            gap=float(max(np.max(np.abs(differences)),abs(delta[0])))
            row.update(signed_center_gap_mm=float(delta[0]),max_footprint_gap_mm=gap)
            if gap > cfg.agreement_mm:
                row['status']='conflict'
            else:
                winner=int(local[1]['score'] > local[0]['score'])
                row.update(status='compatible_quality_selected',selected_laser=winner)
                keep=ids[laser[ids]==winner]
                selected[keep]=True
                reasons[ids]='compatible_other_laser_not_selected'
                reasons[keep]='compatible_quality_selected'
                if not len(keep):
                    row['status']='preferred_laser_not_sampled_in_cell'
        elif len(present)==1 and not local[1-int(present[0])]['nearby']:
            row.update(status='single_laser_no_comparison',selected_laser=int(present[0]))
            selected[ids]=True
            reasons[ids]=row['status']
        if row['status']=='conflict':
            reasons[ids]='conflict'
        rows.append(row)
    # Conservative guard around a conflict: no checkerboard switching at a seam.
    conflicts={tuple(r['cell_key']) for r in rows if r['status']=='conflict'}
    h=cfg.conflict_halo_cells
    for r,ids in zip(rows,groups):
        x,y=r['cell_key']
        if r['status']!='conflict' and any((x+dx,y+dy) in conflicts for dx in range(-h,h+1) for dy in range(-h,h+1)):
            selected[ids]=False;reasons[ids]='conflict_boundary_guard'
            r['status_before_guard']=r['status'];r['status']='conflict_boundary_guard';r['selected_laser']=None
        r['selected_points']=int(np.sum(selected[ids]))
    return dict(selected=selected,reason=reasons,cell_index=inverse,score=scores,cells=rows,config=asdict(cfg))
