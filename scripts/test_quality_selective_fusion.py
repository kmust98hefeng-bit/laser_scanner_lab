import unittest
import numpy as np
from quality_selective_fusion import select_fusion,FusionConfig


class FusionTests(unittest.TestCase):
    def scene(self,gap=0.,separate=False):
        x,y=np.meshgrid(np.arange(-4,4.01,.25),np.arange(-4,4.01,.25))
        u=np.c_[x.ravel(),y.ravel()];n=len(u)
        uv=np.r_[u,u+([20,0] if separate else [0,0])]
        return dict(uv=uv,height=np.r_[u[:,0]*.02,u[:,0]*.02+gap],laser=np.repeat([0,1],n),
                    frame=np.tile(np.repeat(np.arange(len(x)),len(x)),2),quality=np.repeat([.8,.3],n),uncertainty=np.full(2*n,.03))

    def test_compatible_selects_quality_without_new_coordinates(self):
        a=self.scene(.02);r=select_fusion(**a)
        self.assertGreater(r['selected'].sum(),100)
        self.assertTrue(np.all(a['laser'][r['selected']]==0))
        self.assertFalse(any(c['status']=='conflict' for c in r['cells']))

    def test_conflict_never_chooses_higher_quality_layer(self):
        a=self.scene(.4);r=select_fusion(**a)
        self.assertTrue(any(c['status']=='conflict' for c in r['cells']))
        self.assertEqual(int(r['selected'].sum()),0)

    def test_uncertainty_does_not_excuse_conflict(self):
        a=self.scene(.4);a['uncertainty'][:]=5
        self.assertFalse(np.any(select_fusion(**a)['selected']))

    def test_single_channel_is_preserved_and_labelled_unverified(self):
        a=self.scene(separate=True);r=select_fusion(**a)
        self.assertTrue(r['selected'].all())
        self.assertEqual(set(r['reason']),{'single_laser_no_comparison'})

    def test_collinear_overlap_is_missing(self):
        x=np.linspace(-4,4,100);u=np.c_[x,np.zeros(len(x))]
        r=select_fusion(np.r_[u,u],np.zeros(200),np.repeat([0,1],100),np.arange(200),np.ones(200),np.ones(200)*.03)
        self.assertFalse(r['selected'].any())

    def test_laser_relabelling_and_order_do_not_change_selection(self):
        a=self.scene(.02);r=select_fusion(**a);a['laser']=1-a['laser']
        b=select_fusion(**a);np.testing.assert_array_equal(r['selected'],b['selected'])
        order=np.random.default_rng(4).permutation(len(a['uv']))
        c=select_fusion(**{k:v[order] for k,v in a.items()})
        np.testing.assert_array_equal(b['selected'][order],c['selected'])

    def test_numerical_invalid_is_rejected(self):
        a=self.scene();a['height'][0]=np.nan
        with self.assertRaises(ValueError):select_fusion(**a)

    def test_one_frame_cannot_supply_surface_support(self):
        a=self.scene();a['frame'][:]=0
        self.assertFalse(select_fusion(**a)['selected'].any())

    def test_rough_or_multiple_surface_is_not_averaged(self):
        a=self.scene();a['height']+=np.where(np.arange(len(a['height']))%2,.3,-.3)
        r=select_fusion(**a)
        self.assertFalse(r['selected'].any())
        self.assertTrue(any(b['reason']=='locally_unresolved_surface' for c in r['cells'] for b in c['branch']))

    def test_conflict_boundary_guard_removes_compatible_neighbor(self):
        a=self.scene();a['height']+=(a['laser']==1)*(a['uv'][:,0]>0)*.4
        guarded=select_fusion(**a);plain=select_fusion(**a,cfg=FusionConfig(conflict_halo_cells=0))
        self.assertTrue(any(c['status']=='conflict_boundary_guard' for c in guarded['cells']))
        self.assertTrue(np.all(~guarded['selected']|plain['selected']))


if __name__=='__main__':unittest.main()
