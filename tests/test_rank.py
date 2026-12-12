"""Synthetic cases. No download or learned weights needed."""
import importlib.util
import unittest
import numpy as np
from cinerank.retrieval import (rank_windows, cf_factors, features, retrieve,
                                build_index, pack, FIELDS)


class IndexTests(unittest.TestCase):
    def setUp(self):
        x = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], np.float32)
        movies = {i: [f"Mock ({1990+i})", ["Action"] if i<2 else ["Drama"]]
                  for i in range(3)}
        u, f = np.nonzero(x)
        train = np.stack([u,f,np.full_like(u,4),np.arange(len(u))],1)
        self.index = build_index(train, x, np.arange(3), movies, x)

    def test_no_returning_users(self):
        a = np.array([[1,2,5,8],[1,3,4,10],[2,1,4,10],[3,1,3,11]])
        train, test = rank_windows(a,10)
        self.assertEqual(train[:,0].tolist(),[1])
        self.assertEqual(test[:,0].tolist(),[2,3])

    def test_mask_and_ties(self):
        seen = np.array([[True,False,False]])
        pool = retrieve(self.index,np.array([[0]]),seen,2)
        self.assertEqual(pool.tolist(),[[1,2]])

    def test_features_do_not_depend_on_future_labels(self):
        a = features(self.index,np.array([[0]]),np.array([[1,2]]))
        self.assertEqual(a.shape,(1,2,len(FIELDS)))
        self.assertEqual(a[0,:,FIELDS.index("genre_mean")].tolist(),[1.,0.])
        self.assertEqual(a[0,:,FIELDS.index("candidate_rank")].tolist(),[0.,1.])
        self.assertTrue(np.isfinite(a).all())

    def test_permutation_invariance(self):
        dst = np.array([[2]])
        u = features(self.index,np.array([[0,1]]),dst)
        v = features(self.index,np.array([[1,0]]),dst)
        np.testing.assert_allclose(u,v)

    def test_packed_range(self):
        a = pack(np.array([-1.,0.,1.]))
        self.assertEqual(a.tolist(),[-127,0,127])
        self.assertEqual(pack(np.zeros(10)).sum(),0)

    def test_full_rank_reconstructs_cosines(self):
        x = np.array([[1,1,0],[0,1,1],[1,1,1]],np.float32)
        f = cf_factors(x,dim=3)
        z = x/np.linalg.norm(x,axis=0)
        np.testing.assert_allclose(f @ f.T,z.T @ z,atol=1e-5)


@unittest.skipUnless(importlib.util.find_spec("lightgbm"),"requires requirements-rank.txt")
class RankTests(unittest.TestCase):
    def test_stable_ranking(self):
        from cinerank.ranking import rerank
        ids = np.arange(12)[None,:]
        np.testing.assert_array_equal(rerank(ids,ids,0.,12),ids[:,:10])
        np.testing.assert_array_equal(rerank(ids,ids,1.,12),ids[:,::-1][:,:10])
        np.testing.assert_array_equal(rerank(ids,ids*0,.75,12),ids[:,:10])

    def test_numeric_tree_export(self):
        import lightgbm as lgb
        from cinerank.ranking import export_trees
        data = np.array([[0.],[1.],[2.],[3.],[4.],[5.]],dtype=np.float32)
        ds = lgb.Dataset(data,label=[0,0,1,0,1,1],group=[3,3])
        model = lgb.train(dict(objective="lambdarank",min_data_in_leaf=1,
                               num_threads=1,verbosity=-1,min_data_in_bin=1),ds,3)
        def evaluate(t,x):
            while isinstance(t,list):
                t = t[2] if x[t[0]]<=t[1] else t[3]
            return t
        trees = export_trees(model)
        y = [sum(evaluate(t,x) for t in trees) for x in data]
        np.testing.assert_allclose(y,model.predict(data,num_threads=1))
