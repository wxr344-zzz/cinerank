import importlib.util
import unittest
import numpy as np
from cinerank.data import TRAIN_END, VALID_END, split, history, queries
from cinerank.models import item_cf, ease, prefix_ridge, score, quantize
from cinerank.metrics import top, per_user, paired, diversify
from cinerank.build import inline
from cinerank.explore import select_penalty


class ProtocolTests(unittest.TestCase):
    def test_window_boundaries_and_returning_users(self):
        a, b = TRAIN_END, VALID_END
        r = np.array([[1,1,5,a-1],[1,2,5,a],[1,3,5,b],
                      [2,1,4,a],[2,2,4,b],[3,3,5,b]])
        tr, va, te = split(r)
        self.assertEqual([t[:,0].tolist() for t in (tr,va,te)], [[1],[2],[3]])

    def test_catalog_drops_low_only_movies(self):
        x, ids = history(np.array([[1,7,3,1],[2,8,4,2],[3,8,5,3]]))
        self.assertEqual(ids.tolist(), [8])
        self.assertEqual(x.tolist(), [[1],[1]])

    def test_ties_low_ratings_and_unknown_movies(self):
        r = np.array([[1,10,3,1],[1,11,4,2],[1,12,5,2],[1,13,5,3],
                      [1,99,5,4],[2,10,4,1],[2,11,5,1]])
        q = queries(r, np.array([10,11,12,13]), k=1)
        self.assertEqual(q.users.tolist(),[1])
        self.assertEqual(q.seeds.tolist(),[[1]])
        self.assertEqual(q.seen.tolist(),[[True,True,True,False]])
        self.assertEqual(q.target.tolist(),[[False,False,False,True]])
        self.assertEqual(q.stats["future"],2)

    def test_deterministic_ties(self):
        s = np.ones((1,14))
        s[0,13] = 9
        seen = np.zeros_like(s,dtype=bool)
        seen[0,1] = True
        self.assertEqual(top(s,seen).tolist(),[[13,0,2,3,4,5,6,7,8,9]])

    def test_candidate_guard(self):
        with self.assertRaises(ValueError):
            top(np.zeros((1,9)),np.zeros((1,9),bool))

    def test_ndcg_and_recall(self):
        truth = np.array([[False,True]+[False]*8+[True]])
        nd, rec, hit = per_user(np.arange(10)[None,:],truth)
        self.assertAlmostEqual(nd[0],1/(np.log2(3)+1))
        self.assertEqual(rec[0],.5)
        self.assertTrue(hit[0])

    def test_mmr_discounts_duplicate_genres(self):
        g = np.zeros((12,2),bool)
        g[:,0] = True
        g[2] = [False,True]
        picks = diversify(np.arange(12)[None,:],g)[0]
        self.assertEqual(picks[:2].tolist(),[0,2])
        self.assertEqual(len(set(picks)),10)

    def test_paired_zero(self):
        m = np.ones(20)
        self.assertEqual(paired(m,m)["ci"],[0,0])

    def test_linear_models(self):
        x = np.array([[1,0,1],[1,1,0],[0,1,1]],np.float32)
        for w in (item_cf(x),ease(x)):
            np.testing.assert_array_equal(w.diagonal(),0)
            self.assertTrue(np.isfinite(w).all())
        r = np.array([[1,0,5,1],[1,1,5,2],[2,1,5,1],[2,2,5,2]])
        q = queries(r, np.arange(3), k=1)
        w, b = prefix_ridge(q,3)
        self.assertEqual(score(w,b,q.seeds).argmax(1).tolist(),[1,2])

    def test_quantization_error(self):
        w = np.random.default_rng(1).normal(size=(10,10)).astype('f')
        w[0] = 0
        codes, scale = quantize(w)
        self.assertEqual(codes.dtype,np.int8)
        self.assertTrue(np.all(abs(w-codes*scale[:,None])<=.501*scale[:,None]))

    def test_exploration_budget(self):
        r = np.array([[1,0,5,1],[1,1,5,2],[2,1,5,1],[2,2,5,2]])
        q = queries(r,np.arange(13),k=1)
        w = np.random.default_rng(3).normal(size=(13,13)).astype('f')
        _, out = select_penalty(w,np.zeros(13),np.arange(1,14),q)
        self.assertGreaterEqual(out["selected"]["ndcg"],out["floor"])

    def test_safe_html_embedding(self):
        self.assertNotIn("<", inline({"title":"</script><script>"}))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Optional training smoke test")
    def test_graph_cpu(self):
        from cinerank.graph import train_graph
        x = np.array([[1,0,1],[0,1,1]],np.float32)
        with self.assertRaises(ValueError):
            train_graph(np.ones((2,3)),device="cpu")
        z, _ = train_graph(x,epochs=2,device="cpu",dim=8)
        self.assertEqual(z.shape,(3,8))
        self.assertTrue(np.isfinite(z).all())


if __name__ == "__main__":
    unittest.main()
