"""Compact item index and feature parity contract for the offline two-stage engine."""
import re
import numpy as np
from .metrics import top

RANK_END = 974877645
WIDTH = 200
FIELDS = ("graph_mean", "graph_max", "graph_min", "graph_cos", "graph_cos_max",
          "cf_mean", "cf_max", "cf_min", "likes", "ratings", "quality", "late_likes",
          "recent_share", "year", "genre_count", "genre_mean", "genre_max",
          "year_gap_mean", "year_gap_min", "year_delta", "seed_pop", "pop_gap",
          "candidate_rank", "first_like_rate")


def rank_windows(dev, cutoff=RANK_END):
    """Fit the ranker on early newcomers. Drop their events after the boundary."""
    early = dev[:, 3] < cutoff
    return dev[early], dev[~np.isin(dev[:, 0], dev[early, 0])]


def pack(a):
    return np.rint(a * (127 / max(1e-8, np.abs(a).max()))).clip(-127, 127).astype('i1')


def pack_graph(a):
    """Use a binary scale, so normalization cannot move every rounding boundary.

    Small upstream perturbations may still cross an individual boundary.
    The reproducibility audit checks actual index hashes on independent fits.
    """
    peak = max(float(np.max(np.abs(a))), 1e-8)
    exponent = int(np.floor(np.log2(127. / peak)))
    return np.rint(np.ldexp(a, exponent)).clip(-127, 127).astype('i1')


def cf_factors(x, dim=32):
    """Randomized range finder for column-normalized training feedback.

    Store V*S, so its Gram matrix approximates item cosine off the diagonal.
    No item-by-item matrix is formed.
    """
    z = x / np.maximum(np.linalg.norm(x, axis=0), 1)
    rng = np.random.default_rng(42)
    y = z @ rng.standard_normal((z.shape[1], dim + 16), dtype=np.float32)
    for _ in range(3):
        q = np.linalg.qr(y, mode="reduced")[0]
        y = z @ (z.T @ q)
    q = np.linalg.qr(y, mode="reduced")[0]
    _, d, v = np.linalg.svd(q.T @ z, full_matrices=False)
    return (v[:dim].T * d[:dim]).copy()


def build_index(train, x, ids, movies, graph):
    # Static item features use only events from the graph-training window.
    ia = train[:, 1]
    def counts(mask):
        return np.bincount(ia[mask], minlength=int(ids.max())+1)[ids].astype(np.float64)
    pos = train[:, 2] >= 4
    likes, total = counts(pos), counts(slice(None))
    first = np.full(int(train[:, 0].max())+1, 2**62, dtype=np.int64)
    np.minimum.at(first, train[pos, 0], train[pos, 3])
    initial = counts(pos & (train[:, 3] == first[train[:, 0]]))
    late = counts(pos & (train[:, 3] > first[train[:, 0]]))
    recent = counts(pos & (train[:, 3] >= np.quantile(train[:, 3], .8)))
    years = [int(re.search(r"\((\d{4})\)\s*$", movies[i][0]).group(1)) for i in ids]
    names = sorted({g for i in ids for g in movies[i][1]})
    tags = np.array([[g in movies[i][1] for g in names] for i in ids], dtype=bool)
    static = np.stack([likes, total, (likes+6)/(total+10), late,
                       (recent+2)/(likes+10), years, tags.sum(1), initial/likes], 1)
    return dict(graph=pack_graph(graph), cf=pack(cf_factors(x)), tags=tags,
                static=static.astype('<f4'))


def retrieve(index, seeds, seen, k=WIDTH):
    # Integer dot products stay below 2^24. Float32 BLAS is exact here.
    v = index["graph"].astype(np.float32)
    scores = v[seeds].sum(1) @ v.T
    return top(scores, seen, k)


def features(index, seeds, candidates):
    """Output [users, candidates, features]. Compute only on the shortlist."""
    groups = []
    for start in range(0, len(seeds), 64):
        source = seeds[start:start+64]
        dst = candidates[start:start+64]
        def pairwise(key):
            bank = index[key].astype(np.float32)
            return bank[dst] @ bank[source].transpose(0, 2, 1)
        dot, cf = pairwise("graph"), pairwise("cf")
        norms = np.sqrt((index["graph"].astype(np.float64)**2).sum(1)).clip(min=1)
        cos = dot / (norms[dst, None]*norms[source][:, None])
        attrs = index["static"]
        a = attrs[dst]
        b = attrs[source]
        inter = pairwise("tags")
        sim = inter/(a[:,:,6,None] + b[:,None,:,6] - inter)
        dy = a[:,:,5,None] - b[:,None,:,5]
        def expand(t):
            return np.broadcast_to(t, dst.shape)
        pop = expand(b[:,:,0].mean(1, keepdims=True))
        fields = [
            dot.mean(2), dot.max(2), dot.min(2), cos.mean(2), cos.max(2),
            cf.mean(2), cf.max(2), cf.min(2),
            *[a[:,:,j] for j in range(7)], sim.astype(float).mean(2), sim.max(2),
            abs(dy).mean(2), abs(dy).min(2), dy.mean(2), pop, a[:,:,0]-pop,
            expand(np.arange(dst.shape[1])), a[:,:,7],
        ]
        groups.append(np.stack(fields, 2).astype(np.float32))
    return np.concatenate(groups)
