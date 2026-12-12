"""Full-catalog ranking and user-level paired inference."""
import numpy as np

DISCOUNT = 1 / np.log2(np.arange(2, 12))


def top(scores, seen, k=10):
    """Use item order as deterministic tie breaker, including at kth place."""
    if np.any((~seen).sum(1) < k):
        raise ValueError("Not enough unseen candidates")
    s = np.where(seen, -np.inf, scores)
    pos = np.argpartition(-s, k-1, axis=1)[:, :k]
    block = np.take_along_axis(s, pos, axis=1)
    threshold = block.min(1, keepdims=True)
    ties = (s == threshold).sum(1) > (block == threshold).sum(1)
    for row in np.flatnonzero(ties):
        high = np.flatnonzero(s[row] > threshold[row])
        equal = np.flatnonzero(s[row] == threshold[row])
        pos[row] = np.r_[high, equal[:k-len(high)]]
    block = np.take_along_axis(s, pos, axis=1)
    return np.take_along_axis(pos, np.lexsort((pos, -block), axis=1), axis=1)


def per_user(rank, truth):
    hits = np.take_along_axis(truth, rank, axis=1)
    totals = truth.sum(1)
    ideal = DISCOUNT.cumsum()[np.minimum(totals, 10) - 1]
    return (hits @ DISCOUNT) / ideal, hits.sum(1) / totals, hits.any(1)


def diversify(pool, genres, penalty=.25):
    """Greedy MMR over the top 100 using genre Jaccard and reciprocal rank."""
    rel = 1 / (1 + np.arange(pool.shape[1]) / 10)
    rows = np.arange(len(pool))
    g = genres[pool]
    sizes = g.sum(2)
    overlap = np.zeros_like(sizes, dtype=float)
    out = []
    for _ in range(10):
        best = np.argmax(rel - penalty * overlap, axis=1)
        out.append(pool[rows, best])
        common = (g & g[rows, best][:, None]).sum(2)
        overlap = np.maximum(overlap, common / (sizes + sizes[rows, best, None] - common))
        overlap[rows, best] = np.inf
    return np.stack(out, axis=1)


def summarize(rank, target, genres):
    nd, recall, hit = per_user(rank, target)
    g = genres[rank]
    a, b = np.triu_indices(10, 1)
    ild = 1 - ((g[:, a] & g[:, b]).sum(2) / (g[:, a] | g[:, b]).sum(2)).mean()
    return dict(ndcg=float(nd.mean()), recall=float(recall.mean()), hit=float(hit.mean()),
                coverage=len(np.unique(rank)) / len(genres), ild=float(ild)), nd


def paired(a, b, seed=42, reps=5000):
    delta = a - b
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(reps, len(delta))).mean(1)
    return dict(mean=float(delta.mean()), ci=np.percentile(draws, [2.5, 97.5]).tolist(),
                wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()))
