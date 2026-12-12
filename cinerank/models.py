"""Linear-in-seed representations allow one shared serving path."""
import numpy as np
from scipy.linalg import solve

NAMES = ("ItemCF", "EASE", "LightGCN", "PrefixRidge")


def item_cf(x):
    z = x / np.maximum(1, np.linalg.norm(x, axis=0))
    w = z.T @ z
    np.fill_diagonal(w, 0)
    return w


def ease(x, ridge=200.):
    gram = x.T @ x
    gram.flat[::len(gram)+1] += ridge
    precision = solve(gram, np.eye(len(gram), dtype=x.dtype), assume_a="pos")
    w = -precision / precision.diagonal()
    np.fill_diagonal(w, 0)
    return w


def prefix_ridge(q, n, ridge=10.):
    """Train a 5-like -> later-positive map on earlier users only.

    Centering leaves an unpenalized intercept. Weighting the response
    by inverse square root of its size limits prolific users' influence.
    """
    a = np.zeros((len(q.users), n), np.float32)
    a[np.arange(len(a))[:, None], q.seeds] = 1
    y = q.target.astype(np.float32)
    y /= np.sqrt(y.sum(1, keepdims=True))
    ax, ay = a.mean(0), y.mean(0)
    a -= ax
    y -= ay
    gram = a.T @ a
    gram.flat[::n+1] += ridge
    w = solve(gram, a.T @ y, assume_a="pos")
    return w, ay - ax @ w


def components(x, qtrain, items):
    zero = np.zeros(x.shape[1], np.float32)
    # Inductive readout: dot product between mean liked-item vector and item.
    # The constant 1/k is absorbed into the validation scale.
    return [(item_cf(x), zero), (ease(x), zero), (items @ items.T, zero),
            prefix_ridge(qtrain, len(zero))]


def score(w, b, seeds):
    # Accumulate one column at a time, without an N_users x k x N_items tensor.
    return sum((w[col] for col in seeds.T), start=b)


def quantize(w):
    scale = np.maximum(1e-12, np.abs(w).max(1)) / 127
    codes = np.rint(w / scale[:, None]).clip(-127, 127).astype(np.int8)
    return codes, scale
