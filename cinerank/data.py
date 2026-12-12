"""Read MovieLens in memory. Never extract arbitrary archive members."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path
from dataclasses import dataclass

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/ml-1m.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
SHA = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
TRAIN_END, VALID_END = 974687965, 975220939


def load():
    if not ZIP.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            blob = response.read(8_000_000)
        if hashlib.sha256(blob).hexdigest() != SHA:
            raise ValueError("Downloaded archive failed SHA-256 verification")
        ZIP.parent.mkdir(exist_ok=True)
        ZIP.write_bytes(blob)
    if hashlib.sha256(ZIP.read_bytes()).hexdigest() != SHA:
        raise ValueError("Local archive differs from the pinned MovieLens 1M release")
    with zipfile.ZipFile(ZIP) as z:
        raw = z.read("ml-1m/ratings.dat").replace(b"::", b" ")
        r = np.fromstring(raw.decode("ascii"), dtype=np.int64, sep=" ").reshape(-1, 4)
        films = {}
        for line in z.read("ml-1m/movies.dat").decode("latin1").splitlines():
            mid, title, genres = line.split("::")
            films[int(mid)] = [title, genres.split("|")]
    assert r.shape == (1000209, 4)
    return r[np.lexsort((r[:, 1], r[:, 3], r[:, 0]))], films


def split(r):
    """A user belongs only to the window containing their first event."""
    u, _, _, t = r.T
    debut = np.full(u.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(debut, u, t)
    return (r[t < TRAIN_END],
            r[(debut[u] >= TRAIN_END) & (t < VALID_END)],
            r[debut[u] >= VALID_END])


def history(train):
    pos = train[train[:, 2] >= 4]
    users, ui = np.unique(pos[:, 0], return_inverse=True)
    ids, ii = np.unique(pos[:, 1], return_inverse=True)
    x = np.zeros((len(users), len(ids)), np.float32)
    x[ui, ii] = 1
    return x, ids


@dataclass
class Queries:
    seeds: np.ndarray
    seen: np.ndarray
    target: np.ndarray
    users: np.ndarray
    stats: dict


def queries(rows, ids, k=5):
    """Sorted records. Discard boundary ties from labels; mask all prior ratings."""
    idx = {int(mid): j for j, mid in enumerate(ids)}
    groups = np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1)
    n = len(groups)
    seen = np.zeros((n, len(ids)), bool)
    truth = np.zeros_like(seen)
    seeds, users = [], []
    future, known, eligible = 0, 0, 0
    for g in groups:
        likes = g[g[:, 2] >= 4]
        prefix = [idx[mid] for mid in likes[:, 1] if mid in idx]
        if len(prefix) < k:
            continue
        eligible += 1
        first = prefix[:k]
        boundary = likes[np.isin(likes[:, 1], ids[first]), 3].max()
        later = likes[likes[:, 3] > boundary, 1]
        future += len(later)
        labels = [idx[mid] for mid in later if mid in idx]
        known += len(labels)
        if not labels:
            continue
        i = len(seeds)
        past = g[g[:, 3] <= boundary, 1]
        seen[i, [idx[mid] for mid in past if mid in idx]] = True
        truth[i, labels] = True
        seeds.append(first)
        users.append(g[0, 0])
    m = len(seeds)
    info = dict(total=n, enough_seeds=eligible, evaluated=m, future=future, in_catalog=known)
    return Queries(np.array(seeds, dtype=int).reshape(-1, k), seen[:m], truth[:m],
                   np.array(users), info)
