"""Generate private Python reference cases for cross-runtime validation."""
import json
import numpy as np
from .data import ROOT, load, split, queries
from .models import score
from .metrics import top, diversify


def main():
    out = ROOT/"artifacts"
    catalog = json.loads((out/"catalog.json").read_text(encoding="utf8"))
    ids = np.array([f[0] for f in catalog])
    tags = sorted({g for f in catalog for g in f[2]})
    genres = np.array([[g in f[2] for g in tags] for f in catalog])
    q = queries(split(load()[0])[2], ids)
    with np.load(out/"serving.npz") as weights:
        w = weights["codes"] * weights["scale"][:, None]
        s = score(w, weights["bias"], q.seeds)
        pool = top(s, q.seen, 100)
        explore = top(s-weights["penalty"], q.seen)
    cases = []
    for mmr, batch in [(0,pool[:,:10]),(1,diversify(pool, genres)),(2,explore)]:
        for seeds,seen,rank in zip(q.seeds,q.seen,batch):
            cases.append(dict(seed=ids[seeds].tolist(),skip=ids[seen].tolist(),
                              expected=ids[rank].tolist(),mmr=mmr))
    (out/"parity.json").write_text(json.dumps(cases),encoding="utf8")


if __name__ == "__main__":
    main()
