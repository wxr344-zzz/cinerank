"""Repeat the locked protocol without replacing the original deployment."""
import json
import numpy as np

from .data import ROOT, load, split, queries, history
from .models import components, score, quantize, NAMES
from .graph import train_graph
from .metrics import top, per_user, paired
from .run import tune


def main():
    train, va, te = split(load()[0])
    x, ids = history(train)
    trainq, val, test = [queries(s, ids) for s in (train, va, te)]
    rows = []
    for seed in (42, 7, 2026):
        if seed == 42:
            with np.load(ROOT/"artifacts/graph.npz") as saved:
                assert json.loads(str(saved["config"]))["seed"] == seed
                assert np.array_equal(ids, saved["ids"])
                items = saved["items"]
            parts = components(x, trainq, items)
        else:
            items, _ = train_graph(x, seed=seed)
            parts[2] = (items @ items.T, parts[2][1])
        v = tune(parts, val)
        alpha = [v["weights"][k]/sd for k,sd in zip(NAMES,v["scales"])]
        w,b = [sum(c*m for c,m in zip(alpha, ms)) for ms in zip(*parts)]
        codes,scale = quantize(w)
        def metric(matrix, bias):
            s = score(matrix, bias, test.seeds)
            return per_user(top(s, test.seen),test.target)[0]
        q = metric(codes*scale[:, None], b)
        g = metric(*parts[2])
        row = dict(seed=seed, weights=v["weights"], validation=v["ndcg"],
                   graph=float(g.mean()), int8=float(q.mean()), paired=paired(q,g))
        rows.append(row)
        print(row, flush=True)
    (ROOT/"results/seeds.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
