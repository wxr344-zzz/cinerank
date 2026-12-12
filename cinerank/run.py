"""python -m cinerank.run [--reuse-graph]"""
import argparse
import itertools
import json
import time
import numpy as np
from .data import ROOT, load, history, queries, split, TRAIN_END, VALID_END
from .models import components, score, quantize, NAMES
from .explore import select_penalty
from .metrics import top, per_user, summarize, diversify, paired


def tune(parts, val):
    scores = [score(w, b, val.seeds) for w, b in parts]
    scales = [float(s[~val.seen].std()) for s in scores]
    norm = [s / std for s, std in zip(scores, scales)]
    solo = {}
    for name, s in zip(NAMES, norm):
        solo[name] = float(per_user(top(s, val.seen), val.target)[0].mean())
    grid = []
    for a, b, c in itertools.combinations_with_replacement(range(6), 3):
        weights = np.diff([0, a, b, c, 5]) / 5
        s = sum(float(w)*m for w, m in zip(weights, norm) if w)
        nd = per_user(top(s, val.seen), val.target)[0].mean()
        grid.append((float(nd), weights.tolist()))
    best, weights = max(grid)
    print("Validation", solo, "blend", best, weights, flush=True)
    return dict(solo=solo, scales=scales, weights=dict(zip(NAMES, weights)),
                ndcg=best, trials=len(grid))


def run(reuse=False):
    start = time.perf_counter()
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    r, movies = load()
    tr, va, te = split(r)
    x, ids = history(tr)
    qtrain, val = queries(tr, ids), queries(va, ids)
    path = out / "graph.npz"
    if reuse:
        with np.load(path) as db:
            assert np.array_equal(ids, db["ids"])
            items, cfg = db["items"], json.loads(str(db["config"]))
    else:
        from .graph import train_graph
        items, cfg = train_graph(x)
        np.savez(path, ids=ids, items=items, config=json.dumps(cfg))
    catalog = [[int(i), *movies[i], int(n)] for i, n in zip(ids, x.sum(0))]
    genres = sorted({g for _, _, gs, _ in catalog for g in gs})
    tags = np.array([[g in gs for g in genres] for _, _, gs, _ in catalog])
    print("Fitting linear models", flush=True)
    parts = components(x, qtrain, items)
    selected = tune(parts, val)
    coef = [selected["weights"][k]/std for k, std in zip(NAMES, selected["scales"])]
    w, b = [sum(alpha*m for alpha, m in zip(coef, ms)) for ms in zip(*parts)]
    codes, scale = quantize(w)
    wq = codes.astype(np.float32)*scale[:, None]
    penalty, exploration = select_penalty(wq, b, x.sum(0), val)
    np.savez(out / "serving.npz", codes=codes, scale=scale, bias=b, penalty=penalty)
    (out / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf8")
    # No test signal before model/serving parameters are frozen.
    test = queries(te, ids)
    rows, nd, ranks = {}, {}, {}
    def record(name, rank):
        rows[name], nd[name] = summarize(rank, test.target, tags)
        ranks[name] = rank
        print(name, {k: round(v, 5) for k, v in rows[name].items()}, flush=True)
    record("Popular", top(np.broadcast_to(x.sum(0), test.seen.shape), test.seen))
    for name, (wi, bi) in zip(NAMES, parts):
        record(name, top(score(wi, bi, test.seeds), test.seen))
    record("Blend", top(score(w, b, test.seeds), test.seen))
    pool = top(score(wq, b, test.seeds), test.seen, 100)
    record("INT8", pool[:, :10])
    record("MMR", diversify(pool, tags))
    record("Explore", top(score(wq, b, test.seeds) - penalty, test.seen))
    base = max(selected["solo"], key=selected["solo"].get)
    comparisons = {k: paired(nd["INT8"], nd[k]) for k in ["Popular", *NAMES, "Blend"]}
    overlap = (ranks["Blend"][:, :, None] == ranks["INT8"][:, None, :]).any(2).mean()
    print("Pair vs", base, comparisons[base], "agreement", overlap)
    segments = {}
    size = test.target.sum(1)
    for name, pick in [("1-19", size<20), ("20-99", (size>=20)&(size<100)), ("100+", size>=100)]:
        segments[name] = dict(count=int(pick.sum()), ndcg={k:float(v[pick].mean()) for k,v in nd.items()})
    # Invalidate optional reports when a different experiment is written.
    for extra in ("seeds.json", "browser.json"):
        path = ROOT / "results" / extra
        if path.exists():
            path.replace(out / ("previous-" + extra))
    stats = dict(ratings=len(r), users=len(np.unique(r[:, 0])), candidates=len(ids),
                 windows=[TRAIN_END, VALID_END], events=[len(tr),len(va),len(te)],
                 train=qtrain.stats, valid=val.stats, test=test.stats, graph=cfg,
                 positive_edges=int(x.sum()), validation=selected, reference=base,
                 metrics=rows, paired=comparisons, segments=segments, exploration=exploration,
                 compression=dict(fp32=w.nbytes+b.nbytes, int8=codes.nbytes+scale.nbytes+b.nbytes,
                                  optional_penalty=penalty.nbytes,
                                  overlap=float(overlap)),
                 reused_graph=reuse, run_seconds=round(time.perf_counter()-start, 2))
    (ROOT/"results/benchmark.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8")
    print("Elapsed", stats["run_seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reuse-graph", action="store_true")
    run(p.parse_args().reuse_graph)
