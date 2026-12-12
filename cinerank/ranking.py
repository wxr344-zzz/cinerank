"""Two-stage ranking. Hyperparameters and shortlists are chosen without test labels."""
import json
import time

import lightgbm as lgb
import numpy as np

from .data import ROOT, load, split, history, queries
from .retrieval import (WIDTH, FIELDS, rank_windows, build_index, retrieve, features)
from .metrics import top, summarize, per_user, paired


def rerank(candidates, predictions, strength, width):
    """Reciprocal rank fusion. Stable ties prefer the retrieval order."""
    order = np.argsort(-predictions[:, :width], axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    utility = strength/(10+rank) + (1-strength)/(10+np.arange(width))
    take = np.argsort(-utility, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(candidates, take, axis=1)


def make_table(index, q, width=WIDTH):
    pool = retrieve(index, q.seeds, q.seen, width)
    return pool, features(index, q.seeds, pool).reshape(-1, len(FIELDS))


def train(index, fit, dev):
    a, x = make_table(index, fit)
    b, y = make_table(index, dev)
    labels = np.take_along_axis(fit.target, a, axis=1).ravel().astype(np.int32)
    ds = lgb.Dataset(x, label=labels, group=[WIDTH]*len(a), feature_name=list(FIELDS))
    params = dict(objective="lambdarank", metric="ndcg", lambdarank_truncation_level=13,
                  learning_rate=.045, num_leaves=12, min_data_in_leaf=100, lambda_l2=3.,
                  feature_fraction=.85, num_threads=4, seed=42, deterministic=True,
                  force_col_wise=True, verbosity=-1)
    model = lgb.train(params, ds, num_boost_round=120)
    grid = []
    for iterations in (20, 40, 80, 120):
        pred = model.predict(y, num_iteration=iterations, num_threads=4).reshape(b.shape)
        for width in (50, 100, 200):
            for strength in (.5, .75, 1.):
                rank = rerank(b, pred, strength, width)
                grid.append(dict(iterations=iterations, width=width, strength=strength,
                                 ndcg=float(per_user(rank, dev.target)[0].mean())))
    best = max(grid, key=lambda row: (row["ndcg"], -row["width"], -row["iterations"]))
    print("Selected on validation", best, flush=True)
    frozen = lgb.Booster(model_str=model.model_to_string(num_iteration=best["iterations"]))
    return frozen, best, grid


def export_trees(model):
    def node(t):
        if "leaf_value" in t:
            return t["leaf_value"]
        if t["decision_type"] != "<=":
            raise ValueError("Only numeric splits are supported")
        return [t["split_feature"], t["threshold"], node(t["left_child"]), node(t["right_child"])]
    return [node(t["tree_structure"]) for t in model.dump_model()["tree_info"]]


def evaluate(index, model, config, test, baseline):
    rows, nd = {}, {}
    def record(name, rank):
        rows[name], nd[name] = summarize(rank, test.target, index["tags"])
        print(name, {k:round(v,5) for k,v in rows[name].items()}, flush=True)

    pool = retrieve(index, test.seeds, test.seen)
    width = config["width"]
    short = pool[:,:width]
    f = features(index, test.seeds, short)
    pred = model.predict(f.reshape(-1,len(FIELDS)), num_threads=4).reshape(short.shape)
    rank = rerank(short, pred, config["strength"], width)
    record("previous", baseline)
    record("retrieval", pool[:,:10])
    record("lambdarank", rerank(short, pred, 1., width))
    record("deployed", rank)
    tradeoff = []
    for k in (10, 20, 50, 100, 200):
        hits = np.take_along_axis(test.target, pool[:,:k], axis=1).sum(1)
        tradeoff.append(dict(k=k, target_recall=float((hits/test.target.sum(1)).mean()),
                             any_hit=float((hits>0).mean())))
    compare = {k:paired(nd["deployed"],nd[k]) for k in ("previous","retrieval")}
    for j, key in ((1,"recall"),(2,"hit")):
        a = per_user(rank, test.target)[j].astype(float)
        b = per_user(baseline, test.target)[j].astype(float)
        compare[key] = paired(a,b)
    print("Paired change", compare["previous"], flush=True)
    return dict(metrics=rows, paired=compare, candidate_curve=tradeoff), rank, pool


def main():
    from .models import score
    out = ROOT/"artifacts"
    res = ROOT/"results"
    start = time.perf_counter()
    r, movies = load()
    tr, dev, test = split(r)
    x, ids = history(tr)
    early, late = rank_windows(dev)
    fit, valid = queries(early, ids), queries(late, ids)
    with np.load(out/"graph.npz") as graph:
        assert np.array_equal(ids, graph["ids"])
        index = build_index(tr, x, ids, movies, graph["items"])
    model, config, grid = train(index, fit, valid)
    model.save_model(str(out/"lambda.txt"))
    trees = export_trees(model)
    payload = json.dumps(dict(trees=trees,config=config), separators=(",",":"))
    (out/"trees.json").write_text(payload,encoding="utf8")
    np.savez(out/"compact.npz",**index,ids=ids)
    # Only at this point are test profiles and labels built.
    q = queries(test, ids)
    with np.load(out/"serving.npz") as v1:
        w = v1["codes"]*v1["scale"][:,None]
        v1_bias = v1["bias"]
        base = top(score(w,v1_bias,q.seeds),q.seen)
        before = sum(v1[k].nbytes for k in ("codes","scale","bias"))
    stats, rank, pool = evaluate(index,model,config,q,base)
    expected = json.loads((res/"benchmark.json").read_text())["metrics"]["INT8"]
    assert abs(expected["ndcg"]-stats["metrics"]["previous"]["ndcg"])<1e-10
    cases = [dict(seeds=s.tolist(), seen=np.flatnonzero(h).tolist(),
                  rank=a.tolist(), retrieved=p[:10].tolist())
             for s,h,a,p in zip(q.seeds,q.seen,rank,pool)]
    (out/"rank_cases.json").write_text(json.dumps(cases),encoding="utf8")
    # Keep the same people, labels and exclusions while removing preference signals.
    sweep = []
    for n in (1,3,5):
        seeds = q.seeds[:,:n]
        pools = retrieve(index,seeds,q.seen,config["width"])
        features_n = features(index,seeds,pools)
        y = model.predict(features_n.reshape(-1,len(FIELDS)),num_threads=4).reshape(pools.shape)
        ranked = rerank(pools,y,config["strength"],config["width"])
        old = top(score(w,v1_bias,seeds),q.seen)
        sweep.append(dict(likes=n,previous=float(per_user(old,q.target)[0].mean()),
                          deployed=float(per_user(ranked,q.target)[0].mean())))
    sizes = {k:v.nbytes for k,v in index.items()}
    sizes.update(tree_bytes=len(payload.encode()), previous_bytes=before)
    sizes["compact_bytes"] = sum(v.nbytes for v in index.values()) + sizes["tree_bytes"]
    gain = model.feature_importance(importance_type="gain")
    report = dict(**stats, config=config, validation=grid, train=fit.stats, dev=valid.stats,
                  test=q.stats, sizes=sizes, preference_ablation=sweep,
                  gain=dict(zip(FIELDS,(gain/gain.sum()).tolist())),
                  seconds=round(time.perf_counter()-start,2))
    (res/"ranking.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(sizes,sweep,flush=True)


if __name__ == "__main__":
    main()
