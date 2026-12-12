"""Re-train both pipelines on earlier windows with non-overlapping test cohorts."""
import json
import numpy as np
from .data import ROOT, load, history, queries
from .metrics import top
from .models import components, quantize, score, NAMES
from .graph import train_graph
from .run import tune
from .ranking import train as fit_ranker, evaluate
from .retrieval import rank_windows, build_index

# UTC unix seconds. Approximately 25/32/35/45 and 40/47/50/60% of the log.
WINDOWS = [(965302637,965942901,966401892,969812587),
           (967588077,971137455,973018006,974687965)]


def previous(x, q, graph, validation, test):
    parts = components(x, q, graph)
    v = tune(parts, validation)
    alpha = [v["weights"][k]/s for k,s in zip(NAMES,v["scales"])]
    w,b = [sum(a*p for a,p in zip(alpha, matrices)) for matrices in zip(*parts)]
    codes,scale = quantize(w)
    return top(score(codes*scale[:,None],b,test.seeds),test.seen), v["weights"]


def main():
    r,movies = load()
    results = []
    last_test = set()
    for start,cut,stop,end in WINDOWS:
        hist, rest = rank_windows(r[r[:,3]<end], start)
        dev, test = rank_windows(rest,stop)
        fit, check = rank_windows(dev,cut)
        x, ids = history(hist)
        q, a, b, v, t = [queries(block,ids) for block in (hist,fit,check,dev,test)]
        assert not last_test.intersection(t.users)
        last_test.update(t.users)
        assert not (set(q.users) & set(v.users) or set(v.users) & set(t.users))
        print("Cohorts", [len(z.users) for z in (q,a,b,v,t)],flush=True)
        graph, cfg = train_graph(x)
        base,weights = previous(x,q,graph,v,t)
        index = build_index(hist,x,ids,movies,graph)
        model, config, _ = fit_ranker(index,a,b)
        stats,_,_ = evaluate(index,model,config,t,base)
        results.append(dict(window=[start,cut,stop,end],catalog=len(ids),
                            fit=a.stats,dev=b.stats,test=t.stats,config=config,
                            previous_weights=weights,seed=cfg["seed"],**stats))
    (ROOT/"results/backtest.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
