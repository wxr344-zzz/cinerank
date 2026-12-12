"""Post-hoc extension: a separate coverage objective with validation guardrail."""
import numpy as np
from .models import score
from .metrics import top, per_user


def select_penalty(w, b, counts, val):
    s = score(w, b, val.seeds)
    logpop = np.log1p(counts)
    penalty = (logpop - logpop.mean()) / max(logpop.std(), 1e-8) * s[~val.seen].std()
    sweep = []
    for k in range(26):
        alpha = k / 25
        rank = top(s - alpha * penalty, val.seen)
        quality = per_user(rank, val.target)[0].mean()
        sweep.append(dict(alpha=alpha, ndcg=float(quality), coverage=len(np.unique(rank))/len(b)))
    floor = sweep[0]["ndcg"] * .95
    best = max((r for r in sweep if r["ndcg"] >= floor), key=lambda r:(r["coverage"],r["ndcg"]))
    print("Exploration validation", best, "floor", floor, flush=True)
    return best["alpha"] * penalty, dict(selected=best, floor=floor, sweep=sweep)
