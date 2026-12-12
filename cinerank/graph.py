"""Two-hop LightGCN, trained with pairwise Bayesian personalized ranking."""
import time
import numpy as np
import torch
import torch.nn.functional as F


def train_graph(x, epochs=50, seed=42, device=None, dim=64, batch=16384):
    if x.ndim != 2 or not x.size or not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected a nonempty binary user-item matrix")
    if not x.any() or x.all(axis=1).any():
        raise ValueError("BPR needs positive examples and unobserved items for every active user")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    start = time.perf_counter()
    matrix = torch.as_tensor(x, device=device)
    nu, ni = x.shape
    us, it = matrix.nonzero(as_tuple=True)
    a = torch.cat([us, it + nu])
    b = torch.cat([it + nu, us])
    deg = torch.bincount(a, minlength=nu + ni).float().clamp_min(1).rsqrt()
    adj = torch.sparse_coo_tensor(torch.stack([a, b]), deg[a] * deg[b],
                                  (nu + ni, nu + ni)).coalesce()
    emb = torch.nn.Parameter(torch.randn(nu + ni, dim, device=device) * .08)
    opt = torch.optim.Adam([emb], lr=.006)

    def propagate():
        one = torch.sparse.mm(adj, emb)
        return (emb + one + torch.sparse.mm(adj, one)) / 3

    trace = []
    for epoch in range(epochs):
        neg = torch.randint(ni, (len(us),), device=device)
        # Uniform rejection sampling over non-positive items.
        bad = matrix[us, neg].bool()
        while bad.any():
            neg[bad] = torch.randint(ni, (int(bad.sum()),), device=device)
            bad = matrix[us, neg].bool()
        loss_sum = torch.zeros((), device=device)
        for ix in torch.randperm(len(us), device=device).split(batch):
            u, i, j = us[ix], it[ix] + nu, neg[ix] + nu
            z = propagate()
            gain = (z[u] * (z[i] - z[j])).sum(1)
            reg = sum(emb[t].square().sum(1).mean() for t in (u, i, j))
            loss = F.softplus(-gain).mean() + 1e-4 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(ix)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            trace.append([epoch + 1, float(loss_sum / len(us))])
            print("BPR", trace[-1], flush=True)
    with torch.no_grad():
        items = propagate()[nu:].cpu().numpy()
    return items, dict(epochs=epochs, dim=dim, seed=seed, trace=trace,
                       device=torch.cuda.get_device_name() if matrix.is_cuda else "CPU",
                       seconds=round(time.perf_counter() - start, 3))


if __name__ == "__main__":
    from .data import ROOT, load, split, history
    import json
    train = split(load()[0])[0]
    x, ids = history(train)
    print("Training graph", x.shape, x.sum(), flush=True)
    items, config = train_graph(x)
    (ROOT / "artifacts").mkdir(exist_ok=True)
    np.savez(ROOT / "artifacts/graph.npz", ids=ids, items=items, config=json.dumps(config))
    print(config, flush=True)
