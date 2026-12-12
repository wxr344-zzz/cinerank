"""Compare independent training runs without exporting a single user record."""
import argparse
from pathlib import Path
import json
import numpy as np
from .data import ROOT
from .retrieval import pack, pack_graph


def verify(root, other):
    if root.resolve() == other.resolve():
        raise ValueError("Choose an independent build directory")
    def graph(p):
        with np.load(p/"artifacts/graph.npz") as g:
            return g["items"]
    a,b = graph(root),graph(other)
    info = dict(max_graph_drift=float(np.max(np.abs(a-b))),
                original_code_changes=int(np.count_nonzero(pack(a) != pack(b))),
                binary_code_changes=int(np.count_nonzero(pack_graph(a) != pack_graph(b))))
    with np.load(root/"artifacts/compact.npz") as first, np.load(other/"artifacts/compact.npz") as second:
        info["index_equal"] = all(np.array_equal(first[k],second[k]) for k in first.files)
    def same(name):
        return (root/"artifacts"/name).read_bytes()==(other/"artifacts"/name).read_bytes()
    info.update(same_trees=same("trees.json"),same_predictions=same("rank_cases.json"))
    def metrics(p):
        return json.loads((p/"results/ranking.json").read_text(encoding="utf8"))["metrics"]
    info["same_metrics"] = metrics(root)==metrics(other)
    print(info)
    if not all(info[k] for k in ("index_equal","same_trees","same_predictions","same_metrics")):
        raise SystemExit("Independent builds differ")
    (root/"results/repeat-rank.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("other",type=Path)
    verify(ROOT,p.parse_args().other)
