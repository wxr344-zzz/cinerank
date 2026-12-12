"""Bundle the vector index, numeric trees and browser inference code locally."""
import base64
import json
import numpy as np
from .build import inline, read
from .data import ROOT


def make():
    with np.load(ROOT/"artifacts/compact.npz") as db:
        films = json.loads(read("artifacts/catalog.json"))
        if [r[0] for r in films] != db["ids"].tolist():
            raise ValueError("Catalog does not match the index")
        data = {k:base64.b64encode(db[k].tobytes()).decode()
                for k in ("graph","cf","static","tags")}
    data.update(json.loads(read("artifacts/trees.json")))
    data.update(films=films, stats=json.loads(read("results/ranking.json")),
                rolling=json.loads(read("results/backtest.json")))
    if data["stats"]["config"] != data["config"]:
        raise ValueError("Ranker and evaluation are out of sync")
    page = (read("web/index.html")
            .replace("/*STYLE*/",read("web/style.css")+"\n"+read("web/pro.css"))
            .replace("/*APP*/",read("web/pro.js")+"\n"+read("web/app.js"))
            .replace("/*DATA*/",inline(data))
            .replace("<title>CineRank","<title>CineRank Pro"))
    output = ROOT/"artifacts/CineRank-Pro.html"
    output.write_text(page,encoding="utf8",newline="\n")
    print(output.name, output.stat().st_size)


if __name__ == "__main__":
    make()
