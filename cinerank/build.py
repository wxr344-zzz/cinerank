"""Generate a private, self-contained HTML application. No backend needed."""
import base64
import json
import numpy as np
from .data import ROOT


def read(path):
    return (ROOT/path).read_text(encoding="utf-8-sig")


def inline(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def make():
    with np.load(ROOT/"artifacts/serving.npz") as m:
        payload = {k:base64.b64encode(v.tobytes()).decode() for k,v in m.items()}
    payload["films"] = json.loads(read("artifacts/catalog.json"))
    payload["stats"] = json.loads(read("results/benchmark.json"))
    repeat = ROOT/"results/seeds.json"
    payload["repeats"] = json.loads(read(repeat)) if repeat.exists() else []
    page = (read("web/index.html").replace("/*STYLE*/", read("web/style.css"))
            .replace("/*APP*/", read("web/app.js")).replace("/*DATA*/", inline(payload)))
    path = ROOT/"artifacts/CineRank.html"
    path.write_text(page, encoding="utf8")
    print(path, path.stat().st_size)


if __name__ == "__main__":
    make()
