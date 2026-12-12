"""Build a shareable two-stage demo. Only synthetic interactions enter training."""
import base64
import json

import lightgbm as lgb
import numpy as np

from build_demo import ROOT, read, inline, simulate, sandbox_app
from cinerank.graph import train_graph
from cinerank.ranking import make_table, export_trees
from cinerank.retrieval import build_index, FIELDS
from cinerank.data import queries


def synthetic_payload():
    films, likes = simulate()
    rng = np.random.default_rng(23)
    ids = np.array([film[0] for film in films])
    movies = {i: (title, tags) for i, title, tags in films}
    u, j = np.nonzero(likes)
    # Random chronological order, independent of title and column index.
    t = rng.permutation(len(u))
    events = np.stack([u, ids[j], np.full_like(u, 5), t], axis=1)
    events = events[np.lexsort((t, u))]
    x = likes[:1200]
    for film, count in zip(films, x.sum(0)):
        film.append(int(count))
    graph, _ = train_graph(x, device="cpu", epochs=24, batch=1024)
    index = build_index(events[events[:,0] < 1200], x, ids, movies, graph)
    profiles = queries(events[events[:,0] >= 1200], ids)
    width = 24
    pool, features = make_table(index, profiles, width)
    labels = np.take_along_axis(profiles.target, pool, axis=1).ravel().astype(np.int32)
    ds = lgb.Dataset(features, label=labels, group=[width]*len(pool), feature_name=list(FIELDS))
    params = dict(objective="lambdarank", num_leaves=8, min_data_in_leaf=40,
                  num_threads=2, deterministic=True, force_col_wise=True, verbosity=-1)
    model = lgb.train(params, ds, num_boost_round=40)
    payload = {k:base64.b64encode(v.tobytes()).decode() for k,v in index.items()}
    # Read only the published aggregates for the separate benchmark panel.
    stats = json.loads(read("results/ranking.json"))
    windows = json.loads(read("results/backtest.json"))
    payload.update(synthetic=True, films=films, trees=export_trees(model),
                   config=dict(width=width, strength=.75), stats=stats, rolling=windows)
    return payload


def build():
    engine = (read("web/pro.js")
              .replace("01  /  LIGHTGCN  ×  LAMBDARANK", "01  /  SYNTHETIC DEMO")
              .replace("02 / TWO-STAGE RANKING", "02 / MOVIELENS 1M · 独立实验")
              .replace("先从 3,400 部", "此页展示独立的 MovieLens 实验，放映室仅使用模拟数据。真实实验先从 3,400 部")
              .replace("训练期共有", "模拟训练中共有")
              .replace("按训练期高分人数排序", "按模拟喜欢人数排序"))
    page = (read("web/index.html")
            .replace("/*STYLE*/",read("web/style.css")+"\n"+read("web/pro.css"))
            .replace("/*APP*/",engine+"\n"+sandbox_app())
            .replace("/*DATA*/",inline(synthetic_payload()))
            .replace("<title>CineRank","<title>CineRank Pro")
            .replace("私人放映室","模拟放映室")
            .replace(">实验报告<",">真实实验<")
            .replace("搜索中英文片名或影片编号","搜索虚构片名或影片编号")
            .replace("中文别名覆盖部分影片。","本页仅使用 48 部虚构影片和模拟偏好训练的独立模型。")
            .replace("MovieLens 1M · GroupLens &nbsp; · &nbsp; 研究演示，数据与内嵌模型仅供本地使用。",
                     "Synthetic sandbox · 模拟数据训练，真实实验仅展示汇总统计。"))
    output = ROOT/"demo/CineRank-Pro.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(page, encoding="utf8", newline="\n")
    print(output.name, output.stat().st_size)


if __name__ == "__main__":
    build()
