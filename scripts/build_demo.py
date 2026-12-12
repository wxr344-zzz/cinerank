"""Generate the distributable synthetic sandbox, with no dataset or trained files."""
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cinerank.build import inline, read
from cinerank.models import item_cf, quantize


GROUPS = (
    ("Sci-Fi", "Adventure", "星环来信 磁暴航线 红沙基地 月背之海 水星驿站 极昼轨道 第七座灯塔 独行星图"),
    ("Mystery", "Crime", "凌晨四点的证词 灰港疑云 雨夜录音带 档案零号 玻璃巷 消失的渡船 无声房客 蓝雾警报"),
    ("Comedy", "Drama", "花店奇遇 星期三野餐 想念面包车 合租日记 外婆的车票 汽水假日 慢半拍乐团 纸箱公寓"),
    ("Fantasy", "Animation", "岛屿魔法师 鲸鱼旅社 狐狸邮局 风的小镇 云端画室 蜜糖山谷 森林钟匠 梦游信差"),
    ("Action", "Thriller", "逆流追击 落日空港 边界公路 没有终点的夜班 海岸急行 冻土哨所 末班列车 烈焰隧道"),
    ("Romance", "Drama", "南方的信 春日翻译家 夏末站台 两人书店 旧桥之约 七月柠檬 夜航咖啡馆 雨中的明信片"),
)


def simulate():
    rng = np.random.default_rng(73)
    films, vectors = [], []
    for k, (primary, secondary, titles) in enumerate(GROUPS):
        for j, title in enumerate(titles.split()):
            cross = (k + 1 + j % 5) % len(GROUPS)
            tags = [primary, secondary if j % 3 else GROUPS[cross][0]]
            films.append([8001 + len(films), f"{title} ({2010+j})", tags])
            vec = np.zeros(len(GROUPS))
            vec[k], vec[cross] = 1., (j % 4 + 1)*.18
            vectors.append(vec)
    profiles = rng.dirichlet([.22]*len(GROUPS), size=1800)
    affinity = profiles @ np.array(vectors).T
    popularity = rng.uniform(.45, 1.6, len(films))
    prob = np.clip((.045 + .85*affinity)*popularity, .01, .95)
    likes = (rng.random(prob.shape) < prob).astype(np.float32)
    return films, likes


def payload():
    films, likes = simulate()
    counts = likes.sum(0)
    for film, count in zip(films, counts):
        film.append(int(count))
    codes, scale = quantize(item_cf(likes))
    penalty = .36*(np.log1p(counts) - np.log1p(counts).mean())
    arrays = dict(codes=codes, scale=scale, bias=np.zeros(len(films), np.float32),
                  penalty=penalty.astype(np.float32))
    result = {key:base64.b64encode(a.tobytes()).decode() for key,a in arrays.items()}
    result.update(films=films, synthetic=True, stats=json.loads(read("results/benchmark.json")),
                  repeats=json.loads(read("results/seeds.json")))
    return result


def sandbox_app():
    app = read("web/app.js")
    # Use only invented titles and demo IDs in the single-file release.
    overrides = {
        "const cn=": "const cn={};",
        "const presets=": 'const presets={"科幻冒险":[8001,8002,8003,8004,8005],'
                          '"悬疑犯罪":[8009,8010,8011,8012,8013],'
                          '"温情喜剧":[8017,8018,8019,8020,8021]};',
    }
    for prefix, line in overrides.items():
        source, = [s for s in app.splitlines() if s.startswith(prefix)]
        app = app.replace(source, line)
    app = (app.replace("训练窗口内共有", "模拟记录中共有").replace(" 位用户给过这部电影 4 星或 5 星。", " 位虚构观众喜欢这部电影。")
           .replace("按训练集高分人数排序", "按模拟喜欢人数排序")
           .replace("02 / OFFLINE BENCHMARK", "02 / MOVIELENS 1M · 独立实验")
           .replace("页面展示的是量化后的排序，零偏好回退热门榜。", "下表来自真实数据的独立实验。放映室使用模拟数据和 ItemCF，未加载实验模型。"))
    return app


def build():
    app = sandbox_app()
    page = (read("web/index.html").replace("/*STYLE*/", read("web/style.css"))
            .replace("/*APP*/",app).replace("/*DATA*/",inline(payload()))
            .replace("01 &nbsp; / &nbsp; MOVIELENS 1M", "01 &nbsp; / &nbsp; SYNTHETIC DEMO")
            .replace("私人放映室", "模拟放映室").replace(">实验报告<",">真实实验<")
            .replace("搜索中英文片名或影片编号","搜索虚构片名或影片编号")
            .replace("中文别名覆盖部分影片。","本页采用 48 部虚构影片和模拟偏好，用 ItemCF 实时排序。")
            .replace("MovieLens 1M · GroupLens &nbsp; · &nbsp; 研究演示，数据与内嵌模型仅供本地使用。", "Synthetic sandbox · 模拟片库与真实实验相互独立。"))
    dest = ROOT/"demo/CineRank.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(page,encoding="utf-8",newline="\n")
    print("Built",dest.name,dest.stat().st_size)


if __name__ == "__main__":
    build()
