# CineRank · 从五部喜欢的电影开始

**冷启动电影推荐系统** · PyTorch / LightGCN / LambdaRank / ItemCF / EASE / NumPy / 原生 JavaScript

[![Tests](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml)

[English](README.md) · [下载 Pro 离线演示](https://github.com/wxr344-zzz/cinerank/releases/latest/download/CineRank-Pro.html) · [新版报告](docs/ranking.md) · [中文项目报告](docs/report.md) · [实验原始指标](results/benchmark.json) · [三次训练](results/seeds.json) · [浏览器验证](results/browser.json)

**只选 5 部电影，系统如何推荐 10 部？** CineRank 先用图向量找出候选，再用排序树调整顺序。点开“为什么”，逐一移除偏好，观察推荐名次如何变化。

### 免安装演示

下载上方的 Pro 演示，或双击源码包中的 **demo/CineRank-Pro.html**。切换“召回”“精排”和“融合”，对照三种排序。

![模拟放映室与逐项重算](demo/pro-preview.png)

两份演示只使用 48 部虚构电影和 1,800 组模拟偏好。Pro 演示使用模拟反馈单独训练图模型和排序树，召回 24 个候选。“真实实验”页只显示独立 MovieLens 实验的汇总统计。[基础版演示](https://github.com/wxr344-zzz/cinerank/releases/latest/download/CineRank.html)保留了 ItemCF、多样性和热度修正功能。

要重建模拟演示，安装下文的排序依赖后运行 `python scripts/build_pro_demo.py`，无需下载 MovieLens。安装 Playwright 后运行 `node tests/pro_demo.cjs` 即可测试。

## Pro · 从图向量召回到学习排序

[两阶段项目报告](docs/ranking.md) · [主实验](results/ranking.json) · [时间回测](results/backtest.json) · [浏览器一致性](results/pro-browser.json)

![两阶段推荐流程与实测指标](docs/pro.svg)

双击本地生成的 **artifacts/CineRank-Pro.html**。在召回、精排和融合之间切换。点“为什么”，查看逐个移除偏好后名次怎样变化。旧版 CineRank.html 继续提供多样性和热度修正。

**从源码复现 Pro**　先按下文基础流程生成基础模型，再执行以下命令。若只运行原版可跳过本节。

```sh
python -m pip install -r requirements-rank.txt
python -m cinerank.ranking
python -m cinerank.backtest
python -m cinerank.build_pro
```

安装 Playwright 后运行 **node tests/pro.cjs** 可核对 899 组召回与最终前十。最终主实验的召回率相对提升 5.34%，NDCG 的差值区间包含零。两个早期窗口的召回率也略有提高，但单独的置信区间均包含零。

### 完成训练后使用真实片库

在已构建的项目中双击 `artifacts/CineRank.html`。选择“科幻冒险”并点开“为什么”，再切换到“更多样”和“探冷门”。清空偏好可回到热门榜。默认推荐来自真实模型计算，所有选择都只存在当前页面内存。片库年代较早，支持英文片名、编号和部分中文别名。

### 从源码复现

使用 64 位 Python 3.11。Windows 可执行以下命令，其他系统将解释器路径换成 `.venv/bin/python`。首次运行需要网络和约数 GB 可用空间。请先查阅 [MovieLens 使用条款](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m cinerank.run
.\.venv\Scripts\python.exe -m cinerank.robustness
.\.venv\Scripts\python.exe -m cinerank.build
```

如需使用 NVIDIA GPU，可先安装与驱动匹配的 PyTorch 2.6.0 CUDA 构建。本地实测环境为 Windows、Python 3.11.5、torch 2.6.0+cu124、RTX 4060 Laptop。无 CUDA 时自动使用 CPU。依赖就绪后也可以执行 `.\rebuild.ps1` 依次训练、复验、生成网页与对照用例。新实验会更新 results，旧的可选结果会移至 artifacts/previous-*.json。

- `cinerank/data.py` 仅从 GroupLens 官方地址获取数据并核验 SHA-256。也可手动放置 `data/ml-1m.zip`。不读取用户人口属性。
- `graph.py` 实现两层图传播和 BPR 训练。`models.py` 提供协同过滤、EASE、前缀回归与逐行量化。
- `run.py` 将验证集选型和测试评估分开。仅在训练数据与图模型配置完全不变时使用 `--reuse-graph`。
- `metrics.py` 提供全候选排名、确定性平分处理和用户配对区间。`explore.py` 实现带质量下限的热度修正。
- `web/` 包含原生 HTML、CSS 和 JavaScript。浏览器端只需要生成后的单个 HTML 文件。

### 浏览器一致性测试（可选）

安装 Node.js 和 Playwright，准备本机 Chromium。使用 Edge 时可将 `EDGE_PATH` 指向浏览器可执行文件。

```powershell
.\.venv\Scripts\python.exe -m cinerank.parity
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tests/browser.cjs
```

测试覆盖 899 位用户 × 3 种排序，并检查偏好切换、解释、移除、隐藏与恢复、无外部请求和窄屏布局。CI 使用合成矩阵做单元测试，无需下载 MovieLens。

### 如何解读

- 仅使用训练窗口内有正反馈的 3,400 部电影。验证与测试均为后续首次出现的新用户，未采样测试负例。
- 5 个已知高分反馈、至少 1 个严格更晚的可评估正例。部署版 NDCG@10 为 **0.4013**，最强单模型为 **0.3956**。其他论文的随机切分、留一法或采样排名不能直接横比。
- 这里的冷启动指有少量主动反馈的新用户。没有反馈时走热门榜，训练片库外的新电影不会自动出现。
- 推荐矩阵的存储复杂度为 O(电影数²)。本项目适用于小片库研究和浏览器演示。大规模服务需要单独评估向量召回、分片和延迟。

### 参考与数据边界

参考 [LightGCN 作者仓库](https://github.com/kuandeng/LightGCN)、[RecBole](https://github.com/RUCAIBox/RecBole) 与 [EASE 论文](https://arxiv.org/abs/1905.03375)。本仓库自行实现训练和评估流程，未直接使用这些仓库的预训练权重。

数据来自 [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)。请引用 F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015, [DOI](https://doi.org/10.1145/2827872)。依数据条款，仅供研究，未经单独授权不得转发数据，商业使用须事先获得许可。公开版不含 MovieLens 原始数据、真实片库、基于 MovieLens 的训练权重、用户级测试用例或真实片库页面。原创代码采用 [MIT 许可](LICENSE)，数据使用遵循上方独立条款。项目与 GroupLens 无隶属或背书关系。
