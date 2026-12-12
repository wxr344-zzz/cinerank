# CineRank · Five likes to a Top 10

[![Tests](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml)

[简体中文](README.zh-CN.md) · [Download Pro demo](https://github.com/wxr344-zzz/cinerank/releases/latest/download/CineRank-Pro.html) · [Ranking report](docs/ranking.md) · [Benchmark](results/benchmark.json) · [Repeated runs](results/seeds.json) · [Browser checks](results/browser.json)

**How much of a recommender can fit in a single HTML file?** CineRank retrieves candidates with LightGCN, reranks them with LambdaRank and explains how each favorite changes the result. Explore the ranking in your browser, then reproduce the separate MovieLens benchmark locally.

## Try the Pro sandbox

Download the Pro demo above or open **demo/CineRank-Pro.html** from the source archive. The Chinese-language interface runs offline without Python or signup. Switch between **召回** (retrieval), **精排** (reranking) and **融合** (fusion). Click **为什么** to remove each preference in turn and recompute the rank.

![Pro sandbox showing how removing one favorite affects a recommendation](demo/pro-preview.png)

Both downloadable examples use **48 fictional titles and 1,800 simulated profiles**. The Pro sandbox trains its own small LightGCN and LambdaRank models on simulated feedback, shortlisting 24 titles. The separate **真实实验** tab displays only aggregate MovieLens results. The [original sandbox](https://github.com/wxr344-zzz/cinerank/releases/latest/download/CineRank.html) demonstrates ItemCF, genre diversity and popularity adjustment.

To recreate the Pro sandbox, install the ranking requirements below and run `python scripts/build_pro_demo.py`. No MovieLens download is needed. Run `node tests/pro_demo.cjs` with Playwright to check the demo.

## Two-stage retrieval and ranking

![Graph retrieval and ranking results](docs/pro.svg)

The Pro build replaces a quadratic item matrix with packed vectors. It scans 64-dimensional LightGCN embeddings, keeps 50 candidates and reranks them with 40 LambdaRank trees using 24 signals. Switch ranking modes and remove a preference to recompute its effect on the list. The downloadable sandbox above remains a standalone synthetic example.

On the same 899 users, core parameter storage fell **95.54%**, from 11.59 MB to 0.52 MB. Recall@10 rose from 7.06% to 7.44% (+5.34% relative on unrounded values). The paired 95% bootstrap interval for the recall difference is +0.15 to +0.61 percentage points. NDCG@10 changed from 0.4013 to 0.4043 with a difference interval spanning zero. Two earlier retrained windows showed smaller recall gains with intervals spanning zero and slight NDCG declines. These offline findings do not establish online impact.

After the base run below, build Pro locally using the following commands.

```sh
python -m pip install -r requirements-rank.txt
python -m cinerank.ranking
python -m cinerank.backtest
python -m cinerank.build_pro
```

Open **artifacts/CineRank-Pro.html**. To run the 899-user browser agreement checks, use **node tests/pro.cjs** with Playwright. No real catalog or MovieLens-trained weights are distributed.

[Ranking report](docs/ranking.md) · [Full metrics](results/ranking.json) · [Temporal backtests](results/backtest.json) · [Cross-runtime checks](results/pro-browser.json) · [Repeatability](results/repeat-rank.json)

## Baseline experiments on MovieLens 1M

The **真实实验** tab shows results from a separate MovieLens experiment. Only aggregate results are embedded. To run the trained recommender locally, follow the build steps below.

| Ranking policy | NDCG@10 | Catalog reach | Within-list genre distance |
| --- | ---: | ---: | ---: |
| Popularity | 0.3472 | 18 films | 0.7823 |
| LightGCN with item-based onboarding | 0.3956 | 160 films | 0.7596 |
| **LightGCN + ItemCF, INT8** | **0.4013** | 176 films | 0.7490 |
| Diversify the top 100 with MMR | 0.3967 | 170 films | 0.7800 |
| Adjust for popularity | 0.3863 | **603 films** | 0.7248 |

**A more varied list can still recommend the same small set of films across users.** The MMR policy increases genre diversity within each list, yet reaches six fewer titles overall. The exploratory popularity adjustment trades some ranking quality for broader exposure. [Full report in Chinese](docs/report.md)

![Benchmark](docs/compare.svg)

### Reproduce

Use Python 3.11 in a virtual environment. Review the [MovieLens terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) before downloading. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m cinerank.run
python -m cinerank.robustness
python -m cinerank.build
```

Open `artifacts/CineRank.html` locally. The application needs no server, cloud API or login. Optional browser checks use `python -m cinerank.parity`, Node.js, Playwright and Chromium. See [browser test setup](README.zh-CN.md) for details. Run `python scripts/build_demo.py` to rebuild the synthetic sandbox, then `node tests/demo.cjs` for its browser smoke test.

### Protocol and findings

Use ratings of at least four stars as positives. Admit a user only in their first chronological window. Freeze the catalog to the 3,400 items with training positives. Use the first five in-catalog positives as seeds and suppress every rating up to and including the fifth timestamp. Evaluate strictly later positives against all remaining candidates. The 1,027 validation users select fusion weights. The test cohort has 899 users. This is a custom protocol and direct comparisons to sampled-negative leaderboards are inappropriate.

For seed 42, the deployed model achieved NDCG@10 of 0.4013 vs 0.3956 for the strongest validation-selected single model and 0.3472 for popularity. The paired 95% bootstrap interval for the first difference was [0.00255, 0.00896]. Three training seeds favored the same 80/20 graph and ItemCF blend. MMR improved within-list genre diversity while catalog coverage fell slightly. A separate exploratory popularity correction lifted coverage from 176 to 603 films at a relative ranking loss of 3.73%.

The int8 serving matrix retains 99.11% top-ten set overlap with its FP32 counterpart. Its quadratic memory cost limits this deployment method to smaller catalogs. The browser checks compare ordered lists for three policies on all 899 test users. Offline results describe historical ratings and do not establish online impact.

### Credits

Algorithm references include [LightGCN](https://github.com/kuandeng/LightGCN) and [EASE](https://arxiv.org/abs/1905.03375). Data source: [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/). F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015, [DOI](https://doi.org/10.1145/2827872). Research use only. Do not redistribute the data without separate permission. The repository excludes MovieLens records, learned MovieLens weights, user-level test cases and the real-catalog app. The [MIT license](LICENSE) covers original code. The dataset is subject to its own terms.
