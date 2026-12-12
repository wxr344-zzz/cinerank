# CineRank · Five likes to a Top 10

[![Tests](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/wxr344-zzz/cinerank/actions/workflows/checks.yml)

[简体中文](README.zh-CN.md) · [Download offline demo](https://github.com/wxr344-zzz/cinerank/releases/latest/download/CineRank.html) · [Benchmark](results/benchmark.json) · [Repeated runs](results/seeds.json) · [Browser checks](results/browser.json)

CineRank studies few-shot recommendations for users unseen during training. A local, single-file web app combines an item-based model with inductive scoring over LightGCN item embeddings. Each selected film contributes a signed amount to each score. The interface is in Chinese and supports original English titles.

## Try the offline sandbox

Open **demo/CineRank.html** from the source archive or use the download above. No Python, signup or internet connection is needed after download. The sandbox runs ItemCF over **48 fictional titles and 1,800 simulated profiles**. Use the three presets, click **为什么** for score contributions, then switch between **最匹配** (match), **更多样** (diversity) and **探冷门** (discovery).

![Preview of the fictional movie sandbox](demo/preview.png)

## What changed on MovieLens 1M?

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
