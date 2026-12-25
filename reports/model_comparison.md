# 3 regimes in ^GSPC returns, 1999-01-05 to 2018-12-31

| Model | Agreement with Wasserstein | Silhouette, Wasserstein distance | Silhouette, moment space | Next-month volatility explained | Windows in most volatile regime |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Wasserstein k-means | 1.00 | 0.48 | 0.34 | 37% | 2.5% |
| Moment k-means | 0.86 | 0.49 | 0.36 | 37% | 2.0% |
| Gaussian mixture | 0.36 | 0.32 | 0.20 | 35% | 10.5% |
| Volatility only | 0.86 | 0.47 | 0.31 | 40% | 4.0% |

Agreement is the adjusted Rand index: 1 means identical labels, 0 means chance. Each
silhouette favours the model that optimises it. The volatility column is the share of the
variance of the next 21 days' log volatility that the label explains, which no model was
fitted to. The labels use the whole sample, so this describes the past and is no forecast test.
