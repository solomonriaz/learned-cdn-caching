# Learned CDN caching: how much is a perfect predictor worth?

[![tests](https://github.com/solomonriaz/learned-cdn-caching/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/learned-cdn-caching/actions/workflows/tests.yml)

Learned eviction policies such as LRB ([Song et al., NSDI 2020](https://www.usenix.org/conference/nsdi20/presentation/song)) try to imitate Belady's rule: evict the object whose next request is furthest away. The question here is how much of the gap between today's heuristics and that oracle a learned model actually closes.

The experiment splits the gap into two parts by running the LRB mechanism with the *true* time to next request:

- **Belady minus "LRB, perfect predictor"** is the cost of LRB's mechanism: it evicts from a random sample instead of searching every cached object.
- **"LRB, perfect predictor" minus LRB** is the cost of LRB's predictions.

On every workload and cache size, prediction is the bottleneck. A perfect predictor would add 6–12 points of object hit ratio on the two main workloads. LRB's gradient-boosted model recovers less than one of them and ends up within a point of S3-FIFO, a 2023 heuristic with no model.

## Method

**Traces.** The data come from a generator in [`src/trace.py`](src/trace.py) that has the properties that make CDN caching hard on production traces:

- Zipf popularity over a catalogue that keeps growing.
- Popularity that decays with an object's age.
- One-hit wonders.
- Log-normal object sizes from bytes to tens of MB.
- A diurnal request rate.

Each trace has 1M requests. There are three workloads:

| workload | unique objects | objects requested once | role |
|---|---|---|---|
| web | 248k | 73% | main |
| video | 197k | 54% | main: bigger objects, flatter popularity |
| shifted | 385k | 90% | held out: never used to tune anything |

**Policies.** All policies run on a byte-capacity cache. Sizes are 0.5%, 2% and 8% of the trace's unique bytes.

- **LRU**.
- **GDSF**: Greedy-Dual-Size-Frequency, the classic size-aware CDN policy.
- **S3-FIFO** ([Yang et al., SOSP 2023](https://dl.acm.org/doi/10.1145/3600006.3613147)).
- **W-TinyLFU**: as in Caffeine, a 1% window and a count-min sketch admission filter.
- **LRB**:
  - The model is a histogram gradient-boosted regressor on the log time to next request.
  - Features are the last 8 inter-request gaps, 6 exponentially decayed counters, size and access count.
  - It is trained online on past requests only and retrained every 50k requests.
  - It has two variants: as in the paper (admits everything), and with admission (a new object is not cached if it is predicted to be needed later than the next victim).
- **LRB, perfect predictor**: the same sampling mechanism, scored with the true next request.
- **Belady**: evict the furthest next use, and bypass objects needed later than everything in the cache. With variable sizes this is a reference point, **not** an optimum.

Hit ratios are measured after a 20% warm-up and averaged over two trace seeds. LRB's memory window was chosen from 7 settings on a separate tuning trace (web, seed 1). W-TinyLFU's admission rule was chosen on the same tuning trace.

## Results

From `metrics.json`. Object hit ratio:

| workload | cache | LRU | GDSF | S3-FIFO | W-TinyLFU | LRB, no admission | LRB | LRB, perfect predictor | Belady |
|---|---|---|---|---|---|---|---|---|---|
| web | 0.5% | 0.363 | 0.530 | 0.456 | 0.448 | 0.454 | 0.465 | 0.521 | 0.542 |
| web | 2% | 0.500 | 0.646 | 0.574 | 0.532 | 0.569 | 0.576 | 0.647 | 0.668 |
| web | 8% | 0.651 | 0.729 | 0.682 | 0.586 | 0.683 | 0.683 | 0.751 | 0.763 |
| video | 0.5% | 0.174 | 0.287 | 0.275 | 0.264 | 0.275 | 0.284 | 0.360 | 0.384 |
| video | 2% | 0.312 | 0.448 | 0.407 | 0.375 | 0.404 | 0.414 | 0.517 | 0.548 |
| video | 8% | 0.532 | 0.649 | 0.589 | 0.481 | 0.581 | 0.585 | 0.704 | 0.737 |
| shifted | 0.5% | 0.504 | 0.583 | 0.552 | 0.533 | 0.552 | 0.555 | 0.588 | 0.598 |
| shifted | 2% | 0.565 | 0.606 | 0.582 | 0.536 | 0.587 | 0.588 | 0.619 | 0.619 |
| shifted | 8% | 0.604 | 0.616 | 0.605 | 0.552 | 0.610 | 0.610 | 0.619 | 0.619 |

Byte hit ratio:

| workload | cache | LRU | GDSF | S3-FIFO | W-TinyLFU | LRB, no admission | LRB | LRB, perfect predictor | Belady |
|---|---|---|---|---|---|---|---|---|---|
| web | 0.5% | 0.361 | 0.349 | 0.461 | 0.443 | 0.459 | 0.468 | 0.523 | 0.543 |
| web | 2% | 0.503 | 0.480 | 0.575 | 0.525 | 0.570 | 0.574 | 0.647 | 0.668 |
| web | 8% | 0.651 | 0.617 | 0.683 | 0.576 | 0.683 | 0.682 | 0.752 | 0.763 |
| video | 0.5% | 0.171 | 0.199 | 0.276 | 0.259 | 0.277 | 0.285 | 0.360 | 0.384 |
| video | 2% | 0.312 | 0.339 | 0.410 | 0.369 | 0.407 | 0.413 | 0.518 | 0.550 |
| video | 8% | 0.533 | 0.534 | 0.590 | 0.471 | 0.584 | 0.583 | 0.705 | 0.738 |
| shifted | 0.5% | 0.575 | 0.543 | 0.619 | 0.595 | 0.619 | 0.620 | 0.649 | 0.657 |
| shifted | 2% | 0.631 | 0.589 | 0.643 | 0.581 | 0.648 | 0.648 | 0.676 | 0.676 |
| shifted | 8% | 0.664 | 0.638 | 0.664 | 0.610 | 0.668 | 0.668 | 0.676 | 0.676 |

**Where the gap goes.** Object hit ratio points, web and video:

| | sampling cost (Belady − perfect) | prediction cost (perfect − LRB) | LRB − S3-FIFO |
|---|---|---|---|
| web 0.5 / 2 / 8% | 2.1 / 2.1 / 1.1 | 5.6 / 7.1 / 6.8 | +0.9 / +0.2 / +0.1 |
| video 0.5 / 2 / 8% | 2.4 / 3.1 / 3.3 | 7.6 / 10.3 / 11.9 | +0.8 / +0.7 / −0.4 |

- **Prediction is the bottleneck, by a factor of 2.7–6.** Sampling 4,096 candidates instead of searching the whole cache costs 1–3 points. Imperfect predictions cost 6–12.
  - LRB's model does rank candidates: the median Spearman correlation between predicted and true time to next request is 0.47–0.66 across all cache sizes on web and video.
  - That is not enough to beat a good heuristic. The objects whose fate matters are the ones the model is least sure about.
- **LRB ties S3-FIFO.** It is within one point of S3-FIFO on every row of both tables. On object hit ratio it is ahead in 8 of 9 workload/size cells and behind in one (video 8%, by 0.4 points), by margins far smaller than the gaps above. Seed-to-seed spread for LRB is at most 0.5 points.
- **Admission helps a little.** Letting LRB refuse objects it predicts are needed late adds up to 1.1 points at the smallest cache, where one-hit wonders hurt most.
- **GDSF trades bytes for objects.** It has the highest object hit ratio of the policies that can run in production, but the lowest byte hit ratio: it keeps many small objects and evicts large ones. Which metric matters depends on whether the CDN pays for requests or for egress.
  - On object hit ratio, GDSF even matches or beats the LRB mechanism with a perfect predictor on web (0.530 vs 0.521 at 0.5%, 0.646 vs 0.647 at 2%). The reason is that LRB's objective, time to next request, ignores size. A learned policy aimed at object hit ratio should predict something size-aware. On byte hit ratio on web and video, the perfect predictor beats every heuristic by 6–12 points.
- **On the held-out shifted workload the gaps shrink.** 90% of objects are requested once, so little is worth caching:
  - At 8%, every policy but W-TinyLFU is within 1.5 points of Belady.
  - At 0.5%, LRB and S3-FIFO trail Belady by 4–5 points, and GDSF trails it by 1.5.

**Cross-check.** [`tools/crosscheck_libcachesim.py`](tools/crosscheck_libcachesim.py) runs the four classic policies against libCacheSim 0.3.5, an independent C implementation. It uses the same trace (web seed 0, first 400k requests, hit ratio over all requests), and the results are in `crosscheck.json`:

| policy | max abs difference over 3 cache sizes |
|---|---|
| LRU | 0.0000 (identical) |
| GDSF | 0.0032 |
| S3-FIFO | 0.0125 |
| W-TinyLFU | 0.0548 |

This repo's W-TinyLFU is up to 5.5 points *below* libCacheSim's:

- In byte-capacity mode, libCacheSim's sketch never ages (its aging period is 32 × cache size in *bytes*, counted in requests).
- It has no counter cap, and it checks admission against a single victim.
- This repo follows Caffeine instead: 4-bit counters, halving every 10 × capacity requests, sized from the average object size.

On these traces, popularity decays, and stale frequency counts hurt W-TinyLFU. A tuned W-TinyLFU (for example with Caffeine's adaptive window) would do better than the column above.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 11 tests, ~20 s
python experiment.py      # ~45 min on an M4 (4 processes); writes metrics.json
```

The tests check:

- LRU against a brute-force list implementation.
- Belady is never beaten when all sizes are 1.
- The count-min error bound.
- Byte capacity is never exceeded.
- The fast tree evaluator matches scikit-learn's predictions.

## Limitations

- **The traces are synthetic.** The generator is shaped after published trace statistics, but real CDN traces have structure that is not modelled here:
  - correlated requests across objects (pages and their assets);
  - bots;
  - range requests.
  The size of the prediction gap may differ on production traces. LRB's paper reports larger wins over the heuristics of its time than LRB shows here, and S3-FIFO is newer than LRB.
- **This is not the paper's exact LRB:**
  - It predicts on a batch of 4,096 sampled objects and keeps the worst quarter as an eviction queue, instead of scoring 64 candidates at every eviction. That was done for speed in Python.
  - Its features are a subset of the paper's.
  - Its model is scikit-learn's histogram GBM, not LightGBM.
- **The cache sizes are small relative to the traces**, chosen so 1M requests can fill them. Results at production cache-to-working-set ratios may differ.
- **Belady with variable sizes is not optimal.** Computing the optimal policy with sizes is NP-hard. It is a reference, and with sizes both columns can be beaten.
- **Each cell averages only two seeds.** Spread across seeds is small (≤0.5 points for LRB), but differences under a point between policies should not be over-read.

## Data

No data are downloaded. Every trace is generated by [`src/trace.py`](src/trace.py) from a seed.

## License

MIT
