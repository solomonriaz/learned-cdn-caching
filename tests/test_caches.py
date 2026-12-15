import math

import numpy as np
import pytest

from src.lrb import LRB, Belady, PerfectPredictor
from src.policies import GDSF, LRU, S3FIFO, CountMin, WTinyLFU
from src.trace import WEB, generate, next_use


def run(cache, ids, sizes):
    return [cache.request(t, int(o), int(s)) for t, (o, s) in enumerate(zip(ids, sizes))]


def test_next_use():
    ids = np.array([1, 2, 1, 3, 2, 1])
    assert next_use(ids).tolist() == [2, 4, 5, 6, 6, 6]


def brute_lru(ids, cap):
    cache, hits = [], []
    for o in ids:
        hits.append(o in cache)
        if o in cache:
            cache.remove(o)
        elif len(cache) == cap:
            cache.pop(0)
        cache.append(o)
    return hits


def test_lru_matches_brute_force():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 30, 3000)
    assert run(LRU(10), ids, np.ones_like(ids)) == brute_lru(ids.tolist(), 10)


@pytest.mark.parametrize("seed", range(5))
def test_belady_is_never_beaten_with_unit_sizes(seed):
    rng = np.random.default_rng(seed)
    p = np.arange(1, 201) ** -0.8
    ids = rng.choice(200, 5000, p=p / p.sum())
    ones = np.ones_like(ids)
    nu = next_use(ids)
    best = sum(run(Belady(20, nu), ids, ones))
    for c in (LRU(20), GDSF(20), S3FIFO(20), WTinyLFU(20, expected_objects=20), PerfectPredictor(20, nu)):
        assert sum(run(c, ids, ones)) <= best


def test_tinylfu_beats_lru_on_stationary_zipf():
    rng = np.random.default_rng(0)
    p = np.arange(1, 20_001) ** -0.9
    ids = rng.choice(20_000, 200_000, p=p / p.sum())
    ones = np.ones_like(ids)
    assert sum(run(WTinyLFU(1000, expected_objects=1000), ids, ones)) > 1.08 * sum(run(LRU(1000), ids, ones))


def test_count_min_error_bound():
    """Never underestimates; overestimates by more than e/w * N with
    probability at most e^-depth (Cormode & Muthukrishnan, 2005)."""
    w, depth = 512, 4
    cm = CountMin(w, depth, sample=10**9)
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 5000, 3000)  # stays under the 15 cap mostly
    true = {}
    for k in keys:
        cm.add(int(k))
        true[int(k)] = true.get(int(k), 0) + 1
    over = [cm.estimate(k) - min(c, 15) for k, c in true.items()]
    assert min(over) >= 0
    bad = np.mean([o > math.e / w * len(keys) for o in over])
    assert bad <= math.exp(-depth) + 0.01


def test_byte_capacity_is_respected():
    ids, sizes = generate(WEB, 0)
    ids, sizes = ids[:20_000], sizes[:20_000]
    nu = next_use(ids)
    cap = 50_000_000
    for c in (LRU(cap), GDSF(cap), S3FIFO(cap), WTinyLFU(cap), LRB(cap, retrain_every=5000),
              PerfectPredictor(cap, nu), Belady(cap, nu)):
        for t in range(len(ids)):
            c.request(t, int(ids[t]), int(sizes[t]))
            assert c.used <= cap


def test_fast_trees_match_sklearn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.lrb import FastTrees
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 16))
    X[:, 3] = -1.0  # the missing-delta code
    y = X[:, 0] ** 2 + np.sin(X[:, 1]) + rng.normal(scale=0.1, size=3000)
    m = HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=31, random_state=0).fit(X, y)
    fast = FastTrees(m)
    Xt = rng.normal(size=(200, 16))
    assert np.allclose([fast(r.tolist()) for r in Xt], m.predict(Xt), atol=1e-9)
