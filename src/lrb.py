"""Learning Relaxed Belady (Song et al., NSDI 2020) and two references.

LRB learns to predict each object's time to next request from its recent
access history, and evicts the object predicted to be requested furthest
in the future among a random sample of cached objects. Belady's rule
(evict the object whose next request is furthest away) is the target it
imitates; with unit sizes it is optimal, with variable sizes it is not,
so here it is only a reference point.

Deviation from the paper, for speed in Python: instead of predicting on
64 random candidates at every eviction, LRB predicts on a sample of up to
4,096 cached objects at once and keeps the worst quarter as an eviction
queue, refreshed when it runs out or gets old. Objects requested since
they were queued are skipped.

Admission (an addition; the paper's LRB admits every object): on a miss
that needs an eviction, the new object is scored like a candidate, and if
it is predicted to be requested later than the next victim it is not
cached. Belady's rule does the same, so without it the gap between Belady
and "LRB with a perfect predictor" would mix sampling cost with admission.
admission=False gives the paper's behaviour.

Time is counted in requests. "Now" is the index of the current request.
"""
import heapq
import math
import random

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

N_DELTAS = 8
HALF_LIVES = [2**k for k in (9, 10, 11, 12, 13, 14)]
N_FEATURES = N_DELTAS + len(HALF_LIVES) + 2


class FastTrees:
    """Single-row prediction for a fitted HistGradientBoostingRegressor,
    walking its trees in plain Python: about 20x faster than calling
    predict() on one row, which the per-miss admission check needs. A
    test checks it against predict()."""

    def __init__(self, model):
        self.base = float(np.ravel(model._baseline_prediction)[0])
        self.trees = []
        for (pred,) in model._predictors:
            n = pred.nodes
            self.trees.append((n["feature_idx"].tolist(), n["num_threshold"].tolist(), n["left"].tolist(),
                               n["right"].tolist(), n["is_leaf"].tolist(), n["value"].tolist()))

    def __call__(self, x):
        out = self.base
        for feat, thr, left, right, leaf, value in self.trees:
            i = 0
            while not leaf[i]:
                i = left[i] if x[feat[i]] <= thr[i] else right[i]
            out += value[i]
        return out


class Meta:
    __slots__ = ("times", "edc", "edc_t", "size")

    def __init__(self, size):
        self.times, self.edc, self.edc_t, self.size = [], [0.0] * len(HALF_LIVES), 0, size


def features(m: Meta, now):
    """Log time since each of the last 8 accesses' gaps, decayed counters,
    log size and access count. Missing deltas are encoded as -1."""
    f = np.full(N_FEATURES, -1.0)
    prev = now
    for i, tm in enumerate(reversed(m.times[-N_DELTAS:])):
        f[i] = math.log1p(prev - tm)
        prev = tm
    dt = now - m.edc_t
    for i, h in enumerate(HALF_LIVES):
        f[N_DELTAS + i] = m.edc[i] * 2 ** (-dt / h)
    f[-2] = math.log(m.size)
    f[-1] = math.log1p(len(m.times))
    return f


class SampledEviction:
    """Shared mechanism: evict by a score of time-to-next-request over a
    random sample of cached objects. Subclasses provide `scores`."""

    def __init__(self, capacity, seed=0, sample=4096, refresh=20_000, admission=True):
        self.capacity, self.used = capacity, 0
        self.admission = admission
        self.cached = {}  # obj -> size
        self.keys, self.pos = [], {}  # for O(1) random sampling
        self.queue, self.queued_at = [], -10**9
        self.sample, self.refresh = sample, refresh
        self.rng = random.Random(seed)
        self.last_access = {}

    def _add(self, obj, size):
        self.cached[obj] = size
        self.pos[obj] = len(self.keys)
        self.keys.append(obj)
        self.used += size

    def _remove(self, obj):
        self.used -= self.cached.pop(obj)
        i = self.pos.pop(obj)
        last = self.keys.pop()
        if last != obj:
            self.keys[i] = last
            self.pos[last] = i

    def request(self, t, obj, size):
        self.observe(t, obj, size)
        self.last_access[obj] = t
        if obj in self.cached:
            return True
        if size > self.capacity:
            return False
        if self.admission and self.used + size > self.capacity:
            # Treat the new object as one more eviction candidate: if it is
            # predicted to be needed later than the next victim, bypass.
            victim_score = self._peek(t)
            if victim_score is not None and self.scores([obj], t)[0] >= victim_score:
                return False
        while self.used + size > self.capacity:
            self._evict_one(t)
        self._add(obj, size)
        return False

    def _peek(self, t):
        self._refill(t)
        while self.queue:
            obj, qt, sc = self.queue[-1]
            if obj in self.cached and self.last_access.get(obj, -1) < qt:
                return sc
            self.queue.pop()
            self._refill(t)
        return None

    def _refill(self, t):
        if (not self.queue or t - self.queued_at > self.refresh) and self.keys:
            k = min(self.sample, len(self.keys))
            cand = self.rng.sample(self.keys, k)
            sc = self.scores(cand, t)
            self.diagnose(cand, sc, t)
            order = np.argsort(-sc)[: max(1, k // 4)]
            self.queue = [(cand[i], t, float(sc[i])) for i in order[::-1]]  # pop() takes the worst
            self.queued_at = t

    def _evict_one(self, t):
        while True:
            self._refill(t)
            obj, qt, _ = self.queue.pop()
            if obj in self.cached and self.last_access.get(obj, -1) < qt:
                self._remove(obj)
                return

    def observe(self, t, obj, size):
        pass

    def diagnose(self, cand, scores, t):
        pass


class PerfectPredictor(SampledEviction):
    """The LRB mechanism with the true time to next request: what LRB would
    reach with a perfect model, given its sampling."""

    def __init__(self, capacity, next_use, **kw):
        super().__init__(capacity, **kw)
        self.next_use = next_use
        self.current_next = {}

    def observe(self, t, obj, size):
        self.current_next[obj] = self.next_use[t]

    def scores(self, cand, t):
        return np.array([self.current_next[o] - t for o in cand], dtype=float)


class LRB(SampledEviction):
    def __init__(self, capacity, window=200_000, sample_every=10, retrain_every=50_000,
                 max_train=60_000, current_share=0.5, seed=0, truth=None, **kw):
        super().__init__(capacity, seed=seed, **kw)
        self.truth, self.truth_next, self.rank_corr = truth, {}, []
        self.window, self.sample_every, self.retrain_every = window, sample_every, retrain_every
        self.max_train, self.current_share = max_train, current_share
        self.meta = {}
        self.pending = {}  # obj -> list of (t0, features)
        self.X, self.y = [], []
        self.model = None
        self.nprng = np.random.default_rng(seed)

    def observe(self, t, obj, size):
        if self.truth is not None:
            self.truth_next[obj] = self.truth[t]
        m = self.meta.get(obj)
        if m is None:
            m = self.meta[obj] = Meta(size)
        # Resolve labels: time from each pending snapshot to this request.
        for t0, f in self.pending.pop(obj, ()):
            self._label(f, t - t0)
        dt = t - m.edc_t
        m.edc = [1 + e * 2 ** (-dt / h) for e, h in zip(m.edc, HALF_LIVES)]
        m.edc_t = t
        m.times.append(t)
        if len(m.times) > N_DELTAS:
            del m.times[0]
        # Training snapshots at random times for random recently seen objects.
        if t % self.sample_every == 0 and self.meta:
            o = obj if (self.rng.random() < self.current_share or not self.keys) else self.rng.choice(self.keys)
            self.pending.setdefault(o, []).append((t, features(self.meta[o], t)))
        if t % self.retrain_every == 0 and t > 0:
            self._expire(t)
            self._train()
        if t % 100_000 == 0:
            self._forget(t)

    def _label(self, f, delta):
        self.X.append(f)
        self.y.append(math.log1p(min(delta, 2 * self.window)))

    def _expire(self, t):
        """Snapshots older than the memory window get a censored label."""
        for o in list(self.pending):
            keep = []
            for t0, f in self.pending[o]:
                if t - t0 > self.window:
                    self._label(f, 2 * self.window)
                else:
                    keep.append((t0, f))
            if keep:
                self.pending[o] = keep
            else:
                del self.pending[o]

    def _forget(self, t):
        for o in [o for o, m in self.meta.items() if t - m.edc_t > 2 * self.window and o not in self.cached]:
            del self.meta[o]

    def _train(self):
        X, y = np.array(self.X[-self.max_train:]), np.array(self.y[-self.max_train:])
        self.X, self.y = self.X[-self.max_train:], self.y[-self.max_train:]
        if len(y) < 1000:
            return
        self.model = HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=31, random_state=0).fit(X, y)
        self.fast = FastTrees(self.model)

    def diagnose(self, cand, scores, t):
        """With the true next-use times (for measurement only, never used to
        decide), record how well the model ranks the candidates."""
        if self.truth is None or self.model is None:
            return
        true = np.array([self.truth_next.get(o, len(self.truth)) - t for o in cand], dtype=float)
        self.rank_corr.append(float(stats.spearmanr(scores, true).statistic))

    def scores(self, cand, t):
        if self.model is None:  # before the first model: evict least recently used
            return np.array([t - self.last_access[o] for o in cand], dtype=float)
        if len(cand) == 1:
            return np.array([self.fast(features(self.meta[cand[0]], t).tolist())])
        F = np.array([features(self.meta[o], t) for o in cand])
        return self.model.predict(F)


class Belady:
    """Evict the cached object whose next request is furthest away (exact,
    over all cached objects). Optimal only for unit sizes."""

    def __init__(self, capacity, next_use):
        self.capacity, self.used, self.next_use = capacity, 0, next_use
        self.cached, self.nxt, self.heap = {}, {}, []

    def request(self, t, obj, size):
        hit = obj in self.cached
        n = self.next_use[t]
        if hit:
            self.nxt[obj] = n
            heapq.heappush(self.heap, (-n, obj))
            return True
        if size > self.capacity or n >= len(self.next_use):
            return False  # never requested again: do not cache
        popped, freed = [], self.capacity - self.used
        while freed < size and self.heap:
            negn, v = heapq.heappop(self.heap)
            if self.nxt.get(v) != -negn:
                continue  # stale entry
            if -negn < n:  # needed sooner than the new object: stop
                heapq.heappush(self.heap, (negn, v))
                break
            popped.append((negn, v))
            freed += self.cached[v]
        if freed < size:  # cannot make room without evicting something needed sooner: bypass
            for e in popped:
                heapq.heappush(self.heap, e)
            return False
        for _, v in popped:
            self.used -= self.cached.pop(v)
            del self.nxt[v]
        self.cached[obj], self.nxt[obj] = size, n
        self.used += size
        heapq.heappush(self.heap, (-n, obj))
        return False
