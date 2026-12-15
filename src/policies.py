"""Byte-capacity cache policies for a CDN edge.

Every policy has request(t, obj, size) -> bool (hit). Objects larger than
the cache are never stored. Classic policies:

- LRU.
- GDSF, Greedy-Dual-Size-Frequency (Cherkasova, 1998): priority
  L + frequency / size, the classic size-aware CDN policy.
- S3-FIFO (Yang et al., SOSP 2023): a small probationary FIFO, a main
  FIFO and a ghost queue; objects hit while on probation are promoted.
- W-TinyLFU (Einziger et al., 2017; the Caffeine cache): a 1% LRU window
  in front of a segmented LRU, with a count-min sketch frequency filter
  deciding admission to the main area. Counters saturate at 15 and are
  halved every `sample_factor` x width requests, as in Caffeine. With
  variable sizes a candidate may displace several victims; `compare`
  picks whether it must beat all of them or only the first.

Learned and reference policies are in lrb.py.
"""
import heapq
import itertools
import math
from collections import OrderedDict, deque

import numpy as np


class Cache:
    def __init__(self, capacity):
        self.capacity, self.used = capacity, 0

    def request(self, t, obj, size):  # pragma: no cover - interface
        raise NotImplementedError


class LRU(Cache):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.items = OrderedDict()

    def request(self, t, obj, size):
        if obj in self.items:
            self.items.move_to_end(obj)
            return True
        if size > self.capacity:
            return False
        while self.used + size > self.capacity:
            _, s = self.items.popitem(last=False)
            self.used -= s
        self.items[obj] = size
        self.used += size
        return False


class GDSF(Cache):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.L = 0.0
        self.freq, self.size, self.prio = {}, {}, {}
        self.heap = []

    def _push(self, obj):
        p = self.L + self.freq[obj] / self.size[obj]
        self.prio[obj] = p
        heapq.heappush(self.heap, (p, obj))

    def request(self, t, obj, size):
        if obj in self.size:
            self.freq[obj] += 1
            self._push(obj)
            return True
        if size > self.capacity:
            return False
        while self.used + size > self.capacity:
            p, victim = heapq.heappop(self.heap)
            if self.prio.get(victim) != p:
                continue  # stale heap entry
            self.L = p
            self.used -= self.size.pop(victim)
            del self.freq[victim], self.prio[victim]
        self.freq[obj], self.size[obj] = 1, size
        self.used += size
        self._push(obj)
        return False


class S3FIFO(Cache):
    def __init__(self, capacity, small_share=0.1):
        super().__init__(capacity)
        self.small_cap = small_share * capacity
        self.small, self.main = deque(), deque()
        self.small_used = self.main_used = 0
        self.where, self.size, self.freq = {}, {}, {}
        self.ghost, self.ghost_q, self.ghost_cap = set(), deque(), 0

    def request(self, t, obj, size):
        if obj in self.where:
            self.freq[obj] = min(self.freq[obj] + 1, 3)
            return True
        if size > self.capacity:
            return False
        while self.small_used + self.main_used + size > self.capacity:
            self._evict()
        self.size[obj], self.freq[obj] = size, 0
        if obj in self.ghost:
            self.ghost.discard(obj)
            self.main.append(obj)
            self.where[obj] = "m"
            self.main_used += size
        else:
            self.small.append(obj)
            self.where[obj] = "s"
            self.small_used += size
        return False

    def _evict(self):
        if self.small_used > self.small_cap or not self.main:
            self._evict_small()
        else:
            self._evict_main()

    def _evict_small(self):
        while self.small:
            obj = self.small.popleft()
            s = self.size[obj]
            self.small_used -= s
            if self.freq[obj] > 0:  # hit on probation: promote
                self.freq[obj] = 0
                self.main.append(obj)
                self.where[obj] = "m"
                self.main_used += s
                if self.main_used > self.capacity - self.small_cap:
                    self._evict_main()
            else:
                self._drop(obj)
                self.ghost.add(obj)
                self.ghost_q.append(obj)
                if len(self.ghost_q) > max(1000, len(self.where)):
                    self.ghost.discard(self.ghost_q.popleft())
                return
        if self.main:
            self._evict_main()

    def _evict_main(self):
        while self.main:
            obj = self.main.popleft()
            if self.freq[obj] > 0:  # second chance
                self.freq[obj] -= 1
                self.main.append(obj)
            else:
                self.main_used -= self.size[obj]
                self._drop(obj)
                return

    def _drop(self, obj):
        del self.where[obj], self.size[obj], self.freq[obj]


class CountMin:
    """Count-min sketch with 4-bit-style saturating counters and periodic
    halving ("aging", as in TinyLFU)."""

    def __init__(self, width, depth=4, sample=None, seed=0, cap=15):
        self.w, self.d, self.cap = width, depth, cap
        self.table = np.zeros((depth, width), dtype=np.int32)
        rng = np.random.default_rng(seed)
        self.salts = [int(x) for x in rng.integers(1, 2**61 - 1, depth)]
        self.sample = sample or 10 * width
        self.added = 0

    def _cols(self, key):
        return [hash((s, key)) % self.w for s in self.salts]

    def add(self, key):
        cols = self._cols(key)
        for r, c in enumerate(cols):
            if self.table[r, c] < self.cap:
                self.table[r, c] += 1
        self.added += 1
        if self.added >= self.sample:
            self.table //= 2
            self.added //= 2

    def estimate(self, key):
        return min(int(self.table[r, c]) for r, c in enumerate(self._cols(key)))


class WTinyLFU(Cache):
    def __init__(self, capacity, expected_objects=100_000, window_share=0.01, protected_share=0.8,
                 compare="all", sample_factor=10, counter_cap=15):
        super().__init__(capacity)
        self.compare = compare
        self.window_cap = window_share * capacity
        self.main_cap = capacity - self.window_cap
        self.protected_cap = protected_share * self.main_cap
        self.window, self.probation, self.protected = OrderedDict(), OrderedDict(), OrderedDict()
        self.window_used = self.probation_used = self.protected_used = 0
        width = max(1024, expected_objects)
        self.sketch = CountMin(width, sample=sample_factor * width, cap=counter_cap)

    def request(self, t, obj, size):
        self.sketch.add(obj)
        if obj in self.window:
            self.window.move_to_end(obj)
            return True
        if obj in self.protected:
            self.protected.move_to_end(obj)
            return True
        if obj in self.probation:
            s = self.probation.pop(obj)
            self.probation_used -= s
            self.protected[obj] = s
            self.protected_used += s
            while self.protected_used > self.protected_cap:
                o, so = self.protected.popitem(last=False)
                self.protected_used -= so
                self.probation[o] = so
                self.probation_used += so
            return True
        if size > self.capacity:
            return False
        self.window[obj] = size
        self.window_used += size
        while self.window_used > self.window_cap and self.window:
            cand, cs = self.window.popitem(last=False)
            self.window_used -= cs
            self._admit(cand, cs)
        return False

    @property
    def used(self):
        return self.window_used + self.probation_used + self.protected_used

    @used.setter
    def used(self, value):  # set to 0 by Cache.__init__; the parts are tracked
        pass

    def _main_used(self):
        return self.probation_used + self.protected_used

    def _admit(self, cand, cs):
        if cs > self.main_cap:
            return
        f = self.sketch.estimate(cand)
        victims = []
        freed = self.main_cap - self._main_used()
        it = itertools.chain(self.probation.items(), self.protected.items())
        while freed < cs:
            try:
                v, vs = next(it)
            except StopIteration:
                return
            victims.append((v, vs))
            freed += vs
        # compare="all": admit only if more frequent than every victim it
        # displaces. compare="first": only the first victim is compared,
        # as in libCacheSim's implementation.
        judged = victims if self.compare == "all" else victims[:1]
        if judged and f <= max(self.sketch.estimate(v) for v, _ in judged):
            return
        for v, vs in victims:
            if v in self.probation:
                del self.probation[v]
                self.probation_used -= vs
            else:
                del self.protected[v]
                self.protected_used -= vs
        self.probation[cand] = cs
        self.probation_used += cs
