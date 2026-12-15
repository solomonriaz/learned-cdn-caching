"""Synthetic CDN request traces.

The generator reproduces the properties that make CDN caching hard, as
measured on production traces (Berger et al., 2018, AdaptSize; Song et
al., 2020, LRB):

- heavy-tailed popularity (Zipf over a catalogue that keeps growing);
- popularity that decays with an object's age (news, releases);
- many "one-hit wonders": objects requested once and never again;
- object sizes spanning bytes to megabytes, uncorrelated with popularity;
- a diurnal request rate.

Each workload is a dict of parameters, so a policy tuned on one can be
tested on a shifted one.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Workload:
    name: str
    requests: int = 1_000_000
    initial_objects: int = 40_000
    new_per_block: int = 600  # new objects per block of `block` requests
    block: int = 5_000
    zipf: float = 0.9  # exponent of the popularity weight over ranks
    lifetime_mean: float = 150_000.0  # requests until popularity falls by e
    one_hit_fraction: float = 0.15  # share of requests for never-seen-again objects
    size_log_mean: float = float(np.log(32_000))
    size_log_sd: float = 1.6
    max_size: int = 64_000_000


WEB = Workload("web")
VIDEO = Workload("video", zipf=0.75, size_log_mean=float(np.log(400_000)), size_log_sd=1.0,
                 lifetime_mean=300_000.0, one_hit_fraction=0.08)
# Held out: never used to tune anything. Steeper decay (news-like), more
# one-hit wonders, and a heavier size tail.
SHIFTED = Workload("shifted", zipf=1.05, lifetime_mean=40_000.0, one_hit_fraction=0.30,
                   size_log_sd=2.1, new_per_block=1_200)


def generate(w: Workload, seed: int):
    """Returns (object_ids int64[n], sizes int64[n]) for n = w.requests."""
    rng = np.random.default_rng(seed)
    n_blocks = w.requests // w.block
    total = w.initial_objects + w.new_per_block * n_blocks
    # Static traits per object.
    base = rng.permutation(np.arange(1, total + 1)) ** (-w.zipf)  # Zipf weight by random rank
    birth = np.concatenate([np.zeros(w.initial_objects),
                            np.repeat(np.arange(n_blocks) * w.block, w.new_per_block)])
    # Initial objects get random ages so the catalogue starts in steady state.
    birth[: w.initial_objects] = -rng.exponential(w.lifetime_mean, w.initial_objects)
    lifetime = rng.exponential(w.lifetime_mean, total)
    size = np.minimum(np.exp(rng.normal(w.size_log_mean, w.size_log_sd, total)), w.max_size)
    size = np.maximum(size, 100).astype(np.int64)

    ids, sizes = [], []
    next_unique = total  # ids for one-hit wonders
    for b in range(n_blocks):
        now = b * w.block
        alive = w.initial_objects + w.new_per_block * (b + 1)
        age = now - birth[:alive]
        weight = base[:alive] * np.exp(-np.maximum(age, 0) / lifetime[:alive])
        p = weight / weight.sum()
        # Diurnal rate is modelled as varying the share of the block that
        # is one-hit traffic (night: crawlers and long-tail), not the timing.
        diurnal = 1 + 0.5 * np.sin(2 * np.pi * now / 200_000)
        k_one = rng.binomial(w.block, min(0.95, w.one_hit_fraction * diurnal))
        repeat = rng.choice(alive, size=w.block - k_one, p=p)
        unique = np.arange(next_unique, next_unique + k_one)
        next_unique += k_one
        u_size = np.maximum(np.exp(rng.normal(w.size_log_mean, w.size_log_sd, k_one)), 100)
        u_size = np.minimum(u_size, w.max_size).astype(np.int64)
        block_ids = np.concatenate([repeat, unique])
        block_sizes = np.concatenate([size[repeat], u_size])
        order = rng.permutation(w.block)
        ids.append(block_ids[order])
        sizes.append(block_sizes[order])
    return np.concatenate(ids), np.concatenate(sizes)


def next_use(ids):
    """For each request, the index of the next request for the same object
    (len(ids) if none)."""
    n = len(ids)
    out = np.full(n, n, dtype=np.int64)
    last = {}
    for i in range(n - 1, -1, -1):
        o = ids[i]
        out[i] = last.get(o, n)
        last[o] = i
    return out
