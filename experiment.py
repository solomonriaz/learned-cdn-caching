"""Learned vs classic CDN cache eviction on synthetic CDN traces.

    python experiment.py     # writes metrics.json; ~45 min on an M4 (4 processes)

Every number in the README comes from metrics.json. LRB's settings were
chosen on a separate tuning trace (WEB, seed 1), never on these.
"""
import json
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.lrb import LRB, Belady, PerfectPredictor
from src.policies import GDSF, LRU, S3FIFO, WTinyLFU
from src.trace import SHIFTED, VIDEO, WEB, generate, next_use

ROOT = pathlib.Path(__file__).resolve().parent
WORKLOADS = {"web": WEB, "video": VIDEO, "shifted": SHIFTED}
SEEDS = (0, 2)
CACHE_SHARES = (0.005, 0.02, 0.08)  # of the trace's unique bytes
WARMUP = 0.2
LRB_SETTINGS = dict(window=50_000)  # best of 7 settings on the tuning trace
POLICIES = ("LRU", "GDSF", "S3-FIFO", "W-TinyLFU", "LRB", "LRB, no admission", "LRB, perfect predictor", "Belady")


def make(name, cap, nu, mean_size):
    return {
        "LRU": lambda: LRU(cap),
        "GDSF": lambda: GDSF(cap),
        "S3-FIFO": lambda: S3FIFO(cap),
        # Caffeine sizes its frequency sketch to the cache's entry count.
        # compare="first" won on the tuning trace (WEB seed 1) at both 0.5% and 8%.
        "W-TinyLFU": lambda: WTinyLFU(cap, expected_objects=max(100, int(cap / mean_size)), compare="first"),
        "LRB": lambda: LRB(cap, truth=nu, **LRB_SETTINGS),
        "LRB, no admission": lambda: LRB(cap, admission=False, **LRB_SETTINGS),
        "LRB, perfect predictor": lambda: PerfectPredictor(cap, nu),
        "Belady": lambda: Belady(cap, nu),
    }[name]()


def run(job):
    workload, seed, share, policy = job
    ids, sizes = generate(WORKLOADS[workload], seed)
    nu = next_use(ids)
    first = np.unique(ids, return_index=True)[1]
    cap = int(share * sizes[first].sum())
    n, warm = len(ids), int(WARMUP * len(ids))
    cache = make(policy, cap, nu, float(sizes[:warm].mean()))
    hits = np.zeros(n, dtype=bool)
    start = time.time()
    for t in range(n):
        hits[t] = cache.request(t, int(ids[t]), int(sizes[t]))
    h, s = hits[warm:], sizes[warm:]
    out = {"workload": workload, "seed": seed, "cache_share": share, "policy": policy,
           "object_hit_ratio": float(h.mean()), "byte_hit_ratio": float(s[h].sum() / s.sum()),
           "seconds": round(time.time() - start, 1)}
    if policy == "LRB":
        out["rank_correlation_median"] = float(np.median(cache.rank_corr)) if cache.rank_corr else None
    return out


def main():
    jobs = [(w, s, c, p) for w in WORKLOADS for s in SEEDS for c in CACHE_SHARES for p in POLICIES]
    jobs.sort(key=lambda j: not j[3].startswith("LRB,") and j[3] != "LRB")  # slowest first
    results = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(run, jobs):
            results.append(r)
            print(r, flush=True)
    stats = {}
    for w in WORKLOADS:
        traces = [generate(WORKLOADS[w], s) for s in SEEDS]
        stats[w] = {
            "requests": int(len(traces[0][0])),
            "unique_objects_mean": float(np.mean([len(np.unique(i)) for i, _ in traces])),
            "one_hit_object_share_mean": float(np.mean([(np.unique(i, return_counts=True)[1] == 1).mean() for i, _ in traces])),
        }
    (ROOT / "metrics.json").write_text(json.dumps({"traces": stats, "warmup": WARMUP, "seeds": SEEDS,
                                                   "lrb_settings": LRB_SETTINGS, "runs": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
