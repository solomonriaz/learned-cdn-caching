"""Cross-check the classic policies against libCacheSim (Yang et al.), an
independent C implementation, on the same trace (WEB seed 0, first 400k
requests, hit ratio over all requests).

    pip install libcachesim==0.3.5
    python tools/crosscheck_libcachesim.py   # writes crosscheck.json

Not part of requirements.txt: it is only needed for this check.
"""
import json
import pathlib
import sys

import libcachesim as lcs
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policies import GDSF, LRU, S3FIFO, WTinyLFU  # noqa: E402
from src.trace import WEB, generate  # noqa: E402

ids, sizes = generate(WEB, 0)
ids, sizes = ids[:400_000], sizes[:400_000]
unique_bytes = sizes[np.unique(ids, return_index=True)[1]].sum()
mean = float(sizes[:80_000].mean())
rows = []
for share in (0.005, 0.02, 0.08):
    cap = int(share * unique_bytes)
    pairs = [("LRU", LRU(cap), lcs.LRU(cap)), ("GDSF", GDSF(cap), lcs.GDSF(cap)),
             ("S3-FIFO", S3FIFO(cap), lcs.S3FIFO(cap, move_to_main_threshold=1)),
             ("W-TinyLFU", WTinyLFU(cap, expected_objects=int(cap / mean), compare="first"), lcs.WTinyLFU(cap))]
    for name, mine, ref in pairs:
        a = b = 0
        for t in range(len(ids)):
            a += mine.request(t, int(ids[t]), int(sizes[t]))
            r = lcs.Request()
            r.obj_id, r.obj_size, r.clock_time = int(ids[t]), int(sizes[t]), t
            b += ref.get(r)
        rows.append({"cache_share": share, "policy": name, "this_repo": a / len(ids), "libcachesim": b / len(ids)})
        print(rows[-1], flush=True)
(ROOT / "crosscheck.json").write_text(json.dumps(rows, indent=1) + "\n")
