"""Planning scenario, NOT a measurement of a GPU, server or production API.
Two independent Poisson arrival streams, FCFS slots, immediate load shedding.
Duration is in seconds. A full job occupies one orchestration slot until commit.
"""
from pathlib import Path
import math
import heapq
import json
import random
import os

OUT = Path(os.environ.get("LAB_OUT", "results"))
OUT.mkdir(exist_ok=True, parents=True)
DAY = 8 * 3600
RATE = 5000 / DAY
KV = 2 * 28 * 4 * (3584 // 28) * 2
assert KV == 57344


def p(sample, q):
    return round(sorted(sample)[math.ceil(q * len(sample)) - 1], 3) if sample else None


def stream(rate, rng, length):
    arrived = 0
    while True:
        arrived += rng.expovariate(rate)
        if arrived >= DAY:
            return
        yield (arrived, length)


def simulate(multiplier, fraction=.05, cards=1, slowdown=1, seed=410, quick_slots=4):
    # Fixed planning budgets for a full eight-sequence batch. No speed-up at low concurrency.
    llm = 8 * (3072 / 1536 + 384 / 96) * slowdown
    rng = random.Random(seed)
    arrivals = sorted(list(stream(RATE * multiplier * fraction, rng, "full")) +
                      list(stream(RATE * multiplier * (1 - fraction), rng, "quick")))
    stats = {}
    for kind in ("full", "quick"):
        slots = [0.] * (12 * cards if kind == "full" else quick_slots)
        gpu = [0.] * (8 * cards)
        durations, waits, refused = [], [], 0
        for t, k in arrivals:
            if k != kind:
                continue
            if slots[0] > t:
                refused += 1
                continue
            if kind == "quick":
                # API and dispatch, embedding and search, audit and response
                delay, wait = .10 + .45 + .10, 0
            else:
                # API and dispatch, scoped ATS read + retrieval, validated evidence, GPU, commit
                ready = t + .10 + .90 + 2.0
                wait = max(0, gpu[0] - ready)
                heapq.heapreplace(gpu, ready + wait + llm)
                delay = 3 + wait + llm + .5
            heapq.heapreplace(slots, t + delay)
            durations.append(delay)
            waits.append(wait)
        stats[kind] = dict(accepted=len(durations), refused=refused,
                           accepted_per_h=round(len(durations) / 8, 2),
                           reject_pct=round(100 * refused / (len(durations) + refused), 2),
                           p95=p(durations, .95), p99=p(durations, .99), gpu_wait95=p(waits, .95))
    return dict(quick_slots=quick_slots, multiplier=multiplier, fraction=fraction, cards=cards, slowdown=slowdown,
                offered_full_h=round(RATE * multiplier * fraction * 3600, 3), **stats)


if __name__ == "__main__":
    profiles = [simulate(1), simulate(4), simulate(10), simulate(10, .15), simulate(10, .15, 2),
                simulate(4, slowdown=2), simulate(10, slowdown=2), simulate(10, .15, 2, quick_slots=8)]
    report = dict(profiles=profiles, kv_bytes_per_token=KV,
                  kv_slots={t: (12 * 2**30) // (t * KV) for t in (4096, 8192, 16384, 32768)})
    (OUT / "capacity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
