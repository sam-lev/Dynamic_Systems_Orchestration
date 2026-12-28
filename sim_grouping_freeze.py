#!/usr/bin/env python3
# sim_grouping_freeze.py -- Audible Lava / DSO v4.16
# Reproduces the grouping-beam freeze test from the v4.16 companion.
#
# The grouping rule sum is fed directly as made-up activity: a first-order
# autoregressive process, AR(1), correlation 0.9 per frame and unit variance,
# optionally with a 1 s burst (+3) at exponential intervals (mean 40 s).
# Settings: prior phrase 25 s and 9 s, with and without bursts, RUNS runs of
# MINUTES minutes each at 15 frames per second. A run counts as FROZEN when
# its last boundary is 150 s or more before the end.
#
#   python3 sim_grouping_freeze.py                  # beam 6, age bands on
#   python3 sim_grouping_freeze.py --beam 24 --no-age-bands
#   python3 sim_grouping_freeze.py --priors 35,45 --runs 2 --minutes 10

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hazard_grouping as HG                                       # noqa: E402

FPS, DT, FROZEN_S = 15, 1.0 / 15.0, 150.0


def drive(prior, bursts, seed, beam, age_bands, minutes):
    rng = np.random.default_rng(seed)
    m = HG.HazardGroupingModule(weights=None, beam_size=beam, age_bands=age_bands)
    m.intervals.prior_mean = float(prior)
    seq = {"v": 0.0}
    m.raw_score = lambda ev: seq["v"]
    x, t, fired, nhyp = 0.0, 0.0, [], []
    nxt, until = rng.exponential(40.0), -1.0
    n = int(minutes * 60 * FPS)
    t0 = time.perf_counter()
    for _ in range(n):
        t += DT
        x = 0.9 * x + math.sqrt(1 - 0.81) * rng.normal()
        v = x
        if bursts:
            if t >= nxt:
                until, nxt = t + 1.0, t + rng.exponential(40.0)
            if t < until:
                v += 3.0
        seq["v"] = v
        d = m.update({}, DT)
        nhyp.append(d.n_hyp)
        if d.fired:
            fired.append(t)
    ms = (time.perf_counter() - t0) / n * 1000.0
    gaps = np.diff([0.0] + fired + [t])
    last = fired[-1] if fired else 0.0
    return dict(n=len(fired), per_min=len(fired) / minutes, last=last, frozen=(t - last) >= FROZEN_S,
                max_gap=float(gaps.max()), ms=ms, hyp=float(np.mean(nhyp)),
                short=float((np.diff([0.0] + fired) < 4.0).mean()) if fired else 0.0,
                mean=m.intervals.mean, replaced=m.n_replacements)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--no-age-bands", action="store_true")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--priors", default="25,9")
    a = ap.parse_args()
    rows = []
    for prior in (float(p) for p in a.priors.split(",")):
        for bursts in (False, True):
            for r in range(a.runs):
                seed = 1000 + 37 * r + (7 if bursts else 0) + int(prior)
                res = drive(prior, bursts, seed, a.beam, not a.no_age_bands, a.minutes)
                rows.append(res)
                print(f"prior {prior:4.0f}  bursts {int(bursts)}  run {r}  boundaries {res['n']:3d} "
                      f"({res['per_min']:.2f}/min)  last {res['last']:6.1f} s  longest gap {res['max_gap']:5.0f} s  "
                      f"frozen {int(res['frozen'])}  under 4 s {100 * res['short']:3.0f}%  "
                      f"re-placed {res['replaced']:3d}  beam {res['hyp']:.1f}  {res['ms']:.3f} ms/frame  "
                      f"learned mean {res['mean']:.1f} s", flush=True)
    fz = [r for r in rows if r["frozen"]]
    stop = f" (earliest stop {min(r['last'] for r in fz):.1f} s)" if fz else ""
    print(f"\nbeam {a.beam}, age bands {'off' if a.no_age_bands else 'on'}: frozen {len(fz)}/{len(rows)}{stop}; "
          f"longest gap {max(r['max_gap'] for r in rows):.0f} s; "
          f"{np.mean([r['per_min'] for r in rows]):.2f} boundaries/min; "
          f"{100 * np.mean([r['short'] for r in rows]):.0f}% of phrases under 4 s; "
          f"{np.mean([r['ms'] for r in rows]):.3f} ms/frame")


if __name__ == "__main__":
    main()
