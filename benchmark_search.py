"""Benchmark: vectorised coarse scan vs the original per-candidate loop, plus a
small Monte-Carlo detection curve (pure numpy, CPU).

Run:  python benchmark_search.py
"""
import time
import numpy as np

import myfuncs
from reconstruct_core import _chirp_recon
import fast_search as FS

TSAMP = 0.0005
DUR = 1.0
DF = 1.0 / DUR


def time_scan(spec, f0s, f1=0.0, n_harm=3, ker=30):
    t0 = time.perf_counter()
    FS.candidate_scores(spec, DF, f0s, f1, n_harm, ker)
    t_fast = time.perf_counter() - t0

    t0 = time.perf_counter()
    for f0 in f0s:
        _chirp_recon(spec, DF, f0, f1, n_harm, ker, 512)
    t_orig = time.perf_counter() - t0
    return t_orig, t_fast


def monte_carlo(n_trial=30, snr_list=(4, 6, 8, 12, 20), seed=0):
    """Mode-1 (gaussian pulse) signals: pulse amplitude * snr + unit-sd noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for snr in snr_list:
        hits = 0
        for k in range(n_trial):
            f0 = rng.uniform(80, 120)
            f1 = rng.uniform(-20, 20)
            s = int(rng.integers(0, 10 ** 6))
            sig1 = myfuncs._signal_generate_chirp(TSAMP, DUR, f0, f1, 0.03, 0.0, 1, seed=s)
            noise = np.random.default_rng(s).normal(0.0, 1.0, len(sig1))
            pulse = sig1 - noise
            sig = snr * pulse + noise
            spec = np.fft.rfft(sig)
            cand = FS.coarse_search(spec, DF, np.linspace(f0 - 1, f0 + 1, 21), [f1], n_harm=3, ker_half_len=30, top_k=1)[0]
            best = FS.refine(spec, DF, cand["f0"], cand["f1"], n_harm=3, ker_half_len=30)
            if best["snr"] > 6 and abs(best["f1"] - f1) < 3:
                hits += 1
        rows.append({"snr": snr, "detected": hits, "n": n_trial, "rate": round(hits / n_trial, 2)})
    return rows


if __name__ == "__main__":
    sig = myfuncs._signal_generate_chirp(TSAMP, DUR, 100.0, 0.0, 0.03, 0.0, 1)
    spec = np.fft.rfft(sig)
    f0s = np.linspace(90, 110, 500)
    t_orig, t_fast = time_scan(spec, f0s)
    print(f"scan {len(f0s)} candidates: original {t_orig:.3f}s, vectorised {t_fast:.3f}s, speedup {t_orig/t_fast:.1f}x")
    for r in monte_carlo():
        print(r)