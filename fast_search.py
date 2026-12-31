"""Vectorised coarse search + local optimiser refinement for the FDAS chirp reconstruction.

The original loop calls _chirp_recon once per candidate f0 (Python loop, one
fresnel evaluation per candidate).  Here all candidate f0 of one f1 are scored
in a single vectorised numpy operation (same maths as reconstruct_core:
full-FFT indexing folds the rfft edge, (-1)^k phase correction, analytic
conjugate template), then a scipy optimiser polishes the best candidates.

Usage:
    f0s = np.linspace(f0_min, f0_max, 4000)
    cand = coarse_search(spec, df, f0s, f1_grid=[-40, -20, 0, 20, 40], n_harm=3)
    best = refine(spec, df, cand[0]["f0"], cand[0]["f1"], n_harm=3)
"""
from __future__ import annotations

import numpy as np
from scipy.special import fresnel
from scipy.optimize import minimize

from reconstruct_core import _chirp_recon
from myfuncs import _mad_snr_estimator


def _full_spectrum(rfft_spectrum):
    """Complex full FFT (length N) rebuilt from an rfft of an even-length signal."""
    L = len(rfft_spectrum)
    N = 2 * (L - 1)
    X = np.empty(N, dtype=complex)
    X[:L] = rfft_spectrum
    X[L:] = np.conj(rfft_spectrum[L - 2:0:-1])
    return X, N


def _conj_template(q, i_bin_delta):
    """Same analytic conjugate template as reconstruct_core, vectorised array input."""
    abs_delta = np.abs(i_bin_delta)
    sgn = np.sign(i_bin_delta)
    norm_factor = (2 * abs_delta) ** -0.5
    Y = 2 * norm_factor * (q - 0.5 * abs_delta)
    Z = 2 * norm_factor * (q + 0.5 * abs_delta)
    S_Y, C_Y = fresnel(Y)
    S_Z, C_Z = fresnel(Z)
    integral = (C_Z - C_Y) - 1j * sgn * (S_Z - S_Y)
    phase = np.exp(sgn * 1j * np.pi * (q ** 2) / abs_delta)
    return norm_factor * phase * integral


def candidate_harmonics(spec, df, f0s, f1, n_harm=1, ker_half_len=30):
    """Harmonic sums for many f0 at one fixed f1 (vectorised, no Python loop over f0).

    Returns array shape (len(f0s), n_harm), complex, identical to the
    debugarray output of _chirp_recon for every candidate.
    """
    X, N = _full_spectrum(spec)
    f0s = np.atleast_1d(np.asarray(f0s, dtype=float))
    freq_c = f0s + 0.5 * f1 / df
    bin_delta = f1 / df ** 2
    out = np.zeros((len(f0s), n_harm), dtype=complex)
    for m in range(1, n_harm + 1):
        delta = m * bin_delta
        half = max(ker_half_len, int(np.ceil(0.5 * abs(delta))) + 2)
        offs = np.arange(-half, half + 1)
        K = (freq_c * m / df) % N
        c = np.round(K).astype(int)
        kk = c[:, None] + offs[None, :]
        q = K[:, None] - kk
        T = np.sinc(q) if abs(delta) < 1e-3 else _conj_template(q, delta)
        h = (X[kk % N] * ((-1.0) ** kk) * T).sum(axis=1)
        out[:, m - 1] = h
    return out


def candidate_scores(spec, df, f0s, f1, n_harm=1, ker_half_len=30):
    """Scalar ranking score per candidate: |sum of harmonic amplitudes|."""
    return np.abs(candidate_harmonics(spec, df, f0s, f1, n_harm, ker_half_len)).sum(axis=1)


def coarse_search(spec, df, f0_grid, f1_grid, n_harm=1, ker_half_len=30, top_k=10):
    """2-D coarse grid: vectorise over f0 for each f1, keep the top-k candidates."""
    f0_grid = np.atleast_1d(np.asarray(f0_grid, dtype=float))
    rows = []
    for f1 in np.atleast_1d(np.asarray(f1_grid, dtype=float)):
        sc = candidate_scores(spec, df, f0_grid, f1, n_harm, ker_half_len)
        k = min(top_k, len(f0_grid))
        idx = np.argpartition(sc, -k)[-k:]
        for i in idx:
            rows.append({"f0": float(f0_grid[i]), "f1": float(f1), "score": float(sc[i])})
    rows.sort(key=lambda r: -r["score"])
    return rows[:top_k]


def refine(spec, df, f0, f1, n_harm=1, ker_half_len=30, phase_bin_num=512, method="Nelder-Mead"):
    """Local optimiser on the reconstructed-profile S/N (replaces the double loop)."""
    def obj(x):
        f0v, f1v = float(x[0]), float(x[1])
        prof = _chirp_recon(spec, df, f0v, f1v, n_harm, ker_half_len, phase_bin_num)
        _, snr = _mad_snr_estimator(prof)
        return -snr

    res = minimize(obj, x0=np.array([f0, f1], dtype=float), method=method,
                   options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 200})
    return {"f0": float(res.x[0]), "f1": float(res.x[1]), "snr": float(-res.fun), "success": bool(res.success)}
