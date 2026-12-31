"""Regression tests for the bug fixes in reconstruct_core / myfuncs.

Run:  python test_reconstruction.py
"""
import numpy as np

import myfuncs
import reconstruct_core as R

TSAMP = 0.0005
DUR = 1.0
DF = 1.0 / DUR


def _spec(f0, f1, mode=1, seed=42):
    sig = myfuncs._signal_generate_chirp(TSAMP, DUR, f0, f1, 0.03, 0.0, mode, seed=seed)
    return np.fft.rfft(sig)


def test_f1_zero_matches_tiny_f1():
    spec = _spec(100.0, 0.0)
    p0 = R._chirp_recon(spec, DF, 100.0, 0.0, 1, 30, 512)
    p1 = R._chirp_recon(spec, DF, 100.0, 1e-9, 1, 30, 512)
    assert np.max(np.abs(p0 - p1)) < 1e-6
    # phase correction must be the (-1)^k one also at f1 == 0: odd centre bin
    spec2 = _spec(101.0, 0.0, mode=0)
    a = R._chirp_recon(spec2, DF, 101.0, 0.0, 1, 30, 512)
    assert int(np.argmax(a)) != int(np.argmax(R._chirp_recon(_spec(100.0, 0.0, mode=0), DF, 100.0, 0.0, 1, 30, 512)))
    assert np.isfinite(a).all()


def test_tiny_f1_stable():
    spec = _spec(100.0, 0.0)
    for f1 in (1e-8, 1e-5, 1e-3):
        p = R._chirp_recon(spec, DF, 100.0, f1, 1, 30, 512)
        assert np.isfinite(p).all()


def test_aliased_harmonic_uses_correct_sub_bin_sign():
    # f0 = 600.3 Hz with T = 1 s: 2nd harmonic (1200.6) folds back past Nyquist
    spec = _spec(600.3, 0.0, mode=0)
    p = R._chirp_recon(spec, DF, 600.3, 0.0, 3, 30, 512)
    assert np.isfinite(p).all()
    # after the sign fix the folded harmonic matches its proper template
    assert float(np.max(p)) > 4.0


def test_odd_N_rejected():
    spec = _spec(100.0, 0.0)
    try:
        R._chirp_recon(spec, DF, 100.0, 0.0, 1, 30, 512, N=999)
    except ValueError:
        pass
    else:
        raise AssertionError("odd N must raise")


def test_boxcar_snr():
    rng = np.random.default_rng(0)
    prof = rng.normal(0, 1, 256)
    prof[100:110] += 3.0  # wide pulse
    _, s1 = myfuncs._mad_snr_estimator(prof)
    _, s5 = myfuncs._mad_snr_estimator(prof, boxcar_widths=[5, 10])
    assert isinstance(s1, float) and isinstance(s5, float)
    assert s5 >= s1


def test_noise_rng_is_local():
    np.random.seed(123)
    before = np.random.rand()
    np.random.seed(123)
    _ = myfuncs._signal_generate_chirp(TSAMP, 0.01, 100.0, 0.0, 0.03, 0.0, 1)
    after = np.random.rand()
    assert before == after  # global RNG state untouched


def test_fast_search_matches_chirp_recon():
    import fast_search as FS
    spec = _spec(600.3, 0.0, mode=0)
    f0s = np.array([599.0, 600.3, 601.4])
    h_fast = FS.candidate_harmonics(spec, DF, f0s, 0.0, n_harm=3, ker_half_len=30)
    for i, f0 in enumerate(f0s):
        h_ref = R._chirp_recon(spec, DF, f0, 0.0, 3, 30, 512, debugarray=True)[1:]
        assert np.max(np.abs(h_fast[i] - h_ref)) < 1e-8


def test_coarse_and_refine_find_chirp():
    import fast_search as FS
    s = myfuncs._signal_generate_chirp(TSAMP, DUR, 100.0, 20.0, 0.03, 0.0, 1, seed=1)
    spec = np.fft.rfft(s)
    cand = FS.coarse_search(spec, DF, np.linspace(99.0, 101.0, 41), [-20, 0, 20, 30], n_harm=3, ker_half_len=30, top_k=3)
    assert abs(cand[0]["f1"] - 20.0) < 5
    best = FS.refine(spec, DF, cand[0]["f0"], cand[0]["f1"], n_harm=3, ker_half_len=30)
    assert abs(best["f0"] - 100.0) < 1.0 and abs(best["f1"] - 20.0) < 2.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all passed")
