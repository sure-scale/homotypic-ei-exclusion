#!/usr/bin/env python3
"""
Spatial E/I layout controls (script 2 of 3).

Same network family as verify_indep_ei.py (Dale's law, first 3N/4 excitatory,
Gaussian distance kernel on a periodic unit square).

Controls
  1. Asymmetric Bernoulli sparsity at N = 512 (weight CV 0.50, r = 0.085):
     dense (p_E = p_I = 1), sparse E / dense-ish I (0.20 / 0.75), matched (0.34 / 0.34),
     and the inverse (0.75 / 0.20). Expected weights are held fixed (1/p rescaling).
  2A. Radial structure factor S_I(k) of the 128 inhibitory cells at N = 512, with
      nearest-neighbour CV and global bond-orientational order Psi, for several
      exclusion radii and for the Fourier-optimised (stealthy) I layout.
  2B. Exclusion-radius sweep at N = 256: c = 0 (Poisson) ... 1.55, where the
      same-species contact distance is c / sqrt(M) and the nominal packing
      fraction is pi c^2 / 4. Per c: max Re(lambda) (raw and Frobenius-matched to
      c = 0), rate-reservoir memory capacity, NARMA-5, structure metrics.
  3. Current-based LIF network at N = 512, gains 8 / 12 / 16, with the baseline
     current of every (layout, gain, seed) bisected so the mean E rate is 15 Hz.
     Cells that miss 15 +/- 2 Hz are flagged "calibrated": false. Reports
     hotspots (> 80 Hz), silent cells (< 1 Hz) and ridge decoding of a band-limited
     stimulus at lags 0-100 ms.

Outputs (written next to this script)
  results/final_controls_results.json, figures/final_controls_report.png
  (--fast writes *_fast.json / *_fast.png instead)
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as la
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261130
HERE = Path(__file__).resolve().parent


# =============================================================================
# 0. BOOKKEEPING: OUTPUT PATHS, SUMMARY STATISTICS, EIGENSOLVER AUDIT
# =============================================================================

def output_paths(stem: str, fast: bool):
    sfx = "_fast" if fast else ""
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    return HERE / "results" / f"{stem}_results{sfx}.json", HERE / "figures" / f"{stem}_report{sfx}.png"


def summarize(values) -> dict:
    """Mean, sample SD (ddof=1; null when n=1), n, and the per-seed values."""
    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else None,
        "n": int(v.size),
        "values": [float(x) for x in v],
    }


def summarize_curve(curves) -> dict:
    c = np.asarray(curves, dtype=np.float64)
    return {
        "mean": c.mean(axis=0).tolist(),
        "std": c.std(axis=0, ddof=1).tolist() if c.shape[0] > 1 else None,
        "n": int(c.shape[0]),
    }


def sd(summary: dict) -> float:
    return 0.0 if summary["std"] is None else summary["std"]


class SpectrumAudit:
    """
    Full eigendecomposition with two sanity checks per matrix:
      - trace identity |sum Re(lambda) - tr(A)|. tr(A) = 0 here (zero diagonal), so
        this only catches gross solver failures, not an error in max Re(lambda);
      - relative residual ||A v - lambda v|| / (||A||_F ||v||) of the leading
        eigenpair, which confirms the reported max Re(lambda) is an eigenvalue of A.
    """

    def __init__(self):
        self.n_solves = 0
        self.max_trace_err = 0.0
        self.max_rel_residual = 0.0

    def solve(self, A: np.ndarray):
        w, V = la.eig(A)
        i = int(np.argmax(w.real))
        v = V[:, i]
        resid = float(
            np.linalg.norm(A @ v - w[i] * v)
            / (max(np.linalg.norm(A), 1e-300) * np.linalg.norm(v))
        )
        self.n_solves += 1
        self.max_trace_err = max(self.max_trace_err, float(abs(np.sum(w.real) - np.trace(A))))
        self.max_rel_residual = max(self.max_rel_residual, resid)
        return float(w[i].real), float(np.max(np.abs(w.imag)))

    def as_dict(self, elapsed: float) -> dict:
        return {
            "total_eig_solves": self.n_solves,
            "max_trace_err": self.max_trace_err,
            "max_leading_eigpair_rel_residual": self.max_rel_residual,
            "elapsed_sec": round(elapsed, 2),
        }


# =============================================================================
# 1. GEOMETRY, LAYOUTS & STRUCTURAL DIAGNOSTICS
# =============================================================================

def torus_diff(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    diff -= np.round(diff)
    return diff


def torus_dist_sq(pts: np.ndarray) -> np.ndarray:
    diff = torus_diff(pts)
    return np.sum(diff * diff, axis=-1)


def make_wavevectors_2d(k_target: int) -> np.ndarray:
    R = int(np.ceil(np.sqrt(2.0 * k_target / np.pi))) + 3
    vecs = []
    for nx in range(0, R + 1):
        ny_start = 1 if nx == 0 else -R
        for ny in range(ny_start, R + 1):
            vecs.append((nx * nx + ny * ny, nx, ny))
    vecs.sort()
    arr = np.array([[v[1], v[2]] for v in vecs[:k_target]], dtype=np.float64)
    return 2.0 * np.pi * arr


def radial_structure_factor(pts: np.ndarray, n_max: int = 16, n_bins: int = 18):
    """
    S(k) = |sum_j exp(i k.x_j)|^2 / M on all half-space lattice wavevectors with
    1 <= |n| <= n_max, radially binned. k is reported as |k| / (2 pi sqrt(M)), so the
    mean inter-point spacing sits near 1. S_low = mean S over |k|/(2 pi sqrt(M)) <= 0.35.
    """
    M = pts.shape[0]
    vecs = []
    for nx in range(0, n_max + 1):
        ny_start = 1 if nx == 0 else -n_max
        for ny in range(ny_start, n_max + 1):
            r2 = nx * nx + ny * ny
            if 1 <= r2 <= n_max * n_max:
                vecs.append((nx, ny))
    K = 2.0 * np.pi * np.array(vecs, dtype=np.float64)
    kmag = np.linalg.norm(K, axis=1) / (2.0 * np.pi * np.sqrt(M))

    phase = pts @ K.T
    C = np.cos(phase).sum(axis=0)
    D = np.sin(phase).sum(axis=0)
    S = (C * C + D * D) / M

    edges = np.linspace(kmag.min() * 0.99, kmag.max() * 1.001, n_bins + 1)
    k_centers, s_means = [], []
    for i in range(n_bins):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        if np.any(m):
            k_centers.append(float(np.mean(kmag[m])))
            s_means.append(float(np.mean(S[m])))
    low_k_mask = kmag <= 0.35
    s_low = float(np.mean(S[low_k_mask])) if np.any(low_k_mask) else float(S[0])
    return k_centers, s_means, s_low


def disorder_metrics(pts: np.ndarray):
    """
    Nearest-neighbour distance CV, and global bond-orientational order
    Psi = max(|<psi_4>|, |<psi_6>|), where psi_n of a point averages exp(i n theta)
    over its n nearest neighbours and <.> averages over points. Psi ~ 0 for an
    isotropic disordered set; Psi = 1 for a single defect-free crystal grain.
    """
    diff = torus_diff(pts)
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    idx_sort = np.argsort(d2, axis=1)

    nn_dist = np.sqrt(d2[np.arange(pts.shape[0]), idx_sort[:, 0]])
    nn_cv = float(np.std(nn_dist) / max(np.mean(nn_dist), 1e-12))

    psi4_list, psi6_list = [], []
    for i in range(pts.shape[0]):
        n4 = idx_sort[i, :4]
        ang4 = np.arctan2(diff[i, n4, 1], diff[i, n4, 0])
        psi4_list.append(np.mean(np.exp(4j * ang4)))
        n6 = idx_sort[i, :6]
        ang6 = np.arctan2(diff[i, n6, 1], diff[i, n6, 0])
        psi6_list.append(np.mean(np.exp(6j * ang6)))
    global_order = float(max(abs(np.mean(psi4_list)), abs(np.mean(psi6_list))))
    return nn_cv, global_order


def optimize_stealthy(pts_init: np.ndarray, Kmat: np.ndarray, maxiter: int = 140):
    """Collective-coordinate stealthy hyperuniform optimizer (L-BFGS-B on sum |rho(k)|^2 / M)."""
    M, d = pts_init.shape

    def fg(flat):
        X = flat.reshape(M, d)
        phase = X @ Kmat.T
        cp = np.cos(phase)
        sp = np.sin(phase)
        C = cp.sum(axis=0)
        D = sp.sum(axis=0)
        loss = float(np.sum(C * C + D * D) / M)
        W = (2.0 / M) * (-sp * C[None, :] + cp * D[None, :])
        grad = (W @ Kmat).ravel()
        return loss, grad

    res = minimize(
        fg,
        pts_init.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7},
    )
    return res.x.reshape(M, d) % 1.0


def optimize_local_homotype(
    pts_init: np.ndarray, rng: np.random.Generator, c_scale: float = 1.38, maxiter: int = 90
) -> np.ndarray:
    """
    Same-species soft-disk repulsion, contact distance c/sqrt(M) with +/-12% size
    polydispersity. c = 0 returns the input (Poisson). Polydispersity reduces but
    does not prevent crystallisation (see Psi in Control 2A/2B).
    """
    if c_scale <= 0.0:
        return pts_init.copy()
    M = pts_init.shape[0]
    R0 = c_scale / np.sqrt(M)
    radii = R0 * rng.uniform(0.88, 1.12, size=M)
    R_pair = 0.5 * (radii[:, None] + radii[None, :])

    def fg(flat):
        X = flat.reshape(M, 2)
        diff = X[:, None, :] - X[None, :, :]
        diff -= np.round(diff)
        dist2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(dist2, np.inf)
        dist = np.sqrt(dist2)
        mask = dist < R_pair
        if not np.any(mask):
            return 0.0, np.zeros_like(flat)
        overlap = np.where(mask, 1.0 - dist / R_pair, 0.0)
        loss = 0.25 * float(np.sum(overlap * overlap))
        safe_dist = np.where(mask, np.maximum(dist, 1e-8), 1.0)
        coeff = np.where(mask, -overlap / (safe_dist * R_pair), 0.0)
        grad = np.sum(coeff[:, :, None] * diff, axis=1).ravel()
        return loss, grad

    res = minimize(
        fg,
        pts_init.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    return res.x.reshape(M, 2) % 1.0


def make_crystal_ei_2d(N: int) -> np.ndarray:
    """
    Periodic square lattice with nearest-neighbour spacing 1/sqrt(N); 3N/4 E sites
    then N/4 I sites on a sublattice of doubled spacing.
      N = L^2 (L even):   axis-aligned; I = sites with both indices even.
      N = 2 L^2 (L even): rotated 45 degrees (the i+j-even sites of a 2L x 2L grid);
                          I = a 2x2 sublattice in the rotated frame. Used for N = 512.
    """
    E_pts, I_pts = [], []
    L = int(round(np.sqrt(N)))
    if L * L == N:
        assert L % 2 == 0, "square crystal needs an even side length"
        for ix in range(L):
            for iy in range(L):
                p = [(ix + 0.5) / L, (iy + 0.5) / L]
                (I_pts if (ix % 2 == 0 and iy % 2 == 0) else E_pts).append(p)
    else:
        L = int(round(np.sqrt(N // 2)))
        assert 2 * L * L == N and L % 2 == 0, f"no 2D crystal for N={N}"
        n = 2 * L
        for i in range(n):
            for j in range(n):
                if (i + j) % 2:
                    continue
                a, b = (i + j) // 2, (i - j) // 2
                p = [(i + 0.5) / n, (j + 0.5) / n]
                (I_pts if (a % 2 == 0 and b % 2 == 0) else E_pts).append(p)
    assert len(I_pts) == N - 3 * N // 4
    return np.vstack([np.array(E_pts), np.array(I_pts)])


def generate_5_layouts(N: int, rng: np.random.Generator, chi: float = 0.33):
    nE = 3 * N // 4
    nI = N - nE
    base = rng.random((N, 2))
    K_all = make_wavevectors_2d(max(6, int(round(chi * 2 * N))))
    K_E = make_wavevectors_2d(max(6, int(round(chi * 2 * nE))))
    K_I = make_wavevectors_2d(max(4, int(round(chi * 2 * nI))))

    loc_E = optimize_local_homotype(base[:nE].copy(), rng, c_scale=1.38)
    loc_I = optimize_local_homotype(base[nE:].copy(), rng, c_scale=1.38)
    ind_E = optimize_stealthy(base[:nE].copy(), K_E)
    ind_I = optimize_stealthy(base[nE:].copy(), K_I)

    return {
        "Poisson": base.copy(),
        "1-SHU": optimize_stealthy(base.copy(), K_all),
        "Local Homotype": np.vstack([loc_E, loc_I]),
        "Indep E+I": np.vstack([ind_E, ind_I]),
        "Crystal E+I": make_crystal_ei_2d(N),
    }


# =============================================================================
# 2. DALE'S LAW MATRICES & ASYMMETRIC SPARSITY
# =============================================================================

def make_dale_weights(N: int, rng: np.random.Generator, cv: float = 0.50) -> np.ndarray:
    """Log-normal Dale's-law weights; columns are presynaptic. E mean=+1, I mean=-3, diag=0."""
    nE = 3 * N // 4
    nI = N - nE
    sigma_ln = np.sqrt(np.log(1.0 + cv * cv))
    W = np.exp(sigma_ln * rng.standard_normal((N, N)) - 0.5 * sigma_ln * sigma_ln)
    np.fill_diagonal(W, 0.0)
    W[:, :nE] *= (nE * (N - 1)) / W[:, :nE].sum()
    W[:, nE:] *= -3.0 * (nI * (N - 1)) / W[:, nE:].sum()
    return W


def build_asym_sparse_matrix(
    pts: np.ndarray, W: np.ndarray, r: float, p_E: float, p_I: float, rng: np.random.Generator
):
    """
    Bernoulli spatial wiring with separate E and I connection probabilities:
      P(edge j->i) = p_E * K_ij (j in E), p_I * K_ij (j in I),
    rescaled by 1/p_E and 1/p_I so the expected matrix E[A_ij] = W_ij * K_ij is unchanged.
    """
    N = pts.shape[0]
    nE = 3 * N // 4
    K = np.exp(-torus_dist_sq(pts) / (2.0 * r * r))
    np.fill_diagonal(K, 0.0)
    A = np.zeros_like(W)

    if p_E >= 1.0:
        A[:, :nE] = W[:, :nE] * K[:, :nE]
    else:
        mE = (rng.random((N, nE)) < (p_E * K[:, :nE])).astype(np.float64)
        np.fill_diagonal(mE[:, :nE], 0.0)
        A[:, :nE] = (W[:, :nE] * mE) / p_E

    if p_I >= 1.0:
        A[:, nE:] = W[:, nE:] * K[:, nE:]
    else:
        mI = (rng.random((N, N - nE)) < (p_I * K[:, nE:])).astype(np.float64)
        for j in range(N - nE):
            mI[nE + j, j] = 0.0
        A[:, nE:] = (W[:, nE:] * mI) / p_I
    return A


# =============================================================================
# 3. RESERVOIR BENCHMARK (MEMORY CAPACITY + NARMA-5)
# =============================================================================

def ridge_r2(X_train, y_train, X_test, y_test, lam: float = 1e-4) -> float:
    T_tr, N = X_train.shape
    Xa = np.hstack([X_train, np.ones((T_tr, 1))])
    Xb = np.hstack([X_test, np.ones((X_test.shape[0], 1))])
    reg = lam * np.eye(N + 1)
    reg[-1, -1] = 0.0
    w = la.solve(Xa.T @ Xa + reg, Xa.T @ y_train, assume_a="pos")
    pred = Xb @ w
    var = float(np.var(y_test))
    if var < 1e-12:
        return 0.0
    return max(0.0, 1.0 - float(np.mean((y_test - pred) ** 2)) / var)


def rk4_drive(A: np.ndarray, g: float, u: np.ndarray, b_in: np.ndarray, b_tonic=None):
    T, N = len(u), A.shape[0]
    x = np.zeros(N, dtype=np.float64)
    X = np.zeros((T, N), dtype=np.float64)
    dt = 0.1
    gA = g * A
    bt = 0.0 if b_tonic is None else b_tonic
    for t in range(T):
        inp = b_in * u[t]
        for _ in range(4):
            k1 = -x + gA @ np.tanh(x + bt) + inp
            x2 = x + 0.5 * dt * k1
            k2 = -x2 + gA @ np.tanh(x2 + bt) + inp
            x3 = x + 0.5 * dt * k2
            k3 = -x3 + gA @ np.tanh(x3 + bt) + inp
            x4 = x + dt * k3
            k4 = -x4 + gA @ np.tanh(x4 + bt) + inp
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        X[t] = x
    return X


def narma5_target(u: np.ndarray) -> np.ndarray:
    y = np.zeros(len(u), dtype=np.float64)
    for t in range(5, len(u)):
        y[t] = 0.3 * y[t - 1] + 0.05 * y[t - 1] * np.sum(y[t - 5 : t]) + 1.5 * u[t - 5] * u[t - 1] + 0.1
    return y


RES_T_WASH, RES_T_TRAIN, RES_T_TEST = 120, 420, 280


def make_reservoir_drive(N: int, rng: np.random.Generator) -> dict:
    """Inputs shared by every layout (or c value) within a seed (paired comparison)."""
    T_tot = RES_T_WASH + RES_T_TRAIN + RES_T_TEST
    b_in = rng.standard_normal(N)
    b_in /= np.linalg.norm(b_in)
    u_n = rng.uniform(0.0, 0.5, size=T_tot)
    return {
        "b_in": b_in,
        "u_mc": rng.uniform(-0.35, 0.35, size=T_tot),
        "u_n": u_n,
        "y_n": narma5_target(u_n),
        "b_tonic": rng.uniform(-0.35, 0.35, size=N),
    }


def evaluate_reservoir(A: np.ndarray, max_re: float, drive: dict):
    """g is set to 0.9 / max Re(lambda): each network sits at the same distance below its linear instability."""
    g_edge = 0.90 / max(max_re, 0.15)
    T_wash, T_tr = RES_T_WASH, RES_T_TRAIN
    T_tot = RES_T_WASH + RES_T_TRAIN + RES_T_TEST
    u_mc = drive["u_mc"]
    X_mc = rk4_drive(A, g_edge, u_mc, drive["b_in"])
    X_tr, X_te = X_mc[T_wash : T_wash + T_tr], X_mc[T_wash + T_tr :]

    Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, T_tr - 1)
    ev = np.maximum(la.eigvalsh(cov), 0.0)
    pr = float((ev.sum() ** 2) / max(np.sum(ev * ev), 1e-12))

    mc = 0.0
    for k in range(1, 26):
        mc += ridge_r2(
            X_tr, u_mc[T_wash - k : T_wash + T_tr - k],
            X_te, u_mc[T_wash + T_tr - k : T_tot - k],
            lam=1e-4,
        )

    y_n = drive["y_n"]
    X_n = rk4_drive(A, g_edge, 1.4 * (drive["u_n"] - 0.25), drive["b_in"], b_tonic=drive["b_tonic"])
    narma5 = ridge_r2(
        X_n[T_wash : T_wash + T_tr], y_n[T_wash : T_wash + T_tr],
        X_n[T_wash + T_tr :], y_n[T_wash + T_tr :],
        lam=1e-4,
    )
    return {"g_edge": float(g_edge), "mc": float(mc), "pr": pr, "narma5": float(narma5)}


# =============================================================================
# 4. CURRENT-BASED LIF NETWORK WITH MATCHED MEAN E RATE
# =============================================================================

LIF_DT_MS = 0.5
LIF_WASH_STEPS = 1000            # 0.5 s discarded (Poisson ignition transient lasts ~0.4 s)
LIF_REC_STEPS = 4000             # 2.0 s analysed -> 2000 readout samples at 1 ms
STIM_CUTOFF_HZ = 10.0
STIM_RMS = 0.138                 # RMS of the earlier 0.16*(sin 3 Hz + 0.7 cos 7 Hz) drive
DECODE_LAGS_MS = (0, 10, 20, 30, 40, 50, 60, 80, 100)
DECODE_RIDGE_LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)
TARGET_HZ, TOL_HZ = 15.0, 2.0
CAL_BRACKET, CAL_ITERS = (-4.0, 14.0), 10


def bandlimited_stimulus(rng: np.random.Generator, n_steps: int) -> np.ndarray:
    """
    Zero-mean Gaussian noise, low-passed to <= STIM_CUTOFF_HZ, scaled to STIM_RMS.
    A time-shifted copy is not a linear combination of the unshifted signal, so
    decoding s(t - lag) requires the network to carry past input.
    """
    X = np.fft.rfft(rng.standard_normal(n_steps))
    f = np.fft.rfftfreq(n_steps, d=LIF_DT_MS / 1000.0)
    X[(f == 0.0) | (f > STIM_CUTOFF_HZ)] = 0.0
    y = np.fft.irfft(X, n=n_steps)
    return STIM_RMS * y / np.std(y)


def make_lif_drive(N: int, rng: np.random.Generator) -> dict:
    """Stimulus, input weights, bias heterogeneity and initial voltages, shared by all layouts in a seed."""
    b_in = rng.standard_normal(N)
    return {
        "stim": bandlimited_stimulus(rng, LIF_WASH_STEPS + LIF_REC_STEPS),
        "I_het": 0.05 * rng.standard_normal(N),
        "b_in": b_in / np.std(b_in),
        "V0": rng.uniform(0.0, 0.9, size=N),
    }


def simulate_lif(A: np.ndarray, g: float, I_shift: float, drive: dict, record: bool = True):
    """Euler LIF, dt = 0.5 ms; tau_m 20 ms, tau_syn 5 ms, readout filter 25 ms, 2 ms refractory."""
    N = A.shape[0]
    nE = 3 * N // 4
    dt = LIF_DT_MS
    decay_m = np.exp(-dt / 20.0)
    decay_s = np.exp(-dt / 5.0)
    decay_r = np.exp(-dt / 25.0)
    stim, b_in = drive["stim"], drive["b_in"]
    T_steps = LIF_WASH_STEPS + LIF_REC_STEPS

    I_base = 1.12 + I_shift + drive["I_het"]
    V = drive["V0"].copy()
    I_syn = np.zeros(N, dtype=np.float64)
    ref = np.zeros(N, dtype=np.int32)
    r_filt = np.zeros(N, dtype=np.float64)
    spk_E = np.zeros(nE, dtype=np.float64)
    R_mat = np.zeros((LIF_REC_STEPS // 2, N), dtype=np.float64) if record else None
    rec_i = 0

    for t in range(T_steps):
        I_tot = I_base + I_syn + b_in * stim[t]
        act = ref == 0
        V[act] = V[act] * decay_m + I_tot[act] * (1.0 - decay_m)
        ref = np.maximum(ref - 1, 0)
        spiked = V >= 1.0
        if np.any(spiked):
            V[spiked] = 0.0
            ref[spiked] = 4
            I_syn = I_syn * decay_s + (g / 5.0) * A[:, spiked].sum(axis=1)
            r_filt = r_filt * decay_r + spiked.astype(np.float64)
            if t >= LIF_WASH_STEPS:
                spk_E += spiked[:nE]
        else:
            I_syn *= decay_s
            r_filt *= decay_r
        if record and t >= LIF_WASH_STEPS and (t - LIF_WASH_STEPS) % 2 == 0:
            R_mat[rec_i] = r_filt
            rec_i += 1

    rates_E = spk_E / (LIF_REC_STEPS * dt / 1000.0)
    return rates_E, R_mat


def _ridge_prep(X: np.ndarray):
    mu = X.mean(axis=0)
    Xc = X - mu
    evals, V = la.eigh(Xc.T @ Xc)
    return mu, Xc, np.maximum(evals, 0.0), V


def _ridge_predict(P, y: np.ndarray, lam: float, X_new: np.ndarray) -> np.ndarray:
    mu, Xc, evals, V = P
    y_mu = float(y.mean())
    w = V @ ((V.T @ (Xc.T @ (y - y_mu))) / (evals + lam))
    return (X_new - mu) @ w + y_mu


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    var = float(np.var(y))
    return 0.0 if var < 1e-12 else 1.0 - float(np.mean((y - pred) ** 2)) / var


def lagged_decode(R: np.ndarray, s: np.ndarray) -> dict:
    """
    Ridge-decode s(t - lag) from the filtered rates r(t), 1 ms bins.
    Train rows t in [Lmax, n/2) and test rows t in [n/2 + Lmax, n), so all training
    rows and targets precede the midpoint and all test rows and targets follow it.
    The ridge penalty is picked per lag on the last 25% of the training rows (never
    on test data), then the model is refit on all training rows. Test R^2 is clipped at 0.
    """
    n = len(s)
    half = n // 2
    Lmax = max(DECODE_LAGS_MS)
    tr = np.arange(Lmax, half)
    te = np.arange(half + Lmax, n)
    n_fit = int(round(0.75 * len(tr)))
    fit, val = tr[:n_fit], tr[n_fit:]
    P_fit, P_tr = _ridge_prep(R[fit]), _ridge_prep(R[tr])

    r2s, lams = [], []
    for lag in DECODE_LAGS_MS:
        val_scores = [_r2(s[val - lag], _ridge_predict(P_fit, s[fit - lag], lam, R[val])) for lam in DECODE_RIDGE_LAMS]
        lam = DECODE_RIDGE_LAMS[int(np.argmax(val_scores))]
        r2s.append(max(0.0, _r2(s[te - lag], _ridge_predict(P_tr, s[tr - lag], lam, R[te]))))
        lams.append(lam)
    i_pk = int(np.argmax(r2s))
    x = np.asarray(DECODE_LAGS_MS, dtype=np.float64)
    y = np.asarray(r2s)
    return {
        "r2_by_lag": r2s,
        "ridge_lam_by_lag": lams,
        "r2_lag0": r2s[0],
        "r2_peak": r2s[i_pk],
        "peak_lag_ms": float(DECODE_LAGS_MS[i_pk]),
        # area under the R^2(lag) curve, 0-100 ms (trapezoid rule); 100 = perfect at every lag
        "decode_capacity_ms": float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))),
    }


def calibrate_and_run(A: np.ndarray, g: float, drive: dict):
    """
    Bisect the baseline-current offset I_shift so the mean E rate over the full
    analysed window is TARGET_HZ. Every bisection step is a full-length run, and the
    run closest to target is the one analysed (no separate short calibration run).
    """
    lo, hi = CAL_BRACKET
    best = None
    for _ in range(CAL_ITERS):
        mid = 0.5 * (lo + hi)
        rates_E, R = simulate_lif(A, g, mid, drive, record=True)
        m = float(np.mean(rates_E))
        if best is None or abs(m - TARGET_HZ) < abs(best[1] - TARGET_HZ):
            best = (mid, m, rates_E, R)
        if m < TARGET_HZ:
            lo = mid
        else:
            hi = mid
    return best


def evaluate_matched_lif(A: np.ndarray, gains, drive: dict) -> dict:
    s_rec = drive["stim"][LIF_WASH_STEPS::2]
    out = {}
    for g in gains:
        I_shift, m_rate, rates_E, R = calibrate_and_run(A, g, drive)
        out[str(g)] = {
            "I_shift": float(I_shift),
            "mean_rate_E": m_rate,
            "calibrated": bool(abs(m_rate - TARGET_HZ) <= TOL_HZ),
            "std_rate_E_across_cells": float(np.std(rates_E)),
            "hotspot_80_pct": float(100.0 * np.mean(rates_E > 80.0)),
            "silent_1_pct": float(100.0 * np.mean(rates_E < 1.0)),
            **lagged_decode(R, s_rec),
        }
    return out


# =============================================================================
# 5. PLOTTING STYLE (light surface; palette validated for colour-vision deficiency)
# =============================================================================

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#9a9a9a", "#e7e7e7", "#c2c2c2", "#ffffff"
COLORS = {
    "Poisson": "#257de0",
    "1-SHU": "#ec4647",
    "Local Homotype": "#00b894",
    "Indep E+I": "#f2a600",
    "Crystal E+I": "#008a17",
}
MARKERS = {"Poisson": "o", "1-SHU": "s", "Local Homotype": "D", "Indep E+I": "^", "Crystal E+I": "v"}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8, "legend.frameon": False, "legend.labelcolor": INK,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "text.color": INK, "font.family": "sans-serif",
    })


def line(ax, x, y, k, yerr=None, hollow=None, **kw):
    """Line + error bars; points listed in `hollow` get an open marker."""
    ax.errorbar(
        x, y, yerr=yerr, color=COLORS[k], marker=MARKERS[k], markeredgecolor=SURFACE,
        markeredgewidth=1.0, ecolor=COLORS[k], elinewidth=0.8, capsize=2, label=k, **kw,
    )
    if hollow is not None and np.any(hollow):
        h = np.asarray(hollow, dtype=bool)
        ax.plot(np.asarray(x)[h], np.asarray(y)[h], ls="none", marker=MARKERS[k],
                markerfacecolor=SURFACE, markeredgecolor=COLORS[k], markeredgewidth=1.6, zorder=5)


def grouped_bars(ax, groups, names, vals, errs):
    n = len(names)
    w = 0.8 / n
    x0 = np.arange(len(groups))
    for i, k in enumerate(names):
        ax.bar(
            x0 + (i - (n - 1) / 2) * w, vals[k], width=w, yerr=errs[k], color=COLORS[k],
            edgecolor=SURFACE, linewidth=1.0, label=k,
            error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5},
        )
    ax.set_xticks(x0)
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)


# =============================================================================
# 6. MAIN EXECUTION & 9-PANEL REPORT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="smoke test with fewer seeds (~1 min)")
    args = parser.parse_args()
    json_path, png_path = output_paths("final_controls", args.fast)

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    names = ["Poisson", "1-SHU", "Local Homotype", "Indep E+I", "Crystal E+I"]
    audit = SpectrumAudit()
    results = {
        "meta": {
            "script": Path(__file__).name, "rng_seed": SEED, "fast": args.fast,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "stats": "mean and sample SD (ddof=1) across seeds; std is null when n=1",
            "layout_order": "rows/cols 0..3N/4-1 are E, the rest I; A[i, j] is the weight from j to i",
        }
    }

    # -------------------------------------------------------------------------
    # CONTROL 1: ASYMMETRIC SPARSITY (N=512, CV=0.50, r=0.085)
    # -------------------------------------------------------------------------
    print("\n=== CONTROL 1: asymmetric Bernoulli sparsity (N=512, CV=0.50, r=0.085) ===", flush=True)
    S1 = 2 if args.fast else 4
    r_512_sp = 0.085
    regimes = [
        ("Dense", "E 1.0 / I 1.0", 1.0, 1.0),
        ("Sparse E, denser I", "E .20 / I .75", 0.20, 0.75),
        ("Matched sparse", "E .34 / I .34", 0.34, 0.34),
        ("Sparse I, denser E", "E .75 / I .20", 0.75, 0.20),
    ]
    acc1 = {reg[0]: {k: [] for k in names} for reg in regimes}
    saved_layouts_512 = []

    for s in range(S1):
        layouts = generate_5_layouts(512, rng, chi=0.33)
        saved_layouts_512.append(layouts)
        W = make_dale_weights(512, rng, cv=0.50)
        for label, _, pE, pI in regimes:
            for k in names:
                A = build_asym_sparse_matrix(layouts[k], W, r_512_sp, pE, pI, rng)
                mre, _ = audit.solve(A)
                acc1[label][k].append(mre)

    ctrl1 = {"kernel_r": r_512_sp, "weight_cv": 0.50, "regimes": {}}
    for label, probs, pE, pI in regimes:
        ctrl1["regimes"][label] = {
            "p_E": pE, "p_I": pI,
            "max_re": {k: summarize(acc1[label][k]) for k in names},
        }
        print(f"{label:20s} ({probs}) | "
              + " | ".join(f"{k[:5]}={np.mean(acc1[label][k]):.2f}" for k in names), flush=True)
    results["control1_asym_sparsity_512"] = ctrl1

    # -------------------------------------------------------------------------
    # CONTROL 2A: RADIAL STRUCTURE FACTOR S_I(k) AT N=512 (128 I CELLS)
    # -------------------------------------------------------------------------
    print("\n=== CONTROL 2A: inhibitory structure factor S_I(k) and order metrics (N=512) ===", flush=True)
    sk_curves = {}
    sk_configs = [
        ("Poisson (c = 0)", 0.0, "local"),
        ("Exclusion c = 0.85", 0.85, "local"),
        ("Exclusion c = 1.05", 1.05, "local"),
        ("Local Homotype (c = 1.38)", 1.38, "local"),
        ("Indep E+I (stealthy)", None, "fourier"),
    ]
    for label, param, kind in sk_configs:
        s_bins_all, s_lows, nncvs, psis = [], [], [], []
        for s in range(S1):
            base_I = saved_layouts_512[s]["Poisson"][384:]
            if kind == "fourier":
                pts_I = saved_layouts_512[s]["Indep E+I"][384:]
            elif param == 1.38:
                pts_I = saved_layouts_512[s]["Local Homotype"][384:]
            elif param == 0.0:
                pts_I = base_I
            else:
                pts_I = optimize_local_homotype(base_I.copy(), rng, c_scale=param)
            kc, sm, slow = radial_structure_factor(pts_I, n_max=16, n_bins=18)
            nncv, psi = disorder_metrics(pts_I)
            s_bins_all.append(sm)
            s_lows.append(slow)
            nncvs.append(nncv)
            psis.append(psi)
        sk_curves[label] = {
            "k_over_2pi_sqrtM": kc,
            "S": summarize_curve(s_bins_all),
            "S_low": summarize(s_lows),
            "nn_cv": summarize(nncvs),
            "psi_global": summarize(psis),
        }
        print(f"{label:26s} | S_I(low)={np.mean(s_lows):.4f} | nnCV={np.mean(nncvs):.3f} | Psi={np.mean(psis):.3f}",
              flush=True)
    results["control2a_structure_factor_512"] = sk_curves

    # -------------------------------------------------------------------------
    # CONTROL 2B: EXCLUSION-RADIUS SWEEP (N=256)
    # -------------------------------------------------------------------------
    print("\n=== CONTROL 2B: exclusion-radius sweep c = 0 .. 1.55 (N=256) ===", flush=True)
    c_grid = [0.0, 0.55, 0.85, 1.05, 1.25, 1.38, 1.55]
    S2 = 2 if args.fast else 4
    r_256 = 0.14 * np.sqrt(24.0 / 256.0)
    m_keys = ("re", "re_frob", "mc", "pr", "narma5", "g_edge", "S_I_low", "psi_I", "nncv_I")
    acc2b = {c: {m: [] for m in m_keys} for c in c_grid}
    for s in range(S2):
        # one base point set, weight matrix and input drive per seed, shared across all c
        base = rng.random((256, 2))
        W = make_dale_weights(256, rng, cv=0.35)
        drive = make_reservoir_drive(256, rng)
        frob_ref = None
        for c in c_grid:
            loc_E = optimize_local_homotype(base[:192].copy(), rng, c_scale=c)
            loc_I = optimize_local_homotype(base[192:].copy(), rng, c_scale=c)
            pts = np.vstack([loc_E, loc_I])
            _, _, slow_i = radial_structure_factor(loc_I, n_max=10, n_bins=12)
            nncv_i, psi_i = disorder_metrics(loc_I)
            A = build_asym_sparse_matrix(pts, W, r_256, 1.0, 1.0, rng)
            frob = float(np.linalg.norm(A))
            if frob_ref is None:  # c = 0 (Poisson) comes first
                frob_ref = frob
            mre, _ = audit.solve(A)
            res = evaluate_reservoir(A, mre, drive)
            a = acc2b[c]
            a["re"].append(mre)
            a["re_frob"].append(mre * frob_ref / frob)
            a["mc"].append(res["mc"])
            a["pr"].append(res["pr"])
            a["narma5"].append(res["narma5"])
            a["g_edge"].append(res["g_edge"])
            a["S_I_low"].append(slow_i)
            a["psi_I"].append(psi_i)
            a["nncv_I"].append(nncv_i)
    ctrl2b = {"kernel_r": float(r_256), "c_values": {}}
    for c in c_grid:
        a = acc2b[c]
        ctrl2b["c_values"][f"{c:.2f}"] = {
            "packing_fraction_nominal": float(0.25 * np.pi * c * c),
            "max_re": summarize(a["re"]),
            "max_re_frob_matched": summarize(a["re_frob"]),
            "mc": summarize(a["mc"]),
            "pr": summarize(a["pr"]),
            "narma5": summarize(a["narma5"]),
            "g_edge": summarize(a["g_edge"]),
            "S_I_low": summarize(a["S_I_low"]),
            "psi_I": summarize(a["psi_I"]),
            "nn_cv_I": summarize(a["nncv_I"]),
        }
        print(
            f"c={c:.2f} (phi={0.25 * np.pi * c * c:.2f}) | S_I(low)={np.mean(a['S_I_low']):.3f} | "
            f"Psi_I={np.mean(a['psi_I']):.2f} | Re={np.mean(a['re']):.2f} (frob-matched {np.mean(a['re_frob']):.2f}) | "
            f"MC={np.mean(a['mc']):.2f} | NARMA={np.mean(a['narma5']):.3f}",
            flush=True,
        )
    results["control2b_radius_sweep_256"] = ctrl2b

    # -------------------------------------------------------------------------
    # CONTROL 3: MATCHED-RATE (15 Hz) 512-NEURON LIF NETWORK
    # -------------------------------------------------------------------------
    print("\n=== CONTROL 3: LIF at matched mean E rate (15 Hz), N=512 ===", flush=True)
    S3 = min(S1, 2 if args.fast else 3)
    r_512_lif = 0.14 * np.sqrt(24.0 / 512.0)
    gains = [8, 12, 16]
    scalar_keys = ("I_shift", "mean_rate_E", "std_rate_E_across_cells", "hotspot_80_pct", "silent_1_pct",
                   "r2_lag0", "r2_peak", "peak_lag_ms", "decode_capacity_ms")
    acc3 = {k: {str(g): {m: [] for m in scalar_keys + ("calibrated", "r2_by_lag")} for g in gains} for k in names}
    for s in range(S3):
        layouts = saved_layouts_512[s]
        W = make_dale_weights(512, rng, cv=0.35)
        drive = make_lif_drive(512, rng)
        for k in names:
            A = build_asym_sparse_matrix(layouts[k], W, r_512_lif, 1.0, 1.0, rng)
            out = evaluate_matched_lif(A, gains, drive)
            for g in gains:
                for m in acc3[k][str(g)]:
                    acc3[k][str(g)][m].append(out[str(g)][m])

    ctrl3 = {
        "params": {
            "gains": gains, "target_rate_hz": TARGET_HZ, "calibrated_if_within_hz": TOL_HZ,
            "bisection_bracket": list(CAL_BRACKET), "bisection_iters": CAL_ITERS,
            "wash_ms": LIF_WASH_STEPS * LIF_DT_MS, "analysed_ms": LIF_REC_STEPS * LIF_DT_MS,
            "stimulus": f"Gaussian noise low-passed to {STIM_CUTOFF_HZ} Hz, RMS {STIM_RMS}",
            "decode_lags_ms": list(DECODE_LAGS_MS),
        },
        "layouts": {},
    }
    for k in names:
        ctrl3["layouts"][k] = {}
        for g in gains:
            a = acc3[k][str(g)]
            ctrl3["layouts"][k][str(g)] = {
                **{m: summarize(a[m]) for m in scalar_keys},
                "calibrated": a["calibrated"],
                "n_calibrated": int(sum(a["calibrated"])),
                "r2_by_lag": summarize_curve(a["r2_by_lag"]),
            }
        d16 = ctrl3["layouts"][k]["16"]
        print(
            f"{k:15s} @ g=16 | E rate={d16['mean_rate_E']['mean']:5.1f} Hz (calibrated {d16['n_calibrated']}/{S3}) | "
            f">80 Hz={d16['hotspot_80_pct']['mean']:4.1f}% | <1 Hz={d16['silent_1_pct']['mean']:4.1f}% | "
            f"R2 lag0={d16['r2_lag0']['mean']:.3f} | capacity={d16['decode_capacity_ms']['mean']:.1f} ms",
            flush=True,
        )
    results["control3_matched_rate_lif_512"] = ctrl3
    results["audit"] = audit.as_dict(time.time() - t0)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # -------------------------------------------------------------------------
    # 9-PANEL REPORT
    # -------------------------------------------------------------------------
    setup_style()
    fig, axes = plt.subplots(3, 3, figsize=(16, 13.5), dpi=150)

    # (a) asymmetric sparsity
    ax = axes[0, 0]
    grouped_bars(
        ax, [f"{lbl}\n({probs})" for lbl, probs, _, _ in regimes], names,
        {k: [ctrl1["regimes"][lbl]["max_re"][k]["mean"] for lbl, *_ in regimes] for k in names},
        {k: [sd(ctrl1["regimes"][lbl]["max_re"][k]) for lbl, *_ in regimes] for k in names},
    )
    ax.tick_params(axis="x", labelsize=7.8)
    ax.set_title("a. Asymmetric sparsity (N=512, CV 0.50)")
    ax.set_ylabel("max Re(λ), raw  (lower = more stable)")
    ax.legend(loc="upper left")

    # (b) S_I(k)
    ax = axes[0, 1]
    sk_style = {
        "Poisson (c = 0)": (COLORS["Poisson"], "-", 2.0),
        "Exclusion c = 0.85": (MUTED, ":", 1.4),
        "Exclusion c = 1.05": (MUTED, "--", 1.4),
        "Local Homotype (c = 1.38)": (COLORS["Local Homotype"], "-", 2.0),
        "Indep E+I (stealthy)": (COLORS["Indep E+I"], "-", 2.0),
    }
    s_max = 0.0
    for lbl, _, _ in sk_configs:
        d = sk_curves[lbl]
        col, ls, lw = sk_style[lbl]
        ax.plot(d["k_over_2pi_sqrtM"], d["S"]["mean"], color=col, ls=ls, lw=lw,
                label=f"{lbl}: S_low {d['S_low']['mean']:.3f}, Ψ {d['psi_global']['mean']:.2f}")
        s_max = max(s_max, max(d["S"]["mean"]))
    ax.axhline(1.0, color=AXIS, lw=1.0, ls="--")
    ax.set_ylim(0, 1.08 * s_max)
    ax.set_title("b. Inhibitory structure factor S_I(k) (N=512, 128 I cells)")
    ax.set_xlabel("|k| / (2π√M)")
    ax.set_ylabel("S_I(k)  (→ 0 at low k = suppressed density fluctuations)")
    ax.legend(loc="upper left", fontsize=7.2)

    # (c)-(e) radius sweep
    cv = ctrl2b["c_values"]
    keys_c = [f"{c:.2f}" for c in c_grid]
    lh = COLORS["Local Homotype"]

    def sweep(ax, metric, label=None, ls="-", marker="D"):
        ys = [cv[kc][metric] for kc in keys_c]
        ax.errorbar(c_grid, [y["mean"] for y in ys], yerr=[sd(y) for y in ys], color=lh, ls=ls, marker=marker,
                    markeredgecolor=SURFACE, ecolor=lh, elinewidth=0.8, capsize=2, label=label)

    sweep_axes = (axes[0, 2], axes[1, 0], axes[1, 1])
    for ax in sweep_axes:
        ax.axvline(1.034, color=MUTED, lw=1.0, ls="--")
        ax.axvline(1.38, color=AXIS, lw=1.0, ls=":")
        ax.set_xlabel("Exclusion scale c  (contact distance c/√M; 0 = Poisson)")
        ax.text(1.034, 0.02, "φ=0.84 ", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.2, ha="right")
        ax.text(1.38, 0.02, " c=1.38", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.2)

    ax = axes[0, 2]
    sweep(ax, "max_re", "raw")
    sweep(ax, "max_re_frob_matched", "‖A‖_F matched to c = 0", ls="--", marker="o")
    ax.set_title("c. Exclusion sweep: max Re(λ) (N=256)")
    ax.set_ylabel("max Re(λ)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    sweep(ax, "mc")
    ax.set_title("d. Exclusion sweep: memory capacity, lags 1–25")
    ax.set_ylabel("MC = Σ R²(k)")

    ax = axes[1, 1]
    sweep(ax, "narma5")
    ax.set_title("e. Exclusion sweep: NARMA-5")
    ax.set_ylabel("Held-out R²")

    # (f)-(h) matched-rate LIF vs gain
    L3 = ctrl3["layouts"]
    for ax, metric, title, ylab in [
        (axes[1, 2], "mean_rate_E", "f. LIF: achieved mean E rate (target 15 Hz)", "Mean E rate (Hz)"),
        (axes[2, 0], "hotspot_80_pct", "g. LIF at matched rate: E cells > 80 Hz", "% of E cells"),
        (axes[2, 1], "silent_1_pct", "h. LIF at matched rate: silent E cells (< 1 Hz)", "% of E cells"),
    ]:
        if metric == "mean_rate_E":
            ax.axhspan(TARGET_HZ - TOL_HZ, TARGET_HZ + TOL_HZ, color=GRID, zorder=0)
        for k in names:
            ys = [L3[k][str(g)][metric] for g in gains]
            uncal = [L3[k][str(g)]["n_calibrated"] < S3 for g in gains]
            line(ax, gains, [y["mean"] for y in ys], k, yerr=[sd(y) for y in ys], hollow=uncal)
        ax.set_xticks(gains)
        ax.set_xlabel("Synaptic gain g")
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend(title="open marker: ≥1 seed outside 15 ± 2 Hz" if metric == "mean_rate_E" else None,
                  title_fontsize=7.2)

    # (i) decoding vs lag at g = 16
    ax = axes[2, 2]
    for k in names:
        cur = L3[k]["16"]["r2_by_lag"]
        line(ax, list(DECODE_LAGS_MS), cur["mean"], k, yerr=cur["std"])
    ax.set_xticks(list(DECODE_LAGS_MS))
    ax.set_ylim(0, 1)
    ax.set_title("i. LIF at matched rate, g = 16: decoding s(t − lag)")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Held-out R²")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    au = results["audit"]
    fig.suptitle(
        "Spatial E/I layouts: controls"
        + ("  [--fast]" if args.fast else "")
        + f"\nmean ± SD across seeds  ·  {au['total_eig_solves']} eigendecompositions, "
        f"max leading-eigenpair residual {au['max_leading_eigpair_rel_residual']:.1e}  ·  {au['elapsed_sec']} s",
        fontsize=12, x=0.01, ha="left", color=INK,
    )
    fig.savefig(png_path, dpi=150)
    print(f"\nDONE in {au['elapsed_sec']}s | max trace err {au['max_trace_err']:.2e} | "
          f"max eigpair residual {au['max_leading_eigpair_rel_residual']:.2e}")
    print(f"Saved: {png_path.relative_to(HERE)} and {json_path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
