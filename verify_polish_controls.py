#!/usr/bin/env python3
"""
Spatial E/I layout controls: size dispersity and E-I soma exclusion (script 3 of 3).

Same network family as verify_indep_ei.py. Compares five 2D layouts:

  Poisson            uniform random positions
  Local Poly         same-species soft-disk repulsion, +/-12% size polydispersity, c = 1.38
                     (the "Local Homotype" layout of scripts 1 and 2)
  Local Bidisperse   same-species repulsion with a 50:50 mixture of diameters 1 : 1.4,
                     c = 1.24 (a standard recipe for suppressing crystallisation)
  Local Bio-Full     bidisperse same-species repulsion plus a cross-species E-I
                     exclusion distance soma_c / sqrt(N) (soma_c = 0.88, penalty weight 2)
  Crystal E+I        square lattice, I on a sublattice of doubled spacing

Part 1 (N = 256): I-cell structure metrics (low-k S_I, bond-orientational order Psi),
                  max Re(lambda), rate-reservoir memory capacity / NARMA-5 / PR.
Part 2 (N = 512): structure metrics, minimum E-I distance, max Re(lambda), and a
                  current-based LIF network with the mean E rate bisected to 15 Hz
                  for every (layout, gain, seed); cells missing 15 +/- 2 Hz are flagged.

Outputs (written next to this script)
  results/polish_controls_results.json, figures/polish_controls_report.png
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
from matplotlib.patches import Patch

SEED = 20261201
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
# 1. GEOMETRY, STRUCTURE FACTOR & ORDER METRICS
# =============================================================================

def torus_diff(pts_a: np.ndarray, pts_b: np.ndarray = None) -> np.ndarray:
    if pts_b is None:
        pts_b = pts_a
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    diff -= np.round(diff)
    return diff


def torus_dist_sq(pts: np.ndarray) -> np.ndarray:
    diff = torus_diff(pts)
    return np.sum(diff * diff, axis=-1)


def low_k_structure_factor(pts: np.ndarray, n_max: int = 12) -> float:
    """Mean S(k) over half-space lattice wavevectors with |k| / (2 pi sqrt(M)) <= 0.35."""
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
    mask = kmag <= 0.35
    K_low = K[mask] if np.any(mask) else K[:4]
    phase = pts @ K_low.T
    C = np.cos(phase).sum(axis=0)
    D = np.sin(phase).sum(axis=0)
    return float(np.mean((C * C + D * D) / M))


def disorder_metrics(pts: np.ndarray):
    """
    Nearest-neighbour distance CV, and global bond-orientational order
    Psi = max(|<psi_4>|, |<psi_6>|) (~0 isotropic disorder, 1 single defect-free grain).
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
    psi = float(max(abs(np.mean(psi4_list)), abs(np.mean(psi6_list))))
    return nn_cv, psi


def min_ei_distance(pts: np.ndarray, nE: int) -> float:
    """Smallest E-I distance, in units of the mean spacing 1/sqrt(N)."""
    diff = torus_diff(pts[:nE], pts[nE:])
    d = np.sqrt(np.sum(diff * diff, axis=-1))
    return float(np.min(d) * np.sqrt(pts.shape[0]))


# =============================================================================
# 2. LOCAL LAYOUT OPTIMISERS
# =============================================================================

def _homotype_loss_grad(X: np.ndarray, R_pair: np.ndarray):
    diff = torus_diff(X)
    dist2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    dist = np.sqrt(dist2)
    mask = dist < R_pair
    if not np.any(mask):
        return 0.0, np.zeros_like(X)
    overlap = np.where(mask, 1.0 - dist / R_pair, 0.0)
    loss = 0.25 * float(np.sum(overlap * overlap))
    safe_dist = np.where(mask, np.maximum(dist, 1e-8), 1.0)
    coeff = np.where(mask, -overlap / (safe_dist * R_pair), 0.0)
    grad = np.sum(coeff[:, :, None] * diff, axis=1)
    return loss, grad


def _make_diameters(M: int, c_scale: float, mode: str, rng: np.random.Generator):
    """Pairwise contact distances. Both modes have nominal packing fraction ~ (pi/4) c^2."""
    if mode == "poly12":
        d = (c_scale / np.sqrt(M)) * rng.uniform(0.88, 1.12, size=M)
    elif mode == "bidisperse":
        # 50:50 mixture of diameters 1 : 1.4, scaled so mean(d^2) = c^2 / M
        d_small = c_scale / np.sqrt(1.48 * M)
        d_large = 1.4 * d_small
        d = np.empty(M, dtype=np.float64)
        half = M // 2
        d[:half] = d_small
        d[half:] = d_large
        rng.shuffle(d)
    else:
        raise ValueError(mode)
    return 0.5 * (d[:, None] + d[None, :])


def optimize_single_species(
    pts_init: np.ndarray, rng: np.random.Generator, c_scale: float, mode: str, maxiter: int = 100
) -> np.ndarray:
    M = pts_init.shape[0]
    R_pair = _make_diameters(M, c_scale, mode, rng)

    def fg(flat):
        loss, grad = _homotype_loss_grad(flat.reshape(M, 2), R_pair)
        return loss, grad.ravel()

    res = minimize(
        fg, pts_init.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    return res.x.reshape(M, 2) % 1.0


def optimize_bio_full(
    pts_init: np.ndarray, nE: int, rng: np.random.Generator,
    c_scale: float = 1.24, soma_c: float = 0.88, maxiter: int = 110
) -> np.ndarray:
    """
    Joint optimisation of
      - separate bidisperse (1 : 1.4) same-species repulsion for E and for I, and
      - a soft cross-species exclusion: E-I pairs closer than d_soma = soma_c / sqrt(N)
        are penalised (weight 2), standing in for the fact that cell bodies cannot overlap.
    """
    N = pts_init.shape[0]
    R_E = _make_diameters(nE, c_scale, "bidisperse", rng)
    R_I = _make_diameters(N - nE, c_scale, "bidisperse", rng)
    d_soma = soma_c / np.sqrt(N)
    w_soma = 2.0

    def fg(flat):
        X = flat.reshape(N, 2)
        XE, XI = X[:nE], X[nE:]
        lE, gE = _homotype_loss_grad(XE, R_E)
        lI, gI = _homotype_loss_grad(XI, R_I)

        diff_EI = torus_diff(XE, XI)  # (nE, nI, 2), each E-I pair once
        dist_EI = np.sqrt(np.sum(diff_EI * diff_EI, axis=-1))
        mask = dist_EI < d_soma
        lS = 0.0
        if np.any(mask):
            ov = np.where(mask, 1.0 - dist_EI / d_soma, 0.0)
            lS = 0.5 * float(np.sum(ov * ov))
            safe_d = np.where(mask, np.maximum(dist_EI, 1e-8), 1.0)
            coeff = np.where(mask, -ov / (safe_d * d_soma), 0.0)
            gS_E = np.sum(coeff[:, :, None] * diff_EI, axis=1)
            gS_I = -np.sum(coeff[:, :, None] * diff_EI, axis=0)
            gE = gE + w_soma * gS_E
            gI = gI + w_soma * gS_I

        return lE + lI + w_soma * lS, np.vstack([gE, gI]).ravel()

    res = minimize(
        fg, pts_init.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    return res.x.reshape(N, 2) % 1.0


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


def generate_layouts(N: int, rng: np.random.Generator):
    nE = 3 * N // 4
    base = rng.random((N, 2))
    poly_E = optimize_single_species(base[:nE].copy(), rng, c_scale=1.38, mode="poly12")
    poly_I = optimize_single_species(base[nE:].copy(), rng, c_scale=1.38, mode="poly12")

    bi_E = optimize_single_species(base[:nE].copy(), rng, c_scale=1.24, mode="bidisperse")
    bi_I = optimize_single_species(base[nE:].copy(), rng, c_scale=1.24, mode="bidisperse")

    bio_full = optimize_bio_full(base.copy(), nE, rng, c_scale=1.24, soma_c=0.88)

    return {
        "Poisson": base.copy(),
        "Local Poly": np.vstack([poly_E, poly_I]),
        "Local Bidisperse": np.vstack([bi_E, bi_I]),
        "Local Bio-Full": bio_full,
        "Crystal E+I": make_crystal_ei_2d(N),
    }


# =============================================================================
# 3. DALE'S LAW MATRICES & RATE RESERVOIR
# =============================================================================

def make_dale_weights(N: int, rng: np.random.Generator, cv: float = 0.35) -> np.ndarray:
    """Log-normal Dale's-law weights; columns are presynaptic. E mean=+1, I mean=-3, diag=0."""
    nE = 3 * N // 4
    nI = N - nE
    sigma_ln = np.sqrt(np.log(1.0 + cv * cv))
    W = np.exp(sigma_ln * rng.standard_normal((N, N)) - 0.5 * sigma_ln * sigma_ln)
    np.fill_diagonal(W, 0.0)
    W[:, :nE] *= (nE * (N - 1)) / W[:, :nE].sum()
    W[:, nE:] *= -3.0 * (nI * (N - 1)) / W[:, nE:].sum()
    return W


def build_matrix(pts: np.ndarray, W: np.ndarray, r: float) -> np.ndarray:
    K = np.exp(-torus_dist_sq(pts) / (2.0 * r * r))
    np.fill_diagonal(K, 0.0)
    return W * K


def ridge_r2(X_tr, y_tr, X_te, y_te, lam: float = 1e-4) -> float:
    Xa = np.hstack([X_tr, np.ones((X_tr.shape[0], 1))])
    Xb = np.hstack([X_te, np.ones((X_te.shape[0], 1))])
    reg = lam * np.eye(Xa.shape[1])
    reg[-1, -1] = 0.0
    w = la.solve(Xa.T @ Xa + reg, Xa.T @ y_tr, assume_a="pos")
    var = float(np.var(y_te))
    if var < 1e-12:
        return 0.0
    return max(0.0, 1.0 - float(np.mean((y_te - Xb @ w) ** 2)) / var)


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
    """Inputs shared by every layout within a seed (paired comparison)."""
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

    mc = sum(
        ridge_r2(
            X_tr, u_mc[T_wash - k : T_wash + T_tr - k],
            X_te, u_mc[T_wash + T_tr - k : T_tot - k], lam=1e-4,
        )
        for k in range(1, 26)
    )

    y_n = drive["y_n"]
    X_n = rk4_drive(A, g_edge, 1.4 * (drive["u_n"] - 0.25), drive["b_in"], b_tonic=drive["b_tonic"])
    narma5 = ridge_r2(
        X_n[T_wash : T_wash + T_tr], y_n[T_wash : T_wash + T_tr],
        X_n[T_wash + T_tr :], y_n[T_wash + T_tr :], lam=1e-4,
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

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# Poisson / Local Poly / Crystal keep the colours they have in scripts 1-2
# ("Local Poly" is the "Local Homotype" layout there).
COLORS = {
    "Poisson": "#257de0",
    "Local Poly": "#00b894",
    "Local Bidisperse": "#ec4647",
    "Local Bio-Full": "#f2a600",
    "Crystal E+I": "#008a17",
}
MARKERS = {"Poisson": "o", "Local Poly": "D", "Local Bidisperse": "s", "Local Bio-Full": "^", "Crystal E+I": "v"}
SHORT = {"Poisson": "Poisson", "Local Poly": "Local\nPoly", "Local Bidisperse": "Local\nBidisperse",
         "Local Bio-Full": "Local\nBio-Full", "Crystal E+I": "Crystal\nE+I"}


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


def layout_bars(ax, names, vals, errs, offset=0.0, width=0.6, hatch=None, alpha=1.0):
    x = np.arange(len(names)) + offset
    ax.bar(
        x, vals, yerr=errs, width=width, color=[COLORS[k] for k in names], alpha=alpha,
        hatch=hatch, edgecolor=SURFACE, linewidth=1.0,
        error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2},
    )
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([SHORT[k] for k in names])
    ax.grid(axis="x", visible=False)


# =============================================================================
# 6. MAIN PIPELINE & 8-PANEL REPORT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="smoke test with fewer seeds (~1 min)")
    args = parser.parse_args()
    json_path, png_path = output_paths("polish_controls", args.fast)

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    names = ["Poisson", "Local Poly", "Local Bidisperse", "Local Bio-Full", "Crystal E+I"]
    audit = SpectrumAudit()
    results = {
        "meta": {
            "script": Path(__file__).name, "rng_seed": SEED, "fast": args.fast,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "stats": "mean and sample SD (ddof=1) across seeds; std is null when n=1",
            "layout_order": "rows/cols 0..3N/4-1 are E, the rest I; A[i, j] is the weight from j to i",
            "layouts": {
                "Local Poly": "same-species soft-disk repulsion, +/-12% polydisperse, c=1.38",
                "Local Bidisperse": "same-species repulsion, 50:50 diameters 1:1.4, c=1.24",
                "Local Bio-Full": "Local Bidisperse + E-I exclusion distance 0.88/sqrt(N), weight 2",
            },
        }
    }

    # -------------------------------------------------------------------------
    # PART 1: N=256 STRUCTURE + RATE RESERVOIR
    # -------------------------------------------------------------------------
    S256 = 2 if args.fast else 4
    r256 = 0.14 * np.sqrt(24.0 / 256.0)
    print(f"\n=== PART 1: structure and rate reservoir (N=256, {S256} seeds) ===", flush=True)
    p1_keys = ("S_I_low", "psi_I", "nn_cv_I", "max_re", "max_re_frob_matched", "mc", "pr", "narma5", "g_edge")
    acc256 = {k: {m: [] for m in p1_keys} for k in names}
    for s in range(S256):
        layouts = generate_layouts(256, rng)
        W = make_dale_weights(256, rng, cv=0.35)
        drive = make_reservoir_drive(256, rng)
        frob_ref = np.linalg.norm(build_matrix(layouts["Poisson"], W, r256))
        for k in names:
            pts = layouts[k]
            nncv, psi = disorder_metrics(pts[192:])
            A = build_matrix(pts, W, r256)
            mre, _ = audit.solve(A)
            res = evaluate_reservoir(A, mre, drive)
            a = acc256[k]
            a["S_I_low"].append(low_k_structure_factor(pts[192:], n_max=10))
            a["psi_I"].append(psi)
            a["nn_cv_I"].append(nncv)
            a["max_re"].append(mre)
            a["max_re_frob_matched"].append(mre * frob_ref / np.linalg.norm(A))
            for m in ("mc", "pr", "narma5", "g_edge"):
                a[m].append(res[m])

    part1 = {"kernel_r": float(r256), "layouts": {}}
    for k in names:
        part1["layouts"][k] = {m: summarize(acc256[k][m]) for m in p1_keys}
        d = part1["layouts"][k]
        print(
            f"  {k:17s} | S_I(low)={d['S_I_low']['mean']:.4f} | Psi_I={d['psi_I']['mean']:.3f} | "
            f"Re={d['max_re']['mean']:.2f} (frob-matched {d['max_re_frob_matched']['mean']:.2f}) | "
            f"MC={d['mc']['mean']:.2f} | PR={d['pr']['mean']:.2f} | NARMA={d['narma5']['mean']:.3f}",
            flush=True,
        )
    results["part1_n256"] = part1

    # -------------------------------------------------------------------------
    # PART 2: N=512 STRUCTURE + MATCHED-RATE LIF
    # -------------------------------------------------------------------------
    S512 = 2 if args.fast else 3
    r512 = 0.14 * np.sqrt(24.0 / 512.0)
    gains = [8, 12, 16]
    print(f"\n=== PART 2: structure and LIF at matched 15 Hz (N=512, {S512} seeds) ===", flush=True)
    st_keys = ("S_I_low", "psi_I", "nn_cv_I", "min_ei_dist", "max_re", "max_re_frob_matched")
    lif_keys = ("I_shift", "mean_rate_E", "std_rate_E_across_cells", "hotspot_80_pct", "silent_1_pct",
                "r2_lag0", "r2_peak", "peak_lag_ms", "decode_capacity_ms")
    acc_st = {k: {m: [] for m in st_keys} for k in names}
    acc_lif = {k: {str(g): {m: [] for m in lif_keys + ("calibrated", "r2_by_lag")} for g in gains} for k in names}
    for s in range(S512):
        layouts = generate_layouts(512, rng)
        W = make_dale_weights(512, rng, cv=0.35)
        drive = make_lif_drive(512, rng)
        frob_ref = np.linalg.norm(build_matrix(layouts["Poisson"], W, r512))
        for k in names:
            pts = layouts[k]
            nncv, psi = disorder_metrics(pts[384:])
            A = build_matrix(pts, W, r512)
            mre, _ = audit.solve(A)
            a = acc_st[k]
            a["S_I_low"].append(low_k_structure_factor(pts[384:], n_max=14))
            a["psi_I"].append(psi)
            a["nn_cv_I"].append(nncv)
            a["min_ei_dist"].append(min_ei_distance(pts, 384))
            a["max_re"].append(mre)
            a["max_re_frob_matched"].append(mre * frob_ref / np.linalg.norm(A))

            out = evaluate_matched_lif(A, gains, drive)
            for g in gains:
                for m in acc_lif[k][str(g)]:
                    acc_lif[k][str(g)][m].append(out[str(g)][m])

    part2 = {
        "kernel_r": float(r512),
        "structure": {k: {m: summarize(acc_st[k][m]) for m in st_keys} for k in names},
        "min_ei_dist_units": "multiples of the mean spacing 1/sqrt(N)",
        "lif_params": {
            "gains": gains, "target_rate_hz": TARGET_HZ, "calibrated_if_within_hz": TOL_HZ,
            "bisection_bracket": list(CAL_BRACKET), "bisection_iters": CAL_ITERS,
            "wash_ms": LIF_WASH_STEPS * LIF_DT_MS, "analysed_ms": LIF_REC_STEPS * LIF_DT_MS,
            "stimulus": f"Gaussian noise low-passed to {STIM_CUTOFF_HZ} Hz, RMS {STIM_RMS}",
            "decode_lags_ms": list(DECODE_LAGS_MS),
        },
        "lif": {},
    }
    for k in names:
        part2["lif"][k] = {}
        for g in gains:
            a = acc_lif[k][str(g)]
            part2["lif"][k][str(g)] = {
                **{m: summarize(a[m]) for m in lif_keys},
                "calibrated": a["calibrated"],
                "n_calibrated": int(sum(a["calibrated"])),
                "r2_by_lag": summarize_curve(a["r2_by_lag"]),
            }
        st = part2["structure"][k]
        l16 = part2["lif"][k]["16"]
        print(
            f"  {k:17s} | Psi_I={st['psi_I']['mean']:.3f} | minEI={st['min_ei_dist']['mean']:.3f} | "
            f"Re={st['max_re']['mean']:.2f} | g=16: rate={l16['mean_rate_E']['mean']:4.1f} Hz "
            f"(cal {l16['n_calibrated']}/{S512}), >80 Hz={l16['hotspot_80_pct']['mean']:4.1f}%, "
            f"<1 Hz={l16['silent_1_pct']['mean']:4.1f}%, capacity={l16['decode_capacity_ms']['mean']:.1f} ms",
            flush=True,
        )
    results["part2_n512"] = part2
    results["audit"] = audit.as_dict(time.time() - t0)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # -------------------------------------------------------------------------
    # 8-PANEL REPORT
    # -------------------------------------------------------------------------
    setup_style()
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.6), dpi=150)
    ST, P1, LIF = part2["structure"], part1["layouts"], part2["lif"]

    ax = axes[0, 0]
    layout_bars(ax, names, [ST[k]["psi_I"]["mean"] for k in names], [sd(ST[k]["psi_I"]) for k in names])
    ax.set_ylim(0, 1)
    ax.set_title("a. I-cell bond-orientational order Ψ (N=512)")
    ax.set_ylabel("Ψ  (0 = isotropic, 1 = single crystal)")

    ax = axes[0, 1]
    layout_bars(ax, names, [ST[k]["max_re"]["mean"] for k in names], [sd(ST[k]["max_re"]) for k in names],
                offset=-0.2, width=0.4)
    layout_bars(ax, names, [ST[k]["max_re_frob_matched"]["mean"] for k in names],
                [sd(ST[k]["max_re_frob_matched"]) for k in names], offset=0.2, width=0.4, hatch="////", alpha=0.55)
    ax.legend(handles=[Patch(facecolor=INK2, label="raw"),
                       Patch(facecolor=INK2, alpha=0.55, hatch="////", edgecolor=SURFACE,
                             label="‖A‖_F matched to Poisson")], loc="upper right")
    ax.set_title("b. max Re(λ) (N=512)")
    ax.set_ylabel("max Re(λ)  (lower = more stable)")

    ax = axes[0, 2]
    layout_bars(ax, names, [P1[k]["mc"]["mean"] for k in names], [sd(P1[k]["mc"]) for k in names])
    ax.set_title("c. Memory capacity, lags 1–25 (N=256)")
    ax.set_ylabel("MC = Σ R²(k)")

    ax = axes[0, 3]
    layout_bars(ax, names, [P1[k]["narma5"]["mean"] for k in names], [sd(P1[k]["narma5"]) for k in names])
    ax.set_ylim(0, 1)
    ax.set_title("d. NARMA-5 (N=256)")
    ax.set_ylabel("Held-out R²")

    for ax, metric, title, ylab in [
        (axes[1, 0], "mean_rate_E", "e. LIF: achieved mean E rate (target 15 Hz)", "Mean E rate (Hz)"),
        (axes[1, 1], "hotspot_80_pct", "f. LIF at matched rate: E cells > 80 Hz", "% of E cells"),
        (axes[1, 2], "silent_1_pct", "g. LIF at matched rate: silent E cells (< 1 Hz)", "% of E cells"),
    ]:
        if metric == "mean_rate_E":
            ax.axhspan(TARGET_HZ - TOL_HZ, TARGET_HZ + TOL_HZ, color=GRID, zorder=0)
        for k in names:
            ys = [LIF[k][str(g)][metric] for g in gains]
            uncal = [LIF[k][str(g)]["n_calibrated"] < S512 for g in gains]
            line(ax, gains, [y["mean"] for y in ys], k, yerr=[sd(y) for y in ys], hollow=uncal)
        ax.set_xticks(gains)
        ax.set_xlabel("Synaptic gain g")
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend(title="open marker: ≥1 seed outside 15 ± 2 Hz" if metric == "mean_rate_E" else None,
                  title_fontsize=7.2)

    ax = axes[1, 3]
    for k in names:
        cur = LIF[k]["16"]["r2_by_lag"]
        line(ax, list(DECODE_LAGS_MS), cur["mean"], k, yerr=cur["std"])
    ax.set_xticks(list(DECODE_LAGS_MS))
    ax.set_ylim(0, 1)
    ax.set_title("h. LIF at matched rate, g = 16: decoding s(t − lag)")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Held-out R²")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    au = results["audit"]
    fig.suptitle(
        "Spatial E/I layouts: size dispersity and E–I soma exclusion"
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
