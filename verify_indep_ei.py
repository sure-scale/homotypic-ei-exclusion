#!/usr/bin/env python3
"""
Spatial E/I layout verification suite (script 1 of 3).

A Dale's-law network (first 3N/4 neurons excitatory, last N/4 inhibitory) is
placed on a periodic unit torus and wired with a Gaussian distance kernel.
Five layouts are compared:

  Poisson         uniform random positions
  1-SHU           one stealthy hyperuniform point set; E/I labels assigned at random
  Local Homotype  separate short-range soft-disk repulsion among E cells and among
                  I cells (+/-12% size polydispersity); no Fourier-space objective
  Indep E+I       separate stealthy hyperuniform E and I point sets
  Crystal E+I     square lattice (2D) / simple cubic lattice (3D); I cells on a regular
                  sublattice (2D: square, doubled spacing; 3D: body-centred cubic, cube side 2a)

Tests
  1. 2D scaling, N = 64 / 256 / 512 / 1024: max Re(lambda) of the coupling matrix,
     plus synaptic-mass diagnostics (Frobenius norm, net row input to E and I cells)
  2. Bernoulli-sparse wiring at N = 512 (p0 = 1.0 / 0.5 / 0.25, weight CV 0.50)
  3. 3D torus at N = 512
  4. Rate reservoir at N = 256: memory capacity (lags 1-25), NARMA-5, participation ratio
  5. Current-based LIF network at N = 512 across synaptic gains (rates NOT matched)

Outputs (written next to this script)
  results/verification_results.json, figures/verification_report.png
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

SEED = 20261129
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
# 1. GEOMETRY & LAYOUT GENERATORS (2D AND 3D PERIODIC TORUS)
# =============================================================================

def torus_dist_sq(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    diff -= np.round(diff)
    return np.sum(diff * diff, axis=-1)


def make_wavevectors(d: int, k_target: int) -> np.ndarray:
    """Half-space integer lattice wavevectors scaled by 2*pi, sorted by |k|^2."""
    if d == 2:
        R = int(np.ceil(np.sqrt(2.0 * k_target / np.pi))) + 3
        vecs = []
        for nx in range(0, R + 1):
            ny_start = 1 if nx == 0 else -R
            for ny in range(ny_start, R + 1):
                vecs.append((nx * nx + ny * ny, nx, ny))
        vecs.sort()
        arr = np.array([[v[1], v[2]] for v in vecs[:k_target]], dtype=np.float64)
    elif d == 3:
        R = int(np.ceil((3.0 * k_target / (2.0 * np.pi)) ** (1.0 / 3.0))) + 3
        vecs = []
        for nx in range(0, R + 1):
            for ny in range(-R, R + 1):
                if nx == 0 and ny < 0:
                    continue
                for nz in range(-R, R + 1):
                    if nx == 0 and ny == 0 and nz <= 0:
                        continue
                    vecs.append((nx * nx + ny * ny + nz * nz, nx, ny, nz))
        vecs.sort()
        arr = np.array([[v[1], v[2], v[3]] for v in vecs[:k_target]], dtype=np.float64)
    else:
        raise ValueError("Only d=2 or d=3 supported")
    return 2.0 * np.pi * arr


def structure_factor_mean(pts: np.ndarray, Kmat: np.ndarray) -> float:
    M = pts.shape[0]
    phase = pts @ Kmat.T
    C = np.cos(phase).sum(axis=0)
    D = np.sin(phase).sum(axis=0)
    return float(np.mean((C * C + D * D) / M))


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
    pts = res.x.reshape(M, d) % 1.0
    mean_s = float(res.fun / Kmat.shape[0])
    return pts, mean_s


def optimize_local_homotype(
    pts_init: np.ndarray, rng: np.random.Generator, maxiter: int = 85
) -> np.ndarray:
    """
    Short-range soft-disk repulsion within a single cell species, with +/-12%
    size polydispersity and no global Fourier objective. The polydispersity
    reduces but does not prevent crystallization (see the bond-orientational
    order Psi reported by verify_final_controls.py).
    """
    M, d = pts_init.shape
    R0 = (1.38 if d == 2 else 1.48) / (M ** (1.0 / d))
    radii = R0 * rng.uniform(0.88, 1.12, size=M)
    R_pair = 0.5 * (radii[:, None] + radii[None, :])

    def fg(flat):
        X = flat.reshape(M, d)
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
    return res.x.reshape(M, d) % 1.0


def make_crystal_ei(N: int, d: int = 2) -> np.ndarray:
    """
    Periodic lattice: 3N/4 E sites followed by N/4 I sites. Nearest-neighbour
    spacing is always (1/N)^(1/d), the mean spacing of the disordered layouts.

      2D, N = L^2 (L even):    square lattice; I = sites with both indices even.
      2D, N = 2 L^2 (L even):  square lattice rotated 45 degrees (the i+j-even sites
                               of a 2L x 2L grid); I = a 2x2 sublattice in the
                               rotated frame. Used for N = 512.
      3D, N = n^3 (n even):    simple cubic; I = sites whose three index parities agree.
    """
    E_pts, I_pts = [], []
    if d == 2:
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
                    a, b = (i + j) // 2, (i - j) // 2  # rotated-frame lattice indices
                    p = [(i + 0.5) / n, (j + 0.5) / n]
                    (I_pts if (a % 2 == 0 and b % 2 == 0) else E_pts).append(p)
    elif d == 3:
        n = int(round(N ** (1.0 / 3.0)))
        assert n ** 3 == N and n % 2 == 0, f"no 3D crystal for N={N}"
        for ix in range(n):
            for iy in range(n):
                for iz in range(n):
                    p = [(ix + 0.5) / n, (iy + 0.5) / n, (iz + 0.5) / n]
                    same_parity = (ix % 2 == iy % 2) and (iy % 2 == iz % 2)
                    (I_pts if same_parity else E_pts).append(p)
    pts = np.vstack([np.array(E_pts), np.array(I_pts)])
    assert len(I_pts) == N - 3 * N // 4
    return pts


def generate_layouts(N: int, d: int, rng: np.random.Generator, chi: float = 0.33):
    """Build all 5 spatial architectures for one seed (first 3N/4 = E, last N/4 = I)."""
    nE = 3 * N // 4
    nI = N - nE
    base_rand = rng.random((N, d))

    # Wavevector shells for stealthy chi
    K_all = make_wavevectors(d, max(6, int(round(chi * d * N))))
    K_E = make_wavevectors(d, max(6, int(round(chi * d * nE))))
    K_I = make_wavevectors(d, max(4, int(round(chi * d * nI))))

    pts_pois = base_rand.copy()
    pts_1shu, s_1shu = optimize_stealthy(base_rand.copy(), K_all)

    loc_E = optimize_local_homotype(base_rand[:nE].copy(), rng)
    loc_I = optimize_local_homotype(base_rand[nE:].copy(), rng)
    pts_local = np.vstack([loc_E, loc_I])
    s_loc_I = structure_factor_mean(loc_I, K_I)

    ind_E, s_ind_E = optimize_stealthy(base_rand[:nE].copy(), K_E)
    ind_I, s_ind_I = optimize_stealthy(base_rand[nE:].copy(), K_I)
    pts_indep = np.vstack([ind_E, ind_I])

    pts_crys = make_crystal_ei(N, d=d)

    layouts = {
        "Poisson": pts_pois,
        "1-SHU": pts_1shu,
        "Local Homotype": pts_local,
        "Indep E+I": pts_indep,
        "Crystal E+I": pts_crys,
    }
    # Mean S(k) over each optimizer's own constrained wavevector set (0 = perfectly stealthy)
    diagnostics = {
        "S_1SHU": s_1shu,
        "S_Local_I": s_loc_I,
        "S_Indep_E": s_ind_E,
        "S_Indep_I": s_ind_I,
    }
    return layouts, diagnostics


# =============================================================================
# 2. DALE'S LAW SYNAPTIC MATRICES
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


def build_spatial_matrix(
    pts: np.ndarray,
    W: np.ndarray,
    r: float,
    sparse_p0: float = 1.0,
    rng: np.random.Generator = None,
) -> np.ndarray:
    d2 = torus_dist_sq(pts)
    K = np.exp(-d2 / (2.0 * r * r))
    np.fill_diagonal(K, 0.0)
    if sparse_p0 >= 1.0:
        return W * K
    # Bernoulli wiring: P(edge) = p0 * K_ij, rescaled by 1/p0 so E[A_ij] = W_ij * K_ij
    prob = np.clip(sparse_p0 * K, 0.0, 1.0)
    mask = (rng.random(K.shape) < prob).astype(np.float64)
    np.fill_diagonal(mask, 0.0)
    return (W * mask) / sparse_p0


def synaptic_mass(A: np.ndarray) -> dict:
    """Frobenius norm and mean net input (row sum) to E rows and to I rows."""
    N = A.shape[0]
    nE = 3 * N // 4
    row = A.sum(axis=1)
    return {
        "frob": float(np.linalg.norm(A)),
        "net_E": float(row[:nE].mean()),
        "net_I": float(row[nE:].mean()),
    }


# =============================================================================
# 3. RATE RESERVOIR BENCHMARKS (MEMORY CAPACITY + NARMA-5)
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
    mse = float(np.mean((y_test - pred) ** 2))
    return max(0.0, 1.0 - mse / var)


def rk4_drive(A: np.ndarray, g: float, u: np.ndarray, b_in: np.ndarray, b_tonic=None):
    T = len(u)
    N = A.shape[0]
    x = np.zeros(N, dtype=np.float64)
    X = np.zeros((T, N), dtype=np.float64)
    dt = 0.1
    substeps = 4
    gA = g * A
    bt = 0.0 if b_tonic is None else b_tonic

    for t in range(T):
        inp = b_in * u[t]
        for _ in range(substeps):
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


def make_reservoir_drive(N: int, T_tot: int, rng: np.random.Generator) -> dict:
    """Inputs shared by every layout within a seed (paired comparison)."""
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


def evaluate_reservoir(A: np.ndarray, max_re: float, drive: dict, T_wash: int, T_tr: int, T_te: int):
    """g is set to 0.9 / max Re(lambda): each network sits at the same distance below its linear instability."""
    g_edge = 0.90 / max(max_re, 0.15)
    T_tot = T_wash + T_tr + T_te
    u_mc = drive["u_mc"]
    X_mc = rk4_drive(A, g_edge, u_mc, drive["b_in"])
    X_tr = X_mc[T_wash : T_wash + T_tr]
    X_te = X_mc[T_wash + T_tr :]

    # Participation ratio of the training-state covariance
    Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, T_tr - 1)
    ev = np.maximum(la.eigvalsh(cov), 0.0)
    pr = float((ev.sum() ** 2) / max(np.sum(ev * ev), 1e-12))

    r2_lags = []
    for k in range(1, 26):
        y_tr = u_mc[T_wash - k : T_wash + T_tr - k]
        y_te = u_mc[T_wash + T_tr - k : T_tot - k]
        r2_lags.append(ridge_r2(X_tr, y_tr, X_te, y_te, lam=1e-4))

    y_n = drive["y_n"]
    X_n = rk4_drive(A, g_edge, 1.4 * (drive["u_n"] - 0.25), drive["b_in"], b_tonic=drive["b_tonic"])
    narma_r2 = ridge_r2(
        X_n[T_wash : T_wash + T_tr], y_n[T_wash : T_wash + T_tr],
        X_n[T_wash + T_tr :], y_n[T_wash + T_tr :],
        lam=1e-4,
    )
    return {"g_edge": float(g_edge), "mc": float(sum(r2_lags)), "r2_lags": r2_lags, "pr": pr, "narma5": float(narma_r2)}


# =============================================================================
# 4. CURRENT-BASED LIF NETWORK (SHARED WITH SCRIPTS 2 AND 3)
# =============================================================================

LIF_DT_MS = 0.5
LIF_WASH_STEPS = 1000            # 0.5 s discarded (Poisson ignition transient lasts ~0.4 s)
LIF_REC_STEPS = 4000             # 2.0 s analysed -> 2000 readout samples at 1 ms
STIM_CUTOFF_HZ = 10.0
STIM_RMS = 0.138                 # RMS of the earlier 0.16*(sin 3 Hz + 0.7 cos 7 Hz) drive
DECODE_LAGS_MS = (0, 10, 20, 30, 40, 50, 60, 80, 100)
DECODE_RIDGE_LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def bandlimited_stimulus(rng: np.random.Generator, n_steps: int) -> np.ndarray:
    """
    Zero-mean Gaussian noise, low-passed to <= STIM_CUTOFF_HZ, scaled to STIM_RMS.
    Unlike a sum of two sinusoids, a time-shifted copy is not a linear combination
    of the unshifted signal, so decoding s(t - lag) genuinely requires the network
    to carry past input.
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


def evaluate_lif_unmatched(A: np.ndarray, gains, drive: dict) -> dict:
    """Same baseline current for every layout and gain (firing rates are NOT matched)."""
    s_rec = drive["stim"][LIF_WASH_STEPS::2]
    out = {}
    for g in gains:
        rates_E, R = simulate_lif(A, g, 0.0, drive, record=True)
        dec = lagged_decode(R, s_rec)
        out[str(g)] = {
            "mean_rate_E": float(np.mean(rates_E)),
            "seizure_120_pct": float(100.0 * np.mean(rates_E > 120.0)),
            "hotspot_80_pct": float(100.0 * np.mean(rates_E > 80.0)),
            "silent_1_pct": float(100.0 * np.mean(rates_E < 1.0)),
            **dec,
        }
    return out


# =============================================================================
# 5. PLOTTING STYLE (light surface; palette validated for colour-vision deficiency)
# =============================================================================

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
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


def line(ax, x, y, k, yerr=None, **kw):
    ax.errorbar(
        x, y, yerr=yerr, color=COLORS[k], marker=MARKERS[k], markeredgecolor=SURFACE,
        markeredgewidth=1.0, ecolor=COLORS[k], elinewidth=0.8, capsize=2, label=k, **kw,
    )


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


def layout_bars(ax, names, vals, errs, horizontal=False):
    cols = [COLORS[k] for k in names]
    kw = {"color": cols, "edgecolor": SURFACE, "linewidth": 1.0,
          "error_kw": {"ecolor": INK2, "elinewidth": 0.8, "capsize": 2}}
    if horizontal:
        ax.barh(names, vals, xerr=errs, height=0.6, **kw)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    else:
        ax.bar(names, vals, yerr=errs, width=0.6, **kw)
        ax.grid(axis="x", visible=False)


# =============================================================================
# 6. MAIN EXPERIMENT PIPELINE & REPORT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="smoke test with fewer seeds/sizes (~30 s)")
    args = parser.parse_args()
    json_path, png_path = output_paths("verification", args.fast)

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
    # TEST 1: 2D SCALING (N = 64, 256, 512, 1024) + SYNAPTIC-MASS DIAGNOSTICS
    # -------------------------------------------------------------------------
    sizes = [64, 256, 512] if args.fast else [64, 256, 512, 1024]
    seeds_map = {64: 3, 256: 2, 512: 2, 1024: 1} if args.fast else {64: 6, 256: 5, 512: 4, 1024: 3}
    print("\n=== TEST 1: 2D scaling at fixed neighbour density ===", flush=True)
    test1 = {}
    for N in sizes:
        r = 0.14 * np.sqrt(24.0 / N)
        S = seeds_map[N]
        keys = ("re", "im", "re_frob", "frob", "net_E", "net_I")
        acc = {k: {m: [] for m in keys} for k in names}
        sdiag = {m: [] for m in ("S_1SHU", "S_Local_I", "S_Indep_E", "S_Indep_I")}
        for s in range(S):
            layouts, diag = generate_layouts(N, d=2, rng=rng, chi=0.33)
            for m in sdiag:
                sdiag[m].append(diag[m])
            W = make_dale_weights(N, rng, cv=0.35)
            mats = {k: build_spatial_matrix(layouts[k], W, r) for k in names}
            frob_ref = np.linalg.norm(mats["Poisson"])
            for k in names:
                mre, mim = audit.solve(mats[k])
                mass = synaptic_mass(mats[k])
                acc[k]["re"].append(mre)
                acc[k]["im"].append(mim)
                acc[k]["re_frob"].append(mre * frob_ref / mass["frob"])
                acc[k]["frob"].append(mass["frob"])
                acc[k]["net_E"].append(mass["net_E"])
                acc[k]["net_I"].append(mass["net_I"])
        test1[str(N)] = {
            "kernel_r": float(r),
            "stealthy_S_mean": {m: summarize(v) for m, v in sdiag.items()},
            "layouts": {
                k: {
                    "max_re": summarize(acc[k]["re"]),
                    "max_abs_im": summarize(acc[k]["im"]),
                    "max_re_frob_matched": summarize(acc[k]["re_frob"]),
                    "frob_norm": summarize(acc[k]["frob"]),
                    "net_input_E_rows": summarize(acc[k]["net_E"]),
                    "net_input_I_rows": summarize(acc[k]["net_I"]),
                }
                for k in names
            },
        }
        L1 = test1[str(N)]["layouts"]
        print(
            f"N={N:4d} r={r:.4f} seeds={S} | "
            + " | ".join(f"{k[:5]}={L1[k]['max_re']['mean']:.2f} (frob-matched {L1[k]['max_re_frob_matched']['mean']:.2f})" for k in names),
            flush=True,
        )
    results["test1_scaling_2d"] = test1

    # -------------------------------------------------------------------------
    # TEST 2: SPARSE BERNOULLI WIRING (N = 512, CV = 0.50)
    # -------------------------------------------------------------------------
    print("\n=== TEST 2: Bernoulli-sparse wiring (N=512, CV=0.50, r=0.060) ===", flush=True)
    p0_list = [1.0, 0.50, 0.25]
    S_sp = 2 if args.fast else 4
    r_sp = 0.060  # wider reach so p0 = 0.25 keeps a few synapses per neuron
    acc2 = {str(p0): {k: [] for k in names} for p0 in p0_list}
    for s in range(S_sp):
        layouts, _ = generate_layouts(512, d=2, rng=rng, chi=0.33)
        W = make_dale_weights(512, rng, cv=0.50)
        for p0 in p0_list:
            for k in names:
                A = build_spatial_matrix(layouts[k], W, r_sp, sparse_p0=p0, rng=rng)
                mre, _ = audit.solve(A)
                acc2[str(p0)][k].append(mre)
    test2 = {"kernel_r": r_sp, "weight_cv": 0.50, "max_re": {}}
    for p0 in p0_list:
        test2["max_re"][str(p0)] = {k: summarize(acc2[str(p0)][k]) for k in names}
        print(f"p0={p0:.2f}: " + " | ".join(f"{k[:5]}={test2['max_re'][str(p0)][k]['mean']:.2f}" for k in names), flush=True)
    results["test2_sparse_512"] = test2

    # -------------------------------------------------------------------------
    # TEST 3: 3D TORUS (N = 512 on [0, 1)^3)
    # -------------------------------------------------------------------------
    print("\n=== TEST 3: 3D torus (N=512, 384E/128I) ===", flush=True)
    S_3d = 2 if args.fast else 4
    r_3d = 0.085
    acc3 = {k: {"re": [], "im": []} for k in names}
    for s in range(S_3d):
        layouts, _ = generate_layouts(512, d=3, rng=rng, chi=0.33)
        W = make_dale_weights(512, rng, cv=0.35)
        for k in names:
            mre, mim = audit.solve(build_spatial_matrix(layouts[k], W, r_3d))
            acc3[k]["re"].append(mre)
            acc3[k]["im"].append(mim)
    test3 = {
        "kernel_r": r_3d,
        "layouts": {k: {"max_re": summarize(acc3[k]["re"]), "max_abs_im": summarize(acc3[k]["im"])} for k in names},
    }
    print("3D N=512: " + " | ".join(f"{k[:5]}={test3['layouts'][k]['max_re']['mean']:.2f}" for k in names), flush=True)
    results["test3_3d_512"] = test3

    # -------------------------------------------------------------------------
    # TEST 4: MEMORY CAPACITY (LAGS 1-25) & NARMA-5 AT N = 256
    # -------------------------------------------------------------------------
    print("\n=== TEST 4: rate reservoir at g = 0.9 / max Re (N=256) ===", flush=True)
    S_res = 2 if args.fast else 5
    r_256 = 0.14 * np.sqrt(24.0 / 256.0)
    T_wash, T_tr, T_te = 150, 500, 350
    acc4 = {k: {"mc": [], "pr": [], "narma5": [], "lags": [], "g": []} for k in names}
    for s in range(S_res):
        layouts, _ = generate_layouts(256, d=2, rng=rng, chi=0.33)
        W = make_dale_weights(256, rng, cv=0.35)
        drive = make_reservoir_drive(256, T_wash + T_tr + T_te, rng)
        for k in names:
            A = build_spatial_matrix(layouts[k], W, r_256)
            mre, _ = audit.solve(A)
            res = evaluate_reservoir(A, mre, drive, T_wash, T_tr, T_te)
            acc4[k]["mc"].append(res["mc"])
            acc4[k]["pr"].append(res["pr"])
            acc4[k]["narma5"].append(res["narma5"])
            acc4[k]["lags"].append(res["r2_lags"])
            acc4[k]["g"].append(res["g_edge"])
    test4 = {"T_wash_train_test": [T_wash, T_tr, T_te], "layouts": {}}
    for k in names:
        test4["layouts"][k] = {
            "mc": summarize(acc4[k]["mc"]),
            "pr": summarize(acc4[k]["pr"]),
            "narma5": summarize(acc4[k]["narma5"]),
            "g_edge": summarize(acc4[k]["g"]),
            "r2_by_lag": summarize_curve(acc4[k]["lags"]),
        }
        L4 = test4["layouts"][k]
        print(f"{k:15s} | MC(1-25)={L4['mc']['mean']:.2f} | PR={L4['pr']['mean']:.2f} | NARMA-5={L4['narma5']['mean']:.3f}", flush=True)
    results["test4_reservoir_256"] = test4

    # -------------------------------------------------------------------------
    # TEST 5: 512-NEURON LIF NETWORK, RATES NOT MATCHED
    # -------------------------------------------------------------------------
    print("\n=== TEST 5: 512-neuron LIF across gains (no rate matching) ===", flush=True)
    S_lif = 2 if args.fast else 4
    r_512 = 0.14 * np.sqrt(24.0 / 512.0)
    lif_gains = [2, 6, 10, 14, 18]
    scalar_keys = ("mean_rate_E", "seizure_120_pct", "hotspot_80_pct", "silent_1_pct",
                   "r2_lag0", "r2_peak", "peak_lag_ms", "decode_capacity_ms")
    acc5 = {k: {str(g): {m: [] for m in scalar_keys + ("r2_by_lag",)} for g in lif_gains} for k in names}
    for s in range(S_lif):
        layouts, _ = generate_layouts(512, d=2, rng=rng, chi=0.33)
        W = make_dale_weights(512, rng, cv=0.35)
        drive = make_lif_drive(512, rng)
        for k in names:
            out = evaluate_lif_unmatched(build_spatial_matrix(layouts[k], W, r_512), lif_gains, drive)
            for g in lif_gains:
                for m in acc5[k][str(g)]:
                    acc5[k][str(g)][m].append(out[str(g)][m])
    test5 = {
        "params": {
            "gains": lif_gains, "I_shift": 0.0, "wash_ms": LIF_WASH_STEPS * LIF_DT_MS,
            "analysed_ms": LIF_REC_STEPS * LIF_DT_MS, "stimulus": f"Gaussian noise low-passed to {STIM_CUTOFF_HZ} Hz, RMS {STIM_RMS}",
            "decode_lags_ms": list(DECODE_LAGS_MS),
        },
        "layouts": {},
    }
    for k in names:
        test5["layouts"][k] = {
            str(g): {
                **{m: summarize(acc5[k][str(g)][m]) for m in scalar_keys},
                "r2_by_lag": summarize_curve(acc5[k][str(g)]["r2_by_lag"]),
            }
            for g in lif_gains
        }
        d14 = test5["layouts"][k]["14"]
        print(
            f"{k:15s} @ g=14 | E rate={d14['mean_rate_E']['mean']:5.1f} Hz | >120 Hz={d14['seizure_120_pct']['mean']:5.1f}% | "
            f"<1 Hz={d14['silent_1_pct']['mean']:5.1f}% | peak R2={d14['r2_peak']['mean']:.3f} "
            f"@ {d14['peak_lag_ms']['mean']:.0f} ms | capacity={d14['decode_capacity_ms']['mean']:.1f} ms",
            flush=True,
        )
    results["test5_spiking_lif_512"] = test5
    results["audit"] = audit.as_dict(time.time() - t0)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # -------------------------------------------------------------------------
    # 9-PANEL REPORT
    # -------------------------------------------------------------------------
    setup_style()
    fig, axes = plt.subplots(3, 3, figsize=(16, 13.5), dpi=150)

    ax = axes[0, 0]
    for k in names:
        ys = [test1[str(N)]["layouts"][k]["max_re"] for N in sizes]
        line(ax, sizes, [y["mean"] for y in ys], k, yerr=[sd(y) for y in ys])
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_title("a. 2D scaling: max Re(λ), raw")
    ax.set_xlabel("Neurons N (fixed neighbour density)")
    ax.set_ylabel("max Re(λ)  (lower = more stable)")
    ax.legend()

    ax = axes[0, 1]
    for k in names:
        ys = [test1[str(N)]["layouts"][k]["max_re_frob_matched"] for N in sizes]
        line(ax, sizes, [y["mean"] for y in ys], k, yerr=[sd(y) for y in ys])
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_title("b. Same, after scaling ‖A‖_F to Poisson's")
    ax.set_xlabel("Neurons N (fixed neighbour density)")
    ax.set_ylabel("max Re(λ), Frobenius-matched")
    ax.set_ylim(bottom=0)
    ax.legend()

    ax = axes[0, 2]
    L3 = test3["layouts"]
    layout_bars(ax, names, [L3[k]["max_re"]["mean"] for k in names], [sd(L3[k]["max_re"]) for k in names], horizontal=True)
    ax.set_title("c. 3D torus (N=512, 384E/128I)")
    ax.set_xlabel("max Re(λ), raw")

    ax = axes[1, 0]
    grouped_bars(
        ax, [f"p0 = {p}" for p in p0_list], names,
        {k: [test2["max_re"][str(p)][k]["mean"] for p in p0_list] for k in names},
        {k: [sd(test2["max_re"][str(p)][k]) for p in p0_list] for k in names},
    )
    ax.set_title("d. Bernoulli-sparse wiring (N=512, weight CV 0.50)")
    ax.set_ylabel("max Re(λ), raw")
    ax.legend()

    ax = axes[1, 1]
    lags = np.arange(1, 26)
    for k in names:
        L4 = test4["layouts"][k]
        ax.plot(lags, L4["r2_by_lag"]["mean"], color=COLORS[k], marker=MARKERS[k], markevery=4,
                markeredgecolor=SURFACE, label=f"{k}  (MC {L4['mc']['mean']:.1f}, PR {L4['pr']['mean']:.1f})")
    ax.set_title("e. Memory curve at g = 0.9 / max Re (N=256)")
    ax.set_xlabel("Lag k (steps)")
    ax.set_ylabel("Held-out R²(k)")
    ax.set_ylim(0, 1.02)
    ax.legend()

    ax = axes[1, 2]
    L4 = test4["layouts"]
    layout_bars(ax, names, [L4[k]["narma5"]["mean"] for k in names], [sd(L4[k]["narma5"]) for k in names])
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.set_title("f. NARMA-5 (N=256)")
    ax.set_ylabel("Held-out R²")

    L5 = test5["layouts"]
    for ax, metric, title, ylab in [
        (axes[2, 0], "seizure_120_pct", "g. LIF, rates not matched: E cells > 120 Hz", "% of E cells"),
        (axes[2, 1], "mean_rate_E", "h. LIF, rates not matched: mean E rate", "Mean E rate (Hz)"),
        (axes[2, 2], "decode_capacity_ms", "i. LIF, rates not matched: area under R²(lag)",
         "Decode capacity (ms; max 100)"),
    ]:
        for k in names:
            ys = [L5[k][str(g)][metric] for g in lif_gains]
            line(ax, lif_gains, [y["mean"] for y in ys], k, yerr=[sd(y) for y in ys])
        ax.set_xticks(lif_gains)
        ax.set_xlabel("Synaptic gain g")
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend()
    axes[2, 2].set_ylim(bottom=0)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    au = results["audit"]
    fig.suptitle(
        "Spatial E/I layouts: verification suite"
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
