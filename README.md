# Homotypic E/I spacing in spatial Dale's-law networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24684449.svg)](https://doi.org/10.5281/zenodo.24684449)

A small numerical study. In a network of excitatory (E) and inhibitory (I) neurons wired by distance, does it matter **whether regular spacing is imposed on the whole population, or separately within each cell type?**

- **1-SHU:** one stealthy hyperuniform point set, with E/I labels assigned at random.
- **Local Homotype:** E cells repel only E cells and I cells repel only I cells. The repulsion is short-range, with no Fourier-space objective.

**Result, in this model.** Local Homotype lowers the leading eigenvalue of the dense coupling matrix about 9× relative to random positions: max Re λ is 0.48 ± 0.02 vs 4.14 ± 0.58 at N = 512. It stays flat from N = 64 to 1024. 1-SHU gives a smaller raw reduction (2.58 ± 0.24), and that reduction disappears once total synaptic weight is matched. The effect does not survive sparse random wiring, and adding E–I soma exclusion gives part of it back.

Read the limitations before the results.

## Where this breaks / known limitations

- **Sparse wiring washes the effect out.** With Bernoulli connectivity (edge probability p0·K_ij, rescaled by 1/p0), the layouts overlap within SD at p0 = 0.5 and are indistinguishable at p0 = 0.25. Making E sparse, I sparse, or both gives the same picture (Section 3). Local cortical connectivity is sparse, so this is the regime that matters most.
- **E–I soma exclusion costs stability and memory.** In the homotypic layouts an E soma and an I soma can sit on top of each other (minimum E–I distance 0.04/√N). Adding a cross-type exclusion ("Local Bio-Full") has these effects:
  - max Re λ rises from 0.48 to 1.07 (N = 512);
  - rate-reservoir memory capacity falls from 14.1 to 9.4 (N = 256);
  - the share of E cells above 80 Hz at gain 16 rises from 1.3% to 5.6%.

  Bio-Full's stimulus decoding is slightly better (34.5 vs 31.5 ms), but within one SD.
- **Small synthetic networks, not connectomes.** The setup is deliberately minimal:
  - N ≤ 1024 on a periodic unit torus;
  - a Gaussian distance kernel and log-normal weights;
  - two cell classes;
  - one current-based LIF parameter set.

  No anatomical or connectomic data are used.
- **The mechanism is only partly identified.**
  - **What changes:** homotypic spacing puts each cell's nearest neighbours mostly in the other class. Mean net input becomes about −1 for E rows and +2 for I rows, against about 0 for Poisson and 1-SHU.
  - **Not just less weight:** matching ‖A‖_F to Poisson does not remove the effect.
  - **Not sufficient on its own:** Indep E+I has nearly the same row sums at N = 512, yet its max Re λ is 2.34 ± 1.01.
  - **Untested:** a non-spatial control that imposes the same row sums was not run.
- **Hyperuniformity is not the active ingredient by itself.**
  - The Fourier-optimised Indep E+I layout reaches S(k) = 0 on its constrained wavevectors, but its max Re λ is non-monotone in N: 0.89 → 2.34 → 1.46.
  - An exclusion radius too small to make the I cells hyperuniform or ordered (c = 0.85: S_I(low k) = 0.18, Ψ = 0.12) already removes about 73% of the Poisson value (3.55 → 0.95).
- **The headline layout is partly crystalline.** At c = 1.38 the nominal packing fraction πc²/4 is 1.50, so these are over-compressed soft disks. The I cells have bond-orientational order Ψ ≈ 0.4–0.56, with high variance across seeds. Order does not look necessary, though:
  - bidisperse sizing lowers Ψ to 0.11–0.24 with similar max Re λ (0.52–0.57);
  - c = 1.55 (Ψ = 0.22) is equally stable.
- **The reservoir comparison uses very different gains.** Each rate network runs at g = 0.9 / max Re λ, so g ranges from 0.24 (Poisson) to 1.91 (Local Homotype). The comparison is at equal distance from instability, not equal weight.
- **In the spiking model, "no runaway" is mostly silencing.** Without rate matching, E rates in the homotypic and crystal layouts fall to 2–5 Hz as gain rises. With rates matched to 15 Hz:
  - these layouts need a much larger baseline drive;
  - they have more silent cells than 1-SHU;
  - at gain 8, 1-SHU decodes best: 47.6 ± 3.3 ms vs 39.0 ± 1.6 for Local Homotype.

  The spiking-level gains are fewer > 80 Hz cells at high gain, and avoiding the Poisson decoding collapse.
- **Few seeds.** Each condition has n = 3–6 seeds, and some SDs are large (Poisson at N = 1024: ± 1.22). Everything is reported as mean ± sample SD; no significance tests were run.
- **Some rate calibrations miss.** In four (layout, gain) conditions, one of the three seeds missed 15 ± 2 Hz and the other two reached it:
  - Section 5 (`verify_final_controls.py`): Poisson and 1-SHU at gain 16;
  - Section 6 (`verify_polish_controls.py`): Poisson at gains 8 and 12.

  The misses are flagged in the JSON (`calibrated: false`) and drawn as hollow markers.

## Motivation

Retinal mosaics show spatial order within a cell type but little order between types (Rockhill, Euler & Masland, *PNAS* 97:2303, 2000). Avian cone photoreceptors are hyperuniform per type as well as in total (Jiao et al., *Phys. Rev. E* 89:022721, 2014).

A network model that adds hyperuniform positions but assigns cell identity independently of position (1-SHU) ignores that structure. This repo compares the two choices in a spatially wired E/I network, using the leading eigenvalue of the coupling matrix, rate-reservoir memory and a spiking model. Whether cortical E and I somata actually show homotypic spacing is not addressed here.

## Model

- **Neurons:** N neurons on a periodic unit square (the 3D runs in Section 1 use a cube). The first 3N/4 are E and the last N/4 are I.
- **Weights W:**
  - log-normal, with CV 0.35 unless stated;
  - zero diagonal;
  - every E column scaled to mean +1 and every I column to mean −3, so spatially uniform layouts have zero mean row sum.
- **Coupling:** A = W ∘ K with K_ij = exp(−d_ij² / 2r²) and r = 0.14·√(24/N), so the expected neighbour count is constant across N.
- **Stability measure:** max Re λ(A). Lower means further from linear instability.

| Layout | Construction |
|---|---|
| Poisson | uniform random positions |
| 1-SHU | one stealthy hyperuniform set over all N cells (χ = 0.33, collective-coordinate optimiser); E/I identity independent of position |
| Local Homotype | soft-disk repulsion among E cells, and separately among I cells. Contact distance c/√M, where M is the number of cells of that type; c = 1.38 in 2D (1.48 in 3D); ±12% size polydispersity. No E–I interaction and no Fourier objective. |
| Indep E+I | separate stealthy hyperuniform sets for E and for I, superposed |
| Crystal E+I | 2D: square lattice (rotated 45° when N = 2L²) with I on the doubled-spacing sublattice. 3D: simple cubic lattice with I on the body-centred sublattice. |
| Local Bidisperse | as Local Homotype, but with a 50:50 mix of diameters 1 : 1.4, c = 1.24 |
| Local Bio-Full | Local Bidisperse plus an E–I exclusion distance of 0.88/√N (penalty weight 2) |

Downstream measures:

- **Rate reservoir:** ẋ = −x + g·A·tanh(x + b) + input, read out with ridge regression. Reports memory capacity (MC) summed over lags 1–25, NARMA-5 R², and participation ratio (PR).
- **LIF model:**
  - current-based, τ_m = 20 ms, τ_syn = 5 ms;
  - 0.5 s discarded as transient, then 2 s analysed;
  - stimulus: band-limited noise (≤ 10 Hz);
  - decoding capacity: area under held-out R² vs lag over 0–100 ms, in ms.

## Results

All values are mean ± SD across seeds, read from `results/*.json`.

### 1. Leading eigenvalue vs network size (dense 2D wiring)

max Re λ, raw:

| Layout | N = 64 (n = 6) | N = 256 (n = 5) | N = 512 (n = 4) | N = 1024 (n = 3) |
|---|---|---|---|---|
| Poisson | 2.66 ± 0.81 | 3.84 ± 0.37 | 4.14 ± 0.58 | 4.53 ± 1.22 |
| 1-SHU | 1.71 ± 0.29 | 2.44 ± 0.52 | 2.58 ± 0.24 | 3.15 ± 0.28 |
| Local Homotype | 0.44 ± 0.06 | 0.46 ± 0.02 | 0.48 ± 0.02 | 0.49 ± 0.02 |
| Indep E+I | 0.56 ± 0.11 | 0.89 ± 0.16 | 2.34 ± 1.01 | 1.46 ± 0.41 |
| Crystal E+I | 0.69 ± 0.03 | 0.68 ± 0.01 | 0.72 ± 0.03 | 0.70 ± 0.00 |

Synaptic-mass diagnostics at N = 512:

| Layout | max Re λ, ‖A‖_F matched to Poisson | ‖A‖_F | net input, E rows | net input, I rows |
|---|---|---|---|---|
| Poisson | 4.14 ± 0.58 | 50.2 | +0.05 | +0.07 |
| 1-SHU | 3.97 ± 0.35 | 32.6 | +0.03 | −0.01 |
| Local Homotype | 0.59 ± 0.04 | 41.1 | −0.98 | +2.08 |
| Indep E+I | 2.76 ± 1.23 | 42.7 | −0.94 | +1.70 |
| Crystal E+I | 1.19 ± 0.08 | 30.3 | −0.56 | +1.72 |

1-SHU's raw advantage comes from a smaller ‖A‖_F; after matching it tracks Poisson at every N.

The 3D torus (N = 512, n = 4) shows the same ordering:

| Layout | max Re λ |
|---|---|
| Poisson | 4.45 ± 0.92 |
| 1-SHU | 2.36 ± 0.04 |
| Local Homotype | 0.63 ± 0.04 |
| Indep E+I | 0.82 ± 0.31 |
| Crystal E+I | 0.78 ± 0.01 |

### 2. Exclusion-radius sweep (N = 256, n = 4)

| c | φ = πc²/4 | S_I(low k) | Ψ_I | max Re λ (raw / ‖A‖_F-matched) | MC | NARMA-5 |
|---|---|---|---|---|---|---|
| 0 (Poisson) | 0 | 0.79 | 0.05 | 3.55 / 3.55 | 4.4 ± 0.7 | 0.47 |
| 0.55 | 0.24 | 0.55 | 0.06 | 1.74 / 2.01 | 6.4 ± 1.4 | 0.60 |
| 0.85 | 0.57 | 0.18 | 0.12 | 0.95 / 1.10 | 10.1 ± 2.2 | 0.74 |
| 1.05 | 0.87 | 0.018 | 0.55 | 0.47 / 0.57 | 14.3 ± 1.4 | 0.80 |
| 1.25 | 1.23 | 0.008 | 0.47 | 0.48 / 0.59 | 13.4 ± 1.0 | 0.79 |
| 1.38 | 1.50 | 0.006 | 0.56 | 0.45 / 0.55 | 14.3 ± 0.8 | 0.81 |
| 1.55 | 1.89 | 0.005 | 0.22 | 0.43 / 0.51 | 16.0 ± 1.6 | 0.82 |

Most of the reduction happens while the I cells are still disordered (c ≤ 0.85). The plateau starts near c ≈ 1.05.

### 3. Sparse wiring (N = 512, weight CV 0.50, r = 0.06, n = 4)

| Layout | p0 = 1.0 | p0 = 0.5 | p0 = 0.25 |
|---|---|---|---|
| Poisson | 7.29 ± 1.56 | 12.40 ± 2.64 | 15.63 ± 2.78 |
| 1-SHU | 6.25 ± 1.35 | 11.57 ± 2.50 | 14.03 ± 1.66 |
| Local Homotype | 3.18 ± 0.12 | 9.54 ± 1.45 | 14.89 ± 4.24 |
| Indep E+I | 3.67 ± 0.25 | 10.07 ± 1.43 | 15.03 ± 2.98 |
| Crystal E+I | 3.46 ± 0.17 | 11.60 ± 2.58 | 12.38 ± 3.29 |

With asymmetric sparsity (Control 1, r = 0.085), the five layouts span these ranges of max Re λ:

| E / I connection probability | max Re λ range across layouts |
|---|---|
| 0.20 / 0.75 | 13.9–14.5 |
| 0.34 / 0.34 | 14.7–18.5 |
| 0.75 / 0.20 | 18.4–24.3 |

### 4. Rate reservoir (N = 256, n = 5)

| Layout | g used | MC (lags 1–25) | PR | NARMA-5 R² |
|---|---|---|---|---|
| Poisson | 0.24 | 4.00 ± 0.79 | 1.27 ± 0.14 | 0.512 ± 0.069 |
| 1-SHU | 0.40 | 3.79 ± 0.62 | 1.28 ± 0.21 | 0.505 ± 0.066 |
| Local Homotype | 1.91 | 14.79 ± 1.25 | 4.00 ± 0.97 | 0.822 ± 0.021 |
| Indep E+I | 0.97 | 9.05 ± 3.38 | 2.35 ± 0.69 | 0.708 ± 0.114 |
| Crystal E+I | 1.29 | 9.44 ± 1.08 | 2.49 ± 0.11 | 0.749 ± 0.049 |

### 5. Spiking LIF network (N = 512)

**Rates not matched (Test 5, n = 4).** As gain rises from 2 to 18, the mean E rate moves as follows:

| Layout | E rate, g = 2 → 18 | E cells > 120 Hz at g = 18 |
|---|---|---|
| Poisson | 21 → 78 Hz | 28% |
| 1-SHU | 20 → 56 Hz | 17% |
| Local Homotype | 17 → 2.4 Hz | none |
| Indep E+I | 17 → 4.6 Hz | none |
| Crystal E+I | 17 → 2.4 Hz | none |

For gains ≥ 10, decoding capacity lies between 48 and 59 ms for every layout, with overlapping SDs.

**Mean E rate matched to 15 Hz (Control 3, n = 3):**

| Layout | > 80 Hz (g 8 / 16) | silent < 1 Hz (g 8 / 16) | decoding capacity, ms (g 8 / 16) |
|---|---|---|---|
| Poisson | 6.8% / 7.6%* | 29% / 80%* | 43.1 ± 13.1 / 19.1 ± 12.6* |
| 1-SHU | 0% / 8.1%* | 4% / 46%* | 47.6 ± 3.3 / 35.6 ± 4.8* |
| Local Homotype | 0% / 1.5% | 19% / 58% | 39.0 ± 1.6 / 37.3 ± 2.6 |
| Indep E+I | 0% / 1.6% | 13% / 55% | 43.5 ± 2.9 / 39.6 ± 2.5 |
| Crystal E+I | 0% / 0.3% | 8% / 51% | 40.5 ± 3.7 / 37.6 ± 1.2 |

\* 1 of 3 seeds missed 15 ± 2 Hz (`calibrated: false`); the other 2 reached it.

![Verification suite](figures/verification_report.png)
*Figure 1 (`verify_indep_ei.py`):*
- *(a–b) max Re λ vs N, raw and ‖A‖_F-matched;*
- *(c) 3D torus;*
- *(d) Bernoulli sparsity;*
- *(e–f) rate-reservoir memory curve and NARMA-5;*
- *(g–i) LIF without rate matching.*

![Controls](figures/final_controls_report.png)
*Figure 2 (`verify_final_controls.py`):*
- *(a) asymmetric sparsity;*
- *(b) I-cell structure factor;*
- *(c–e) exclusion-radius sweep;*
- *(f–i) LIF with mean E rate matched to 15 Hz; hollow markers are cells where at least one seed missed 15 ± 2 Hz.*

### 6. Size dispersity and E–I soma exclusion

| Layout | Ψ_I (N = 512) | min E–I distance (×1/√N) | max Re λ (N = 512) | MC (N = 256) | > 80 Hz at g = 16 | decoding capacity at g = 16 (ms) |
|---|---|---|---|---|---|---|
| Poisson | 0.07 | 0.07 | 4.82 ± 0.69 | 4.3 ± 0.5 | 6.6% | 17.5 ± 10.2 |
| Local Poly (= Local Homotype) | 0.40 ± 0.23 | 0.04 | 0.48 ± 0.02 | 14.1 ± 1.5 | 1.3% | 31.5 ± 1.7 |
| Local Bidisperse | 0.11 ± 0.03 | 0.06 | 0.57 ± 0.02 | 13.8 ± 2.0 | 2.9% | 31.0 ± 1.9 |
| Local Bio-Full | 0.05 ± 0.03 | 0.80 | 1.07 ± 0.12 | 9.4 ± 1.2 | 5.6% | 34.5 ± 4.5 |
| Crystal E+I | 1.00 | 1.00 | 0.70 ± 0.00 | 9.6 ± 1.0 | 0.3% | 34.4 ± 6.4 |

The sample sizes are n = 3 at N = 512 and n = 4 at N = 256. The LIF columns are rate-matched to 15 Hz.

![Size dispersity and soma exclusion](figures/polish_controls_report.png)
*Figure 3 (`verify_polish_controls.py`):*
- *(a) I-cell bond-orientational order;*
- *(b) max Re λ, raw and ‖A‖_F-matched;*
- *(c–d) rate reservoir;*
- *(e–h) rate-matched LIF.*

## Reproduce

```bash
git clone https://github.com/sure-scale/homotypic-ei-exclusion.git
cd homotypic-ei-exclusion
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python verify_indep_ei.py          # ~85 s  -> results/verification_results.json,    figures/verification_report.png
python verify_final_controls.py    # ~75 s  -> results/final_controls_results.json,  figures/final_controls_report.png
python verify_polish_controls.py   # ~67 s  -> results/polish_controls_results.json, figures/polish_controls_report.png
```

- **Runtimes** are single-process timings on an Apple M3 Pro with Python 3.12.5, numpy 2.5.5 and scipy 1.18.1.
- **`--fast`** is a smoke test with 2 seeds per condition; `verify_indep_ei.py` also drops N = 1024. It takes about 30 / 47 / 43 s and writes `*_fast.json` / `*_fast.png`, which are git-ignored.
- **Seeds** are fixed (20261129, 20261130, 20261201). Rerunning on the same machine reproduces the JSON bit-for-bit, apart from `elapsed_sec`. Other numpy/BLAS builds may differ in the last digits.

```
verify_indep_ei.py          script 1: scaling, sparsity, 3D, rate reservoir, unmatched LIF
verify_final_controls.py    script 2: asymmetric sparsity, structure factor, exclusion sweep, rate-matched LIF
verify_polish_controls.py   script 3: size dispersity and E–I soma exclusion
results/                    full-run JSON: mean, sample SD, n and per-seed values for every metric
figures/                    full-run figures
```

## How this was verified

Before publication, an audit pass made these changes and regenerated every result:
- corrected the crystal-lattice construction;
- corrected the delayed-decoding stimulus and its label;
- made rate calibration use full-length runs and flag misses;
- changed the JSON statistics to sample SD with per-seed values.

**What was checked:**
- **Every eigendecomposition (338 across the three scripts)** is followed by a check of its leading eigenpair. The relative residual ‖Av − λv‖ / (‖A‖_F ‖v‖) is at most 1.4 × 10⁻¹⁵, so each reported max Re λ is an eigenvalue of its matrix to machine precision. The trace identity Σλ = tr(A) is also logged (error ≤ 2.8 × 10⁻¹²). Because tr(A) = 0 here, it only catches gross solver failures.
- **The stealthy optimiser** reaches mean S(k) = 0.0000 on its constrained wavevectors for 1-SHU and Indep E+I at every N.
- **Every number in this README** is taken from the committed full-run JSON files.
- **Each script was rerun**; outputs were identical apart from timing.

**What was not checked:**
- no independent re-implementation;
- no comparison against published results;
- no analytical treatment of the spectra.

## Citation

If you use this code, please cite the Zenodo archive:

> Watson, N. (2026). *Homotypic E/I spacing in spatial Dale's-law networks* (v1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24684450

That DOI points to the v1.0 snapshot. To cite whichever release is newest, use the all-versions DOI [10.5281/zenodo.24684449](https://doi.org/10.5281/zenodo.24684449). The same metadata is in [`CITATION.cff`](CITATION.cff), which GitHub's "Cite this repository" button reads.

## License

MIT — see [LICENSE](LICENSE).
