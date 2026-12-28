<div align="center">

# Beyond First-Order Spectral Nulling
### Phase-Optimized Waveform Design for Integrated Sensing and Communication (ISAC)

**Ori Nikcha · Harel Naveh · Amir Weiss**<br>
The Alexander Kofkin Faculty of Engineering, Bar-Ilan University, Ramat Gan, Israel

*Validation notebooks for the paper submitted to* **IEEE Transactions on Aerospace and Electronic Systems**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/autodiff-PyTorch-ee4c2c)
![Optuna](https://img.shields.io/badge/Pareto%20search-Optuna%20NSGA--II-6f42c1)
![Notebooks](https://img.shields.io/badge/validation-16%20notebooks-brightgreen)

<img src="docs/images/hero_banner.png" alt="An LFM radar chirp spectrum with deep notches carved into it, each filled by an OFDM data subcarrier" width="90%">

</div>

---

## In one paragraph

We carve **52 spectral nulls** into a constant-envelope LFM radar chirp and transmit OFDM data inside them.
Earlier methods (Gerlach; Vouras, Asilomar 2024) solve this with a **first-order linearization** of the non-convex
phase problem. We solve the **exact** problem instead: the phase perturbation φ is treated as the trainable weights
of a one-layer "network", the loss is a weighted sum of null depth, PSLR, ISLR, smoothness, norm, and null-width terms,
and φ is optimized with automatic differentiation + Adam. Sweeping the loss weights with NSGA-II maps a Pareto front
that **strictly dominates** the linearized solution.

| Result (paper) | Linearized baseline [Vouras] | **Proposed** |
|---|---|---|
| Single-null depth | −40 dB | **−73 dB** |
| SER at 14 dB SNR, 52 nulls (r = 1) | 1.33 × 10⁻² (error floor) | **7.29 × 10⁻⁷** (solution A) |
| PSLR / ISLR, 52 nulls | −20.47 dB / −0.15 dB | **−40.32 dB / −19.97 dB** (solution B) |

<p align="center">
  <img src="docs/images/fig7_psd_52_nulls.png" width="46%" alt="Normalized power spectrum of the chirp, solution B and the linearized solution">
  &nbsp;
  <img src="docs/images/fig6_pareto.png" width="46%" alt="Pareto front of the 1 344 Optuna trials with trials 871 and 1259 marked">
</p>
<p align="center"><sub>Left: 52 nulls between 0.57 and 1.43 MHz (Fig. 7, notebook 05). Right: the Pareto front with solutions A (#1259) and B (#871) and the linearized solution (Fig. 6, notebook 01).</sub></p>

---

## Contents
1. [Quick start](#1-quick-start)
2. [The validation notebooks](#2-the-validation-notebooks)
3. [How every notebook is built](#3-how-every-notebook-is-built)
4. [Folder layout](#4-folder-layout)
5. [What each notebook changes](#5-what-each-notebook-changes)
6. [Simulation parameters](#6-simulation-parameters)
7. [Reproducibility notes](#7-reproducibility-notes)
8. [Citation](#8-citation)

---

## 1. Quick start

```bash
pip install -r requirements.txt
jupyter lab            # or: jupyter notebook
```

To regenerate solutions A and C and the single null **bit for bit** (notebooks 03, 03c and 02), use the reference
environment below. All other results do not depend on the computer.

### Reference environment

The computer on which all waveforms of the paper regenerate bit-identical (checked December 2026):

| | Reference setup |
|---|---|
| OS | Windows 11 (build 26100), 64-bit |
| CPU | Intel Core i7-10510U @ 1.80 GHz, 4 cores / 8 threads, AVX2 (no AVX-512) |
| Python | 3.9.1, 64-bit (python.org installer, no conda) |
| torch | 2.8.0+cpu (CPU build: Intel MKL 2025.2, oneDNN 3.7.1, OpenMP; default 4 threads) |
| numpy | 2.0.2 (OpenBLAS 0.3.27) |
| scipy · matplotlib · optuna | 1.13.1 · 3.9.4 · 4.7.0 |
| scikit-learn · plotly · pandas | 1.6.1 · 6.5.2 · 2.3.3 |
| ipykernel · nbformat | 6.31.0 · 5.10.4 |
| Environment variables | none set (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `MKL_CBWR` unset) |

To set it up:

```bash
python -m venv venv39              # with Python 3.9
venv39\Scripts\activate            # Linux/macOS: source venv39/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-exact.txt
```

To compare a computer with the reference setup, run `python env_report.py`. It writes `env_report.txt` with the
versions above and a numeric fingerprint (short hashes of a few fixed FFT, matrix and Adam computations). On the
reference setup the fingerprint is:

```
numpy fft (N=2**14)     : 5a7a3eb67d512099
numpy matmul 300x300    : 025094bbfea9a2c5
numpy exp/sin           : 4a81c41464718c81
np.random.seed(42) draw : 59cc0bd7448e6756
torch fft (N=2**14)     : 1c6ae2e954710d3b
torch matmul 300x300    : 374fbf0fa72e72da
torch exp(1j*phi)       : 04df4be2cd0c07ce
torch 200 Adam steps    : 0a1546adfffed80e
```

If the torch lines match, notebooks 02, 03 and 03c should return the stored waveforms sample for sample. If they
differ, the regenerated waveforms match in performance (within a few hundredths of a dB, see [§7](#7-reproducibility-notes)),
not sample by sample. The `np.random.seed(42)` line matches on every computer we tried, which is why the SER and RMSE
results (notebooks 06, 07, 11, 13) are bit-exact everywhere.

Open any notebook in this folder and press **Run All**. Every notebook ends with a **compare cell** that loads the
paper's own figure data from `article_results/` (or the numbers printed in the paper's tables) and prints **PASS / FAIL**.
Notebooks that reproduce a figure then draw it **as it appears in the paper** (same labels, colours and axes) and save it
in `outputs/` (e.g. `fig9_ser.png`). Each notebook is independent - run them in any order. Steps 1, 4, 5, 8 and 9 take about a minute each.

---

## 2. The validation notebooks

| # | Notebook | Paper result | Run time | Result of the check (on our machine) |
|---|---|---|---|---|
| 01 | `01_table1_fig6_pareto.ipynb` | **Table I**, **Fig. 6** | ~15 s | Table I exact · 1 344 trials, max diff 5·10⁻⁷ dB · 161-trial Pareto front identical |
| 02 | `02_fig3_fig4_single_null.ipynb` | **Fig. 3**, **Fig. 4** | ~3 min | chirp and linearized exact · proposed bit-identical on the reference setup, otherwise within 0.04 dB (see [§7](#7-reproducibility-notes)) |
| 03 | `03_solution_A.ipynb` | regenerates **solution A** | ~15 min | bit-identical to the stored A on the reference setup · otherwise Table II row A within 0.1 dB (see [§7](#7-reproducibility-notes)) |
| 03b | `03b_solution_B.ipynb` | regenerates **solution B** | ~11 min | Table II row B exact · waveform equal to the stored file (~1e-10) |
| 03c | `03c_solution_C.ipynb` | regenerates **solution C** (LPF in the loss) | ~11 min | bit-identical to the stored C on the reference setup · otherwise Table II row C after LPF within 0.05 dB (see [§7](#7-reproducibility-notes)) |
| 04 | `04_table2_fig8_matched_filter.ipynb` | **Table II**, **Fig. 8** | ~10 s | all 20 Table II values exact (LFM, linearized, A, B, C) · Fig. 8 max diff 5·10⁻⁷ dB |
| 05 | `05_fig7_psd.ipynb` | **Fig. 7** | ~5 s | max diff 5·10⁻⁷ dB |
| 06 | `06_fig9_ser.ipynb` | **Fig. 9** | ~70 min | all 3 curves bit-exact (seeded; A curve updated in Dec. 2026, see [§7](#7-reproducibility-notes)) |
| 07 | `07_fig10_rmse.ipynb` | **Fig. 10** | **~9 h** (10⁶ trials) | all 4 curves bit-exact (seeded; all 300 values equal to the 6 decimals of the `.dat` file) |
| 08 | `08_fig14_ambiguity.ipynb` | **Fig. 14** (a)–(c) | ~10 s | max diff 5·10⁻⁵ dB |
| 09 | `09_optuna_trial_rerun.ipynb` | 8 trials of the **Optuna database** (A, B and six others) | ~10 min | all identical (max diff 1.5·10⁻⁶ dB) |
| 10 | `10_optuna_full_search.ipynb` | the whole **Pareto search** | **~26 h** | new study, similar front (sampler has no seed) |
| 11 | `11_fig11_ser_C.ipynb` | **Fig. 11** (SER, solution C) | ~45 min | both curves bit-exact (seeded; C curve updated in Dec. 2026, see [§7](#7-reproducibility-notes)) |
| 12 | `12_fig12_matched_filter_C.ipynb` | **Fig. 12** (matched filter after LPF, C) | ~10 s | max diff 5·10⁻⁷ dB |
| 13 | `13_fig13_rmse_C.ipynb` | **Fig. 13** (RMSE with LPF, C) | **~4.1 h** (10⁶ trials) | all 3 curves bit-exact (seeded; all 300 values equal to the 6 decimals of the `.dat` file) |
| 14 | `14_fig14d_ambiguity_C.ipynb` | **Fig. 14(d)** (ambiguity after LPF, C) | ~10 s | max diff 5·10⁻⁵ dB |

Notebooks 01–09 (with 03b, 03c) and 11–14 are saved **with their outputs**, so the results can be read on GitHub without
running anything. Notebook 10 (~26 h) is saved without outputs.

```mermaid
flowchart LR
    DB[("data/optuna_study.db<br/>1 344 trials")] --> N01["01 · Table I, Fig. 6"]
    DB --> N09["09 · re-run one trial"]
    N10["10 · full search (26 h)"] -.-> DB
    N03["03 / 03b · regenerate A, B"] -.-> WF
    N03C["03c · regenerate C"] -.-> WFC[("data/simulation_results_lpf_considered.npz (C)")]
    WFC --> N04
    WFC --> N11["11-14 · Figs. 11, 12, 13, 14(d)"]
    WF[("data/simulation_results_1259.npz (A)<br/>data/simulation_results_871.npz (B)")] --> N04["04 · Table II, Fig. 8"]
    WF --> N05["05 · Fig. 7"]
    WF --> N06["06 · Fig. 9 SER"]
    WF --> N07["07 · Fig. 10 RMSE"]
    WF --> N08["08 · Fig. 14"]
    N02["02 · Fig. 3, 4 (single null)"]
```
<sub>Solid arrows: the notebook reads the stored file. Dashed arrows: the notebook regenerates that file from scratch.</sub>

---

## 3. How every notebook is built

Each notebook is a **copy of our original cells**, in the order we ran them, with nothing changed except parameters.
Above every code cell a short line says where it comes from:

> **non_linear_eq3_producing_C.ipynb, cell 4 (single optimisation run)** - parameters changed (lines marked `# <-- CHANGED`)

Every changed line carries the old value, so a reader sees exactly what differs from the original notebook:

```python
lr = 0.01  # <-- CHANGED (was: lr = 0.0264)
beta_nulls = 69.0997  # <-- CHANGED (was: beta_nulls = 1)
```

The only cells that are not original code are clearly labelled:

| Label | What it does |
|---|---|
| **Setup** (first cell) | makes `original_code/` importable and runs everything inside `outputs/`, so all saved figures and files land there |
| **Stored linearized waveform** / **Load the stored waveform** | loads a waveform from `data/` into the variable names the original cells use |
| **Compare with the article** (last cell) | reads the result above and the paper's data, prints PASS / FAIL |

---

## 4. Folder layout

```
(repository root)
├── README.md
├── requirements.txt
├── requirements-exact.txt       # exact versions of the reference setup (bit-identical A, C and single null)
├── env_report.py                # prints this computer's versions and numeric fingerprint (compare with §1)
├── 01_table1_fig6_pareto.ipynb  …  14_fig14d_ambiguity_C.ipynb   # one notebook per validation step
├── original_notebooks/          # the notebooks we worked in; every step quotes their cell numbers
│   ├── non_linear_eq3.ipynb               # optimisation, Optuna objective and Pareto plots
│   ├── non_linear_eq3_producing_C.ipynb   # single optimisation run used for solution A (cell 4)
│   ├── non_linear_eq3_final_version.ipynb # final version: solutions B and C (cells 5, 6)
│   └── ofdm_creation.ipynb                # OFDM link and SER Monte Carlo
├── original_code/               # our modules, unchanged (byte-identical copies)
│   ├── helper_functions.py      #   spectrum, Gram matrix, z-vector helpers
│   ├── OFDM_2.py                #   OFDM / QPSK, OFDM_freqs (the 52 null frequencies)
│   ├── version1.py              #   linearized (Vouras) solution: getphi
│   ├── null_depth_control.py    #   used by version1.py
│   ├── null_width_control.py
│   ├── sensing_operation_claude.py   # receiver filter, PSLR/ISLR after LPF, ROC, RMSE, ambiguity
│   └── figures_making_one_null.py    # Fig. 3 / Fig. 4 plotting script (pasted into step 2)
├── data/                        # the stored results the paper is built on
│   ├── optuna_study.db          #   all 1 344 Optuna trials
│   ├── simulation_results_1259.npz   # solution A (+ linearized waveform as s_lin)
│   ├── simulation_results_871.npz    # solution B (+ linearized waveform as s_lin)
│   └── simulation_results_lpf_considered.npz   # solution C (+ linearized waveform as s_lin)
├── article_results/             # the paper's figure data (.dat files used for the TikZ figures) + INDEX.md
├── outputs/                     # everything the notebooks save (figures, .npz, .csv)
└── docs/images/                 # pictures used in this README
```

The validation notebooks do not run the files in `original_notebooks/`; they contain copies of their cells, and the
notebook name and cell number quoted above every cell refer to these files.

---

## 5. What each notebook changes

<details>
<summary><b>01 · Table I and Fig. 6</b></summary>

Cells 0, 1, 3, 17, 26 of `non_linear_eq3.ipynb`. Changed: `db_file_path` points to `data/optuna_study.db`.
The linearized point in Fig. 6 uses the stored linearized waveform (see [§7](#7-reproducibility-notes)).
Compare: Table I (learning rate and each β as a percentage of the β sum) for #1259 and #871, all 1 344 trial values
against `pareto_all_trials.dat`, and the non-dominated set against `pareto_front.dat`.
</details>

<details>
<summary><b>02 · Fig. 3 and Fig. 4 - single null near 0.4 MHz</b></summary>

Cells 0, 1, 3 of `non_linear_eq3.ipynb`, cell 4 of `non_linear_eq3_producing_C.ipynb`, cells 5, 6, then
`figures_making_one_null.py`. Changed: the null list (one null at the FFT bin nearest 0.4 MHz), `lr = 0.01`,
all β = 1, the cell's `# one null:` normalisation block switched on instead of the 52-null block, the file name.
Cell 2 (zero start) is skipped: the single null starts from the linearized phase.
</details>

<details>
<summary><b>03 · Regenerate solution A</b></summary>

Cells 0–3 of `non_linear_eq3.ipynb`, cell 4 of `non_linear_eq3_producing_C.ipynb`, cells 5–7. Changed: only
`beta_nulls = 69.0997` (the cell already holds the other values of trial #1259, rounded to 4 decimals) and the output
file name. Compare: Table II row A, and the phase difference to the stored `simulation_results_1259.npz`.
</details>

<details>
<summary><b>03b · Regenerate solution B</b></summary>

Cells 0–5, 7, 9, 10, 11 of `non_linear_eq3_final_version.ipynb`. Changed in cell 5 (the single run without filter):
trial #871's β values exactly as typed in the final notebook (`lr = 0.0812`, `beta_islr = 23.416`, …), the
`# 52 Nulls After Pareto` normalisation block switched on instead of the `# one null:` block, and the file names.
`beta_islr` must be **23.416**: with 23.4164 (4-decimal rounding) the run ends at a different waveform.
Compare: Table II row B and the waveform against `data/simulation_results_871.npz`.
</details>

<details>
<summary><b>03c · Regenerate solution C</b></summary>

Cells 0–4, 6, 7, 9, 10, 11 of `non_linear_eq3_final_version.ipynb`. Cell 6 runs **unchanged**: B's β values and the
receiver LPF [0, B] applied before PSLR and ISLR enter the loss. Changed: only the file name read in cell 11.
Compare: Table II row C.
</details>

<details>
<summary><b>11–14 · Solution C: Figs. 11, 12, 13 and 14(d)</b></summary>

Same cells as notebooks 06 (SER), 12 = cell 11 of `non_linear_eq3_final_version.ipynb` (matched filter after the LPF),
07 (RMSE) and 08 (ambiguity), run on `data/simulation_results_lpf_considered.npz`. Changed: the file names; in 13 the
receiver filter stays on (as in the paper's Fig. 13), with the paper's 10⁶ trials per SNR point.
</details>

<details>
<summary><b>04 · Table II and Fig. 8</b></summary>

Cells 0, 3, 7 of `non_linear_eq3.ipynb` for the columns without filter and the matched filter (Fig. 8), then
`sensing_operation_claude.py` main() sections 1–3 for the columns after the receiver LPF [0, B]. Both run for
`simulation_results_1259.npz` (A), `simulation_results_871.npz` (B) and `simulation_results_lpf_considered.npz` (C).
Changed: the file names.
</details>

<details>
<summary><b>05 · Fig. 7</b></summary>

Cells 0–3 of `ofdm_creation.ipynb`, for B and then A. Changed: the file name loaded in cell 2 and the figure name.
</details>

<details>
<summary><b>06 · Fig. 9 - SER</b></summary>

Cells 0–6 and 8 of `ofdm_creation.ipynb`. Changed in the SER cell: `StC_ratio = [1]`, the four linearized (Vouras)
lines switched on, the CSV and figure names. Then cells 2 and 8 again for curve A (`simulation_results_1259.npz`,
linearized lines left commented out as in the original). Quick check: `SNR = [0, 2, 4, 6, 8, 10]` (~5 min).
</details>

<details>
<summary><b>07 · Fig. 10 - range RMSE</b></summary>

`sensing_operation_claude.py` main() sections 1–7, for B and then A. Changed: the file names, and the filter band in
section 2 is opened to the full band [−Fs/2, Fs/2] - the paper's Fig. 10 is computed on the transmitted waveforms
**without** the receiver filter. `N_TRIALS_SWEEP = 1_000_000` as in the paper (~4.4 h per waveform);
`20_000` gives a noisier quick look in ~5 min. A one-line cell (not original) restarts the module's random generator
before the A half, as a separate run of the script would; with it, all four curves are bit-exact.
</details>

<details>
<summary><b>08 · Fig. 14 - ambiguity functions</b></summary>

`sensing_operation_claude.py` main() sections 1, 2 and 8 for `simulation_results_871.npz`. Changed: the file name.
</details>

<details>
<summary><b>09 · Re-run Optuna trials</b></summary>

Cells 0, 3, 14 of `non_linear_eq3.ipynb` (cell 14 without the study launch at its end). The compare cell reruns eight
stored trials - A (#1259), B (#871) and six others - and compares the three objectives with the database.
</details>

<details>
<summary><b>10 · Full Pareto search</b></summary>

Cells 0, 3, 14 of `non_linear_eq3.ipynb`. Changed: `population_size=50`, `n_trials=1344`, and a storage file
`outputs/optuna_study_new.db` so the results are kept (re-running continues the study).
</details>

---

## 6. Simulation parameters

| Symbol | Value | Where in code |
|---|---|---|
| Chirp bandwidth `B` | 2 MHz (sweep 0 → B) | cell 0, `sensing_operation_claude.py` |
| Pulse / OFDM symbol duration `T` | 60 µs | same |
| Sampling rate `fs` | 10 MHz (= 5B) → `N = 600` samples | same |
| Spectral analysis size | 2¹⁴ | `N_fft` |
| Nulls | 52 active OFDM subcarriers around 1 MHz, spacing 1/T = 16.67 kHz | `OFDM_freqs(64, only_active=True)` |
| OFDM | 64 subcarriers: 48 QPSK (Gray) data, pilots ±7, ±21, DC, 11 guards | `OFDM_2.py`, SER cells |
| Sensing-to-communication ratio `r` | 1 | SER cell |
| Optuna objective | zero start, Adam, 5 000 iterations, best-loss φ | cell 14 |
| NSGA-II | population 50, 1 344 trials, `β ∈ [10⁻², 10²]`, `lr ∈ [10⁻⁴, 10⁻¹]` log-uniform | `optuna_study.db` |
| Waveform export | zero start, 50 000 iterations, β rounded to 4 decimals | cell 4 (C notebook) |
| PSLR / ISLR | mainlobe = peak ± 1/B (±5 samples), trapezoidal energies | cell 3 |
| Receiver LPF | ideal `[0, B]`, mainlobe widened to the first nulls | `bandpass_filter`, `calculate_mf_pslr_islr_numpy` |
| RMSE Monte Carlo | target 1500.15 m, SNR −18 … −4 dB (100 points), 10⁶ trials, `default_rng(42)` | `sensing_operation_claude.py` |

---

## 7. Reproducibility notes

* **The stored waveforms are the reference.** `data/simulation_results_1259.npz` (A), `data/simulation_results_871.npz` (B)
  and `data/simulation_results_lpf_considered.npz` (C) are the waveforms behind the paper. Every figure and table computed
  from them is reproduced exactly (notebooks 04, 05, 08, 12, 14) or bit for bit (SER, notebooks 06 and 11).
* **Regenerating a waveform is machine-dependent.** 50 000 Adam steps are a long chain of floating-point operations;
  different processors and library versions round the last digits differently, so a regenerated waveform is not
  identical sample by sample. Its performance is: solution A comes back within about 0.05 dB on Table II, solution C within
  0.05 dB after the LPF, the single null within 0.04 dB. A seed does not help here, because the run contains no random numbers. On one machine the
  result is the same every time.
* **On the reference setup, A, C and the single null regenerate bit-identical.** With the versions in
  `requirements-exact.txt` (Windows 11, Intel Core i7-10510U, Python 3.9.1, torch 2.8.0 CPU, numpy 2.0.2), notebooks 03
  and 03c return waveforms equal to `data/simulation_results_1259.npz` and `data/simulation_results_lpf_considered.npz`
  in every sample, and notebook 02 returns the single-null waveform `data/simulation_results_one_null.npz`, which
  reproduces Figs. 3 and 4 to the rounding of the `.dat` files (checked December 2026). On a Linux server (Xeon, AVX-512, torch 2.15.0, numpy 2.5.3) the same notebooks give
  A within 0.015 rad RMS in phase. `outputs/simulation_results_A_regenerated.npz` (notebook 03) and
  `outputs/simulation_results_lpf_considered.npz` (notebook 03c) and `outputs/simulation_results_one_null.npz` (notebook 02)
  are the bit-identical A, C and single-null waveforms regenerated on the reference setup.
* **The linearized solution** (`getphi`) solves an ill-conditioned linear system (condition number ~3·10¹³), so the
  value computed on the fly differs slightly between machines. The notebooks use the stored linearized waveform
  (`s_lin` in the `.npz` files), which is the one in the paper.
* **Fig. 10 is computed without the receiver filter**, on the transmitted waveforms; `sensing_operation_claude.py`
  filters by default, so notebook 07 opens the filter band.
* **The RMSE Monte Carlo is seeded** (`default_rng(42)` in `sensing_operation_claude.py`) and reproduces the article
  bit for bit when the sections run in order with the paper's 10⁶ trials: the ROC (section 5) and correlation plot
  (section 6) draw from the same generator before the RMSE sweep, so they must not be skipped. Figs. 10 and 13 are
  bit-exact (notebooks 07 and 13).
* **SER is seeded** (`np.random.seed(42)` at the start of the SER cell), so every SER curve is bit-exact, and the
  same on every computer (notebooks 06 and 11 give identical error counts on the reference setup and on a Linux server).
* **The A curve of Fig. 9 and the C curve of Fig. 11 were updated in December 2026.** In the first submission these two
  curves had been computed from earlier versions of the A and C waveforms: with the same code and the same random draws
  (the linearized curve of the same run matches exactly), only the waveform can explain the small differences (within
  Monte Carlo error). They were replaced by the curves of the final stored waveforms, computed by notebooks 06 and 11, so
  every figure now comes from the same waveforms. The previous values are in the git history of `article_results/`.
* **The Optuna sampler has no seed**, so a new search (notebook 10) explores different β values and gives a similar,
  not identical, Pareto front. Notebook 09 shows that the stored trials come from this code. Like the 50 000-step
  waveform runs, a few trials follow a rounding-sensitive path, so on another computer their last digits can differ
  slightly from the database.
* **Solution B regenerates exactly** (notebook 03b): its best result is reached early (iteration 705), before rounding
  differences can grow, so the regenerated waveform equals the stored one to ~10⁻¹⁰.
* **Solution C regenerates to the same filtered performance** (notebook 03c; bit-identical on the reference setup): PSLR / ISLR after the LPF within ~0.05 dB of
  Table II. Its best result is reached late (iteration ~24 700), so, as for A, the waveform itself is machine-dependent, and
  the unfiltered PSLR / ISLR (which C does not optimise) can differ by a few dB. The stored C waveform of the original run
  gives Table II row C exactly (notebook 04).

---

## 8. Citation

```bibtex
@article{nikcha2027beyond,
  title   = {Beyond First-Order Spectral Nulling: Phase-Optimized Waveform Design for Integrated Sensing and Communication},
  author  = {Nikcha, Ori and Naveh, Harel and Weiss, Amir},
  journal = {IEEE Transactions on Aerospace and Electronic Systems},
  note    = {submitted},
  year    = {2027}
}
```

**Baseline reproduced in this repository:** P. Vouras, "Frequency modulated waveforms for integrated imaging and communications," *58th Asilomar Conf. Signals, Systems, and Computers*, 2024, pp. 894–897.

**Contact:** Ori Nikcha · Harel Naveh — Bar-Ilan University. Supervisor: Dr. Amir Weiss.
