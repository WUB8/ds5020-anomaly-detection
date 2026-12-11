# Anomaly Detection with the Multivariate Normal Distribution

DS5020 Intro Linear Algebra & Probability — Final Project (Topic 9)

We fit a multivariate normal model N(μ, Σ) to a genuine user's keystroke timings
(log hold times and latencies), score new typings with the squared Mahalanobis distance
d² = (x − μ)ᵀ Σ⁻¹ (x − μ), and flag a reading as anomalous when d² exceeds the
(1 − α) quantile of the χ²_d distribution. Everything is implemented from scratch in NumPy.

**Final report:** [`docs/final_report/main.tex`](docs/final_report/main.tex) (LaTeX source; compile with pdfLaTeX + BibTeX, or upload
[`docs/final_report_overleaf.zip`](docs/final_report_overleaf.zip) to Overleaf). It combines Iterations 2 and 3 and answers the five
assigned questions in Section 6.

## Team

| Member | Role | Project Leader |
|---|---|---|
| Bijun Wu | Implementation and Data Lead | Iteration 2 |
| Kanchan Patkar | Math and Derivations Lead | Iteration 3 |

## Repository structure

```
src/       Python code (data loading, simulation, method)
data/      datasets (raw files are NOT committed — see below)
figures/   plots produced by the scripts
docs/      reports: final_report/ (final technical report), report/ = Iteration 2, report_iteration3/ = Iteration 3;
           presentation/ (slides, deck builder, demo page); Excel project plan
```

## Setup

Requires Python 3 (tested with 3.14) with `numpy`, `pandas`, `matplotlib` and `scipy`, pinned in `requirements.txt`. In a fresh virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Code

| File | What it is |
|---|---|
| `src/methods.py` | The method from scratch (NumPy only, no `numpy.linalg`/SciPy). One `my_` function per algorithm step, with its equation in a comment: `my_mle`, `my_jacobi_eig`, `my_inv_sqrt`, `my_whiten_distance2`, `my_ldl`, `my_cholesky`, `my_forward_sub`, `my_mahalanobis2`, `my_inverse`, `my_threshold` (χ² quantile), `my_threshold_F` (small-sample F threshold), `my_decide`, `my_rates` |
| `src/simulate.py` | Iteration 2 simulation model as functions: `simulate_normal(d, n, seed)`, `simulate_t(...)` (stress test), `add_duplicate_feature(X)` |
| `src/diagnostics.py` | Checks only: `report()` comparison helper, verification-table rows, assumption checks, Q-Q plots |
| `src/load.py` | Load and describe the real data |
| `src/iteration2_check.py` | The Iteration 2 simulation script, unchanged, to reproduce the Iteration 2 numbers |
| `src/baseline_euclidean.py` | Baseline for the presentation: Euclidean vs Mahalanobis distance on all 51 users (matched false-alarm rate and equal-error rate) |
| `src/make_demo.py` | Builds the interactive demo page `docs/presentation/demo.html` (one offline file; open it in a browser) from our from-scratch scores for all 51 users |
| `src/final_questions.py` | Final report, Section 6: experiments for the five assigned questions (per-channel baseline, autocorrelation and drift, threshold calibration, contribution analysis, gated adaptive detector); output saved in `docs/final_report/final_questions_output.txt` |
| `src/demo.py` | Live demo: one user, one setting changed on the command line (`--user`, `--alpha`, `--threshold`, `--features`) |

`numpy.linalg`, SciPy and scikit-learn are used only in the scripts below, to check our answers.

## Running

All scripts run from the project root. Seeds are fixed, so everyone gets the same numbers; figures go to `figures/`.

The tiny example step by step (4 points in R², exact fractions; Iteration 3 Q1, Q2):

```bash
python3 src/small_example.py
```

The simulation test (truth and library comparisons, error against n, stress tests, assumption checks on simulated data):

```bash
python3 src/check_simulation.py
```

The real data and the library comparison (needs the data file, see below):

```bash
python3 src/run_real.py
```

The Euclidean baseline and the live demo used in the presentation (also need the data file):

```bash
python3 src/baseline_euclidean.py
```

```bash
python3 src/make_demo.py
```

```bash
python3 src/demo.py --user s030 --features raw
```

Each script ends with the rows it contributes to the verification table in the report.

## Reproducing the final report

Every number and figure in the final report is printed or saved by one of the scripts below. From the
project root, after the setup step (the data file is fetched on first use):

```bash
python3 src/load.py && python3 src/small_example.py && python3 src/check_simulation.py && python3 src/run_real.py && python3 src/baseline_euclidean.py && python3 src/final_questions.py
```

| Report section | Script | Output |
|---|---|---|
| 2 Data (Table 2, Figures 1–2) | `src/load.py` | `figures/real_hold_time_hist.png`, `figures/real_typing_time_by_rep.png` |
| 4.7 Validation (hand-worked example) | `src/small_example.py` | printed, exact fractions |
| 4.7 Validation (simulation, Figure 4) | `src/check_simulation.py` | `figures/sim_*.png` |
| 4.2 Assumptions, 5 Results (Tables 7–8, Figures 5–6, Appendix C) | `src/run_real.py` | `figures/real_*.png` |
| 5 Results (Euclidean baseline, EER) | `src/baseline_euclidean.py` | printed |
| 6 Answers to Q1–Q5 (Tables 9–12, Figures 7–11) | `src/final_questions.py` | `figures/final_q*.png`; output saved in `docs/final_report/final_questions_output.txt` |

The whole run takes under a minute. Seeds are fixed, so a fresh clone reproduces the committed figures exactly;
the report's figures are copies of these, in `docs/final_report/figures/`.

## Data

We use the **CMU Keystroke Dynamics Benchmark** (Killourhy and Maxion, 2009): 51 subjects each
typed the password `.tie5Roanl` 400 times; each row has 31 timing features (hold times and
key-to-key latencies). Source: https://www.cs.cmu.edu/~keystroke/

- **Size:** 20,400 rows x 34 columns (`subject`, `sessionIndex`, `rep`, 31 timings in seconds), about 4.5 MB, no missing values.
- **Licence:** there is no formal licence. The authors make the data and evaluation procedure "freely available for use" and ask that work using it cite K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics", DSN 2009, and let them know of any publication. We therefore do not redistribute the file.

The raw file is not stored in Git. **It is downloaded automatically** into `data/` the first time any
script needs it (`load_raw` in `src/load.py`, which also checks it has 20,400 rows). To download it by hand instead:

```bash
curl -L -o data/DSL-StrongPasswordData.csv https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv
```

Then load and describe it (size, types, missing values, summary statistics, two plots in `figures/`):

```bash
python3 src/load.py
```
