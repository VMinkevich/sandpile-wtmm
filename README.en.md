[Русский](README.md) · **English**

# Wavelet Leaders and WTMM in a Sandpile Cellular Automaton

[Reproduce the results](#how-to-reproduce-the-results) · [Key findings](#key-findings) · [Paper (PDF)](output/pdf/sandpile-en.pdf) · [Notebook](notebooks/01_sandpile_en.ipynb) · [Computational appendix (PDF)](output/pdf/sandpile-notebook-en.pdf) · [LaTeX](report/sandpile-en.tex)

**Vitaly Minkevich** · HSE University · MSc in Artificial Intelligence, Year 2

How can we tell a change in a signal before a burst of activity from a change caused by moving the observation window? This course project on early warning signals for critical transitions compares wavelet leaders (WL) with the wavelet transform modulus maxima (WTMM) method. The data consist of 39 time series of unstable site counts in a sandpile cellular automaton.

**Main finding.** For 256-step windows, WTMM estimates change less under a one-step shift. Wavelet leaders change less under a 32-step shift. Before bursts, both methods show a smaller change in the second coefficient than at control times in only **13 of 31 series**. We found no universal precursor in this sample.

![Median absolute changes in two coefficients for window shifts of 1 to 32 steps. The wavelet leader curves have local minima at 16 and 32 steps.](output/figures/phase-en.png)

*Lower values indicate greater stability under a window shift. Blue denotes wavelet leaders and orange denotes WTMM. [Figure data](output/tables/phase.csv).*

## How to reproduce the results

Run the commands below from the repository root on macOS or Linux with Python 3.12 and Make. You can read the paper and the executed notebook without installing any packages.

### Recompute the metrics without the raw data

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make metrics-en
make check
```

If you use uv, replace the first two commands with `uv venv --python 3.12` and `uv pip install -r requirements.txt`.

- **`make metrics-en`** recomputes the statistics below from individual windows, window pairs and simulated paths. It prints the results without changing any files.
- **`make check`** validates both executed notebooks, figures, PDFs and numerical results. Each notebook contains 23 executed code cells and 12 figures. The shared analysis covers 46,488 windows.
- **`make paper-en`** builds the English paper from its [LaTeX source](report/sandpile-en.tex), the tables and the vector graphics embedded in the English notebook. It requires [Tectonic](https://tectonic-typesetting.github.io/). The build uses a temporary directory for intermediate files.

### Run the full study from scratch

**The 39 original CSVs are excluded from Git.** The course dataset comes with no stated terms for public redistribution. If you have the Sandpile dataset, place the original files in `data/raw/`. The loader checks filenames, dimensions and checksums against the [manifest](data/manifest.csv). See the [data guide](data/README.en.md) for details.

With the dependencies and Tectonic installed, run

```bash
make all-en
```

This runs the tests, executes the notebook in a fresh kernel, updates the tables and figures, builds the paper and checks the results. Use `make notebook-en` to rerun the analysis without LaTeX. You can also run the notebook cell by cell in Jupyter or VS Code using the kernel from `.venv`.

The Russian edition uses `make all`, `make notebook`, `make metrics` and `make paper`. Both languages use the same Python analysis and numerical tables. The figures and PDFs have separate filenames.

## Data and study design

| Parameter | Value |
|---|---|
| Sample | 39 series of 10,000 steps each, 390,000 observations in total |
| Groups | 32 main series and 7 sparse series with the `_ns` suffix |
| Sliding windows | 128, 256, 512 and 1,024 steps, with a stride of 32 |
| Transforms | WL with the Daubechies db2 wavelet and WTMM with the second derivative of a Gaussian |
| Availability rule | At least four positive amplitudes at each of four scales |
| Reproducibility | Python 3.12.3, [pinned dependencies](requirements.txt), random seed 1729 |

The first coefficient describes typical local regularity. The second captures the curvature of the scaling function near moment order zero. We use **c₁** and **c₂** for WL and **τ′(0)** and **τ″(0)** for WTMM. Section 3 of the [paper](output/pdf/sandpile-en.pdf) gives the derivations and algorithms.

## Key findings

### 1. Choosing a window length

In the main group over steps 6,001–10,000, **256 steps was the shortest length tested at which both methods yielded estimates in every window**. In shorter windows WTMM loses more maxima lines at coarse scales.

| Window length | Windows | WL availability | WTMM availability |
|---|---:|---:|---:|
| 128 | 3,872 | 100% | 55.1% |
| **256** | **3,744** | **100%** | **100%** |
| 512 | 3,488 | 100% | 100% |
| 1,024 | 2,976 | 100% | 100% |

At 128 steps, the choice of minimum count matters. Requiring five amplitudes instead of four reduces availability to 0% for WL and 13.0% for WTMM. [Availability by group](output/tables/coverage.csv) · [Minimum count sensitivity](output/tables/support.csv)

### 2. Sensitivity to window shifts

For each series we take the median absolute change in each estimate after shifting the window. We then take the median across 32 series. At 256 steps, all 736 pairs are available for both shifts. A smaller change indicates greater stability.

| Shift | WL · c₁ | WTMM · τ′(0) | WL · c₂ | WTMM · τ″(0) |
|---|---:|---:|---:|---:|
| 1 step | 0.0407 | **0.0016** | 0.0277 | **0.0008** |
| 32 steps | **0.0228** | 0.0260 | **0.0114** | 0.0140 |

The [shift comparison](output/tables/shifts.csv) uses 23 window positions per series. The figure at the top uses four positions per series and tests every shift from 1 to 32. Shifts of 16 and 32 steps preserve the alignment of the overlapping part of the WL windows at all four levels. This explains the local minima of the blue curves.

**Accuracy check.** For 200 Brownian paths of length 256, the theoretical coefficients are 0.5 and 0. WL has a lower root mean squared error (RMSE) for the first coefficient, while WTMM has a lower RMSE for the second. We therefore assess accuracy and stability separately.

| [RMSE on simulated data](output/tables/brownian.csv) | WL | WTMM |
|---|---:|---:|
| First coefficient | **0.0676** | 0.0817 |
| Second coefficient | 0.0918 | **0.0780** |

### 3. What changes before a burst?

We set a threshold for each series at the 99th percentile of activity over steps 6,001–8,000. During steps 8,001–10,000, a burst is a strict exceedance after 64 steps without an exceedance. We found **116 bursts** in 31 of the 32 main series. The **992 control times** met the same condition over the preceding 64 steps, with no exceedance at the control time itself.

For each event or control time we compare two adjacent 256-step windows. The later window ends one step before that time. Within each series, we subtract the median change at control times from the median change before bursts. We call this difference the **contrast**.

| Second coefficient | Median contrast | 25th to 75th percentile | Below control |
|---|---:|---:|---:|
| WL · c₂ | −0.0120 | −0.0307 to +0.0069 | 20 of 31 |
| WTMM · τ″(0) | −0.0112 | −0.0478 to +0.0073 | 20 of 31 |

![Event minus control changes for both coefficients. Points fall on both sides of zero for each method.](output/figures/contrast-en.png)

Each dot represents one series. The diamond marks the median and the thick segment spans the middle 50% of values. Although each method gives a negative contrast in 20 of 31 series, the two sets differ. Both contrasts are negative in **13 series**, the signs differ in **14**, and both are positive in **4**.

[Event labels](output/tables/labels.csv) · [Paired changes](output/tables/event_deltas.csv) · [Contrasts](output/tables/contrasts.csv) · [Sensitivity to control selection](output/tables/control_sensitivity.csv)

## Limits of interpretation

- The series record unstable site counts without physical avalanche labels. The study describes changes before threshold bursts. Evaluating avalanche forecasts would require independent event labels.
- Windows overlap and some series [share initial segments](output/tables/prefixes.csv). The number of windows therefore overstates the number of independent observations. Interquartile ranges describe the spread across series.
- The conclusions depend on window length. At 512 steps, the [median contrast](output/tables/contrasts.csv) for the second WTMM coefficient changes sign to +0.0012. Section 7 of the paper examines other event definitions.

## Repository guide

| Task | Files |
|---|---|
| Data checks and exploratory analysis | [data.py](sandpile/data.py) · [Series characteristics](output/tables/inventory.csv) |
| Wavelet leaders, maxima lines and spectrum estimation | [wavelets.py](sandpile/wavelets.py) |
| Sliding windows, control processes and events | [study.py](sandpile/study.py) · [Metric calculations](scripts/metrics.py) |
| Figures and paper build | [figures.py](sandpile/figures.py) · [paper.py](sandpile/paper.py) |
| Execution and checks | [Makefile](Makefile) · [Scripts](scripts) · [Tests](tests) |

<details>
<summary>Table conventions</summary>

- The columns `t` and `e` use one-based step numbers. A window of length `w` ending at `t` corresponds to the Python slice `x[t-w:t]`. For an event at step `e` and gap `gap`, the window ends at `e-1-gap`.
- `wl_c1` and `wl_c2` are the slopes of the mean and variance of log leaders. `wt_c1` and `wt_c2` estimate the first and second derivatives of the WTMM scaling exponent at moment order zero.
- For each method, `n_min` is the smallest positive amplitude count across scales. `r1` and `r2` are the coefficients of determination of the two regressions. `wt_span` stores α(−2)−α(2). We interpret this span only where `wt_concave = 1`.
- Read compressed tables such as [sliding windows](output/tables/rolling.csv.gz) and [pre-event windows](output/tables/event_windows.csv.gz) directly with `pandas.read_csv`.

</details>

<details>
<summary>Development and code checks</summary>

Install [development dependencies](requirements-dev.txt) with `.venv/bin/python -m pip install -r requirements-dev.txt` or `uv pip install -r requirements-dev.txt`. Run `make hooks` once after cloning.

- `make lint` checks Python modules and notebook cells without changing files.
- `make format` applies safe Ruff fixes, sorts imports and formats code.
- `make test` runs the tests. Without the course CSVs it skips only the event catalogue test. An incomplete dataset or a checksum mismatch fails the test.
- The pre-commit hooks check staged Python and Jupyter files without rerunning the analysis.

See [pyproject.toml](pyproject.toml) and [.editorconfig](.editorconfig) for formatting rules. The computational appendix is a PDF snapshot. Use the `.ipynb` file to rerun the analysis.

</details>
