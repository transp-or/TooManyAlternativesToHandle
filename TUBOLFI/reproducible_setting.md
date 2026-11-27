# Reproducible settings — BOLFI 
Updated 2026-11-27 (BOLFI-SA re-run with the current code, results in `result/SA/`; previous update 2026-09-07) 
**Reports only the runs
kept** — one BOLFI-SA run per `(J, N)` in `result/SA/`: full runs of 2026-11-27 with the current
code, **seed 42 for every dataset** (no seed selection).

`run_bolfi_canonical_v2.py` reads/writes `result/SA/{data_id}/` (`RESULT_FOLDER` at the top of the
script). The earlier BOLFI-SA runs are still in `final_result/SA/`; they are no longer the ones
reported here.

Model: MNL, 10 restaurant-attribute betas, true values from `get_base_parameters(10)`. Ethiopian is the omitted cuisine reference (its ASC fixed at 0).

Layout:

```
result/
└── SA/   J{100,200,500}_P10_N{10k,20k,50k}_I0C0M0_D5+6_SIM30/   (9 folders, reported in §2)
final_result/
├── README.md
└── SA/   J{100,200,500}_P10_N{10k,20k,50k}_I0C0M0_D5+6_SIM30/   (9 folders, earlier BOLFI-SA runs)
```

Each folder: `bolfi_training_results_summary(5+6).pkl` for bolfi training GP model and associated parameters, `bolfi_{INITIAL,FINAL}_train_X/Y(5+6).csv` for samples over iterations,
`MCMC_summary_{iter_max,early_stop}.csv` for the summary of MCMC result for parameter posterior, `MCMC_trace_{iter_max,early_stop}.nc` for the full MCMC trace, and the
`MLBA_*` / `GP_fitness_trajectory` PDFs for the visual check of evolved GP performance.

Folders in `result/` also hold `time_log.txt`: the time of every step, the split of the training
time (stage 1, stage switch, stage 2, up to the early stop) and the number of utility evaluations.
They have no `MLBA_joint_*` PDFs (the likelihood-profile plots are commented out in `gp_retrive`).
`result/SA/J100_P10_N10k_…/` also holds `MCMC_{summary,trace}_early_stop_tol=<q>.{csv,nc}` from
`run_bolfi_mcmc_by_tol.py` (tolerance quantiles 0.80, 0.85, 0.90, 0.95).

---

## 0. Environment

The results were produced in an isolated Python virtual environment. Recreate it from just two things:

| | |
|---|---|
| **Python** | **3.11** (exact build used: 3.11.7; any 3.11.x is fine) |
| **Packages** | On Windows x86-64, `TUBOLFI/requirements-lock.txt` is the full `pip freeze` (95 packages, every version pinned). On macOS/Linux, install the portable direct-dependency list `TUBOLFI/requirements.txt`: the Windows lockfile includes Intel-only packages unavailable on those platforms. |
| **Platform** | developed on Windows x86-64, **CPU only** (`DEVICE = "cpu"`, `torch.set_default_dtype(float64)`). Linux/macOS x86-64 CPU should reproduce to within MCMC noise; other archs / GPU are untested. |
| key versions | `torch 2.9.0`, `botorch 0.16.0`, `gpytorch 1.14.2`, `linear-operator 0.6`, `numpy 2.3.4`, `pandas 2.3.3`, `scipy 1.16.3`, `scikit-learn 1.7.2`, `joblib 1.5.2`, `pymc 5.26.1`, `pytensor 2.35.1`, `arviz 0.22.0`, `xarray 2025.10.1`, `h5netcdf 1.7.3`, `matplotlib 3.10.7` |

Recreate (venv or conda — either works):

```
# venv
python3.11 -m venv .venv && . .venv/bin/activate      # or .venv\Scripts\activate on Windows
pip install -r TUBOLFI/requirements.txt

# conda
conda create -y -n bolfi-env python=3.11 && conda activate bolfi-env
pip install -r TUBOLFI/requirements.txt
```

All commands below assume the working directory is `.../codes/LFI/TUBOLFI/` and that this
environment's `python` is on `PATH` (shown as `python` throughout).

---

## 1. Settings (all datasets)

| block | setting |
|---|---|
| **Data** | `../data/data/final_2310/restaurants_J{J}_P10_N{N}_I0C0M0.csv`, `../data/data/final_2310/choices_J{J}_P10_N{N}_I0C0M0.csv`; `I=0 C=0 M=0` |
| **Discrepancy** | `--dis_type 5+6` (stage 0 = utility-based, stage 1 = attribute-based); `global_sd` calibrated at the stage-0→1 switch (`cholesky(inv(Omega_hat))`) |
| **Sims / eval** | `--sim_num 30` |
| **BO / TuRBO** | `--batch_size 2`, `--convergence_type fixed`, `max_iters = 150*P = 1500`, `--system windows` (threaded batch discrepancy eval) |
| **GP surrogate** | `SingleTaskGP`, `ScaleKernel(MaternKernel(nu=2.5, ARD, lengthscale in [0.005, 3.0]))`, `GaussianLikelihood(noise in [1e-6, 1e-2])`, `Standardize` outcome, `Normalize` inputs; refit via `fit_gpytorch_mll` each iteration |
| **Noise `cov0`** | `est_sigma2`: variance of 50 repeated stage-1 neg-discrepancy sims at the BO incumbent |
| **MCMC likelihood** (hardcoded in `MCMC_sampling`, no CLI flag) | `llk_mode = "trust"`: `logL = logPhi((mu - tol)/sqrt(cov0 + Sigma)) + logsigmoid(-s*(Sigma/sig_max - 1)).clamp_min(-50)` |
| | `sigma_trust_c = 3.0` -> `sig_max = 3 * q95(Sigma at training inputs)`; `gate_sharpness s = 10.0` |
| **tol_quantile** (passed to `gp_retrive` in `main()`, overrides the pkl's training value) | **0.85** for both `iter_max` and `early_stop` (was 0.90 for `iter_max` — lowered 2026-09-06, +6 pp SA `iter_max` coverage) |
| **MCMC sampler** | `pm.DEMetropolisZ(tune_drop_fraction=0.9, scaling=5e-4, tune="lambda")`; `pm.sample(tune=2500, draws=5000, chains=4, cores=4, initvals = BOLFI best point, random_seed=42)` — 20 000 post-tuning samples. (was `tune=2000, draws=6000`; changed 2026-09-07 — fixed `SA J500/N10k` iter_max mixing (r̂ 1.05→1.03, ess 91→293); everything else within ±1 beta) |
| **Prior (MCMC)** | `beta_k ~ Normal(0, 10)` iid |
| **Device / dtype / threads** | CPU, `float64`; `num_threads = 24` at the top of the script (see §1a); `PYTENSOR_FLAGS="openmp=False"`, `pytensor.config.floatX="float64"` (set in `MCMC_sampling`) |
| **Environment** | see §0 |

### 1a. Thread setting (`num_threads`)

`num_threads` is set once, at the top of each run script (`run_bolfi_canonical_v2.py`,
`run_bolfi_mcmc_alone.py`, `run_bolfi_mcmc_by_tol.py`), and is written to `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS`. Its value is 24 unless the environment variable
`BOLFI_NUM_THREADS` is set; the job script `script_Bolfi.run` sets it to the number of CPUs assigned
to the job. Every result in §2 was made with **`num_threads = 24`** on an i9-13900KF (24 physical
cores, 32 logical processors).

### 1b. Simulator

| | BOLFI-SA |
|---|---|
| `--simulator_type` | `SA` — `sa_simulator`: Multiple-Try Metropolis on the discrete choice, per-slot deterministic RNG + per-slot carried chain (reproducible under threaded batch eval) |
| SA knobs | `--mh_steps 30` (init sweeps), `--mh_steps_warm 20,10` (BO sweeps stage0,stage1), `--sa_mtm_m 5` (tries/sweep). `carry=True`, `cold_bo_iters=1` are **hardcoded** in the `reset_sa_simulator()` call. |

---

## 2. Results kept (`result/SA/`)

`cov` = # of 10 betas whose true value is inside the **95% HDI** stored in the summary file.
`||best-t||` = Euclidean distance of
the BO incumbent from the true beta (GP-fitness proxy), shown as **`iter_max slice / early_stop
slice`** — `early_stop` always searches a strict subset of the acquired points
(`iter_early_stop < n_points` for every run), so the two are listed even when equal; they differ
only when the BO's best point was acquired *after* `iter_early_stop`.

Both retrievals use `tol_quantile = 0.85`. Every number is from the **2026-11-27 full runs**
(training and MCMC, `tune=2500, draws=5000`).

### BOLFI-SA — `result/SA/` (95% HDI; current code, runs of 2026-11-27)

| J | N | seed | \|\|best-t\|\| (im / es) | iter_max cov (r_hat / min ess) | early_stop cov (r_hat / min ess) |
|---|---|---|---|---|---|
| 100 | 10k | 42 | 0.24 / 0.24 | 7/10 (1.02 / 382) `jap,kor,mex` | 9/10 (1.02 / 495) `jap` |
| 100 | 20k | 42 | 0.10 / 0.10 | **10/10** (1.02 / 579) | **10/10** (1.04 / 160) |
| 100 | 50k | 42 | 0.16 / 0.16 | 9/10 (1.01 / 503) `jap` | **10/10** (1.01 / 515) |
| 200 | 10k | 42 | 0.11 / 0.07 | **10/10** (1.01 / 272) | **10/10** (1.02 / 518) |
| 200 | 20k | 42 | 0.17 / 0.17 | **10/10** (1.01 / 574) | **10/10** (1.01 / 464) |
| 200 | 50k | 42 | 0.16 / 0.16 | **10/10** (1.01 / 493) | **10/10** (1.01 / 458) |
| 500 | 10k | 42 | 0.09 / 0.09 | **10/10** (1.03 / 235) | **10/10** (1.01 / 496) |
| 500 | 20k | 42 | 0.16 / 0.22 | **10/10** (1.03 / 158) | 9/10 (1.01 / 472) `kor` |
| 500 | 50k | 42 | 0.25 / 0.25 | 9/10 (1.02 / 294) `mex` | **10/10** (1.01 / 503) |

**Roll-up (9 datasets):** iter_max **85/90 = 94.4%**  · early_stop **88/90 = 97.8%**

For reference, the earlier BOLFI-SA runs in `final_result/SA/` (best seed per dataset) gave 84/90
for both, and 84/90 for `early_stop` also with 95% HDIs (`results/turbolfi_95ci_metrics.csv`).

**Code version behind `result/SA/`.** Changes since the runs in `final_result/`: the SA sampler
(`mnl_simulators.py`, 2026-11-25); the utility discrepancy is no longer normalised by `J` (its
values are shifted by `log J`), the statistics of every point are stored (`train_Z`), and at the
stage switch the stage-0 points are re-weighted from these statistics instead of being simulated
again (`TuRbolfi_GPU.py`, 2026-11-26). The current code therefore does not reproduce the runs in
`final_result/`.

**Run cost of the BOLFI-SA runs** (from `time_log.txt`; i9-13900KF, 24 threads, one run at a time).
Utility evaluations = number of `x'beta` computed (one person, one alternative), in billions:
whole run / a run ending at the early stop.

| J | N | stage switch at | early stop at | BO loop up to the early stop | `train_gp`, 1500 points | whole script | utility evaluations (1e9) |
|---|---|---|---|---|---|---|---|
| 100 | 10k | 450 | 1384 | 44.0 min | 53.6 min | 56.5 min | 31.8 / 30.0 |
| 100 | 20k | 696 | 1496 | 54.9 min | 58.1 min | 61.1 min | 70.9 / 70.8 |
| 100 | 50k | 480 | 1238 | 66.8 min | 94.1 min | 97.2 min | 161.1 / 140.7 |
| 200 | 10k | 544 | 976 | 17.8 min | 42.4 min | 45.2 min | 33.2 / 25.0 |
| 200 | 20k | 470 | 1230 | 36.2 min | 55.8 min | 58.7 min | 64.1 / 55.7 |
| 200 | 50k | 486 | 1500 | 98.4 min | 105.8 min | 109.2 min | 161.7 / 161.6 |
| 500 | 10k | 424 | 880 | 16.3 min | 52.9 min | 55.7 min | 31.4 / 21.7 |
| 500 | 20k | 386 | 798 | 19.8 min | 66.2 min | 69.0 min | 61.6 / 39.7 |
| 500 | 50k | 594 | 1142 | 69.0 min | 108.8 min | 112.4 min | 169.7 / 141.7 |

The J100/N10k run overlapped with another run for its first 25 minutes, so its times are too long;
an undisturbed run of the same code gave 38.0 / 47.4 / 50.2 min
(`repro_check_J100_N10k/trainZ_fixed/`). In J200/N50k the early stop is recorded at the budget itself.

**Seeds:** every dataset uses training seed 42 (`SA_DATASET_SEEDS` in the script).

---

## 3. How to reproduce (human summary)

`run_bolfi_canonical_v2.py` reads *and* writes `result/SA/{data_id}/` directly (`RESULT_FOLDER` at
the top of the script; `--simulator_type SA` is the default). `--J --N --P` pick the dataset;
`--seed` picks the training seed (default: `SA_DATASET_SEEDS`, 42 for every dataset). `main()` calls `train_gp` → `gp_retrive(tol_quantile=0.85)` → `MCMC_sampling` for
`early_stop` and then `iter_max`, and writes `time_log.txt`.

- **Early-stop MCMC only** (~2 min/config): `python -u run_bolfi_mcmc_alone.py --J <J> --N <N>`
  loads the stored pkl from `result/` and redoes the early-stop retrieval and MCMC. It overwrites
  `MCMC_summary_early_stop.csv` and `MCMC_trace_early_stop.nc` (for J100/N10k it reproduced the
  summary byte for byte) and writes its own time record to `time_log_mcmc_only.txt`. `time_log.txt`,
  the pkl and `bolfi_*_train_X/Y` are safe. `run_bolfi_mcmc_by_tol.py` does the same for the tolerance
  quantiles 0.80, 0.85, 0.90, 0.95 and writes `MCMC_{summary,trace}_early_stop_tol=<q>` next to the
  existing files without touching them; its 0.85 summary is byte-identical to
  `MCMC_summary_early_stop.csv` (checked for J100/N10k). There is no MCMC-only script for
  `iter_max`; commenting out `train_gp` in `main()` no longer works, because `main()` uses the
  estimator it returns.
- **Full retrain** (45–112 min/config, see the run-cost table in §2): keep `train_gp`
  active. ⚠️ it **overwrites the kept pkl** in `result/`.
- `__main__` runs one `(J,N)`: the values set there, or `--J --N` on the command line. Run the nine
  datasets one after another, each in its own process (see §3a for the commands).

Determinism: `set_determinism(seed)` runs in `train_gp`, `gp_retrive`, `MCMC_sampling`. With the
same code, machine and thread count (`num_threads = 24`) a run repeats exactly: checked for
J100/N10k, where repeated runs (two `fixed`, three `auto`) gave identical training points and
identical MCMC draws. The thread count is part of the setting (§1a): another value changes the GP
fit in the last digits and, through it, the search path, so do **not** set `OMP_NUM_THREADS=1` when
reproducing `result/SA/`. Threaded SA batch eval is deterministic (per-slot RNG + per-slot carried
chain). MCMC (`DEMetropolisZ`, `random_seed=42`) reproduces exactly for a fixed GP. Reproduction on
another machine or operating system has not been tested.

---

### 3a. Reproduce `TuRBOLFI_SA_early-stop` for every dataset

Activate the environment in Section 0 and run these commands from `TUBOLFI/`. Each command runs one dataset with `P=10`, `I=C=M=0`, stops BO automatically, then refits the early-stop GP and runs MCMC. Existing results for that dataset are overwritten; use a separate working copy to retain the canonical checkpoints.

```shell
# J=100
python -u run_bolfi_canonical_v2.py --J 100 --N 10000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 100 --N 20000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 100 --N 50000 --P 10 --simulator_type SA --convergence_type auto --seed 42

# J=200
python -u run_bolfi_canonical_v2.py --J 200 --N 10000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 200 --N 20000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 200 --N 50000 --P 10 --simulator_type SA --convergence_type auto --seed 42

# J=500
python -u run_bolfi_canonical_v2.py --J 500 --N 10000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 500 --N 20000 --P 10 --simulator_type SA --convergence_type auto --seed 42
python -u run_bolfi_canonical_v2.py --J 500 --N 50000 --P 10 --simulator_type SA --convergence_type auto --seed 42
```

**Settings:** `--convergence_type auto` overrides the default `fixed`; `--J` and `--N` select the dataset. `--P 10`, `--simulator_type SA` and the explicit seeds match current defaults, including the dataset-specific SA seed table. Seeds are written explicitly for reproducibility. All commands retain `--dis_type 5+6`, `--sim_num 30`, `--batch_size 2`, `--mh_steps 30`, `--mh_steps_warm 20,10` and `--sa_mtm_m 5`. MCMC uses seed `42` for every dataset.

Results are saved under `result/SA/J{J}_P10_N{N/1000}k_I0C0M0_D5+6_SIM30/`, including `MCMC_summary_early_stop.csv`, `MCMC_trace_early_stop.nc`, `time_log.txt` and the training checkpoint. In `auto` mode the current runner skips the `iter_max` inference pass. The early-stop refit uses `tol_quantile=0.85`.

**Wall-time and space:** record the printed `Training completed in ... seconds` (also saved as `gp_training_time`) and `Peak memory usage`. These cover initial sampling and BO, after data/feature construction and before diagnostics, saving, GP retrieval and MCMC. The memory value is peak `tracemalloc` allocation in MiB, despite its `MB` label; it is not total process RAM. Measure process-tree RSS separately if total memory is required. For end-to-end time, measure the entire command, or read `time_log.txt` in the result folder: it lists the time of every step (`train_gp` with its parts, GP retrieval, MCMC, total) and the number of utility evaluations. Use the same hardware, environment and thread settings, and report the median/range across fresh-process repeats.

These commands perform new automatically stopped runs. Section 2's retained early-stop results were refitted from longer `fixed` runs, with some quantities derived from the full training history; identical posterior summaries are not guaranteed. For J100/N10k the `auto` run acquired exactly the same 1384 points as the `fixed` run and gave 8/10 instead of the 9/10 of §2. Their saved checkpoints also do not contain early-stop peak-memory measurements.

---

## 4. AI reproduction guide (step-by-step runbook)

An agent with shell access can follow this verbatim. All paths relative to
`.../codes/LFI/TUBOLFI/`. `python` = the §0 environment's interpreter (activate the venv/conda env
first, or call its `python` by full path).

### Step 0 — preconditions

1. `cd` to `TUBOLFI/`.
2. Env (§0): create a Python-3.11 venv/conda env and, on macOS/Linux,
   `python -m pip install -r requirements.txt`. Verify:
   `python -c "import torch, botorch, gpytorch, pymc, arviz; print(torch.__version__)"` → `2.9.0`.
3. Data present: `../data/data/final_2310/restaurants_J{J}_P10_N{N}_I0C0M0.csv` and `../data/data/final_2310/choices_J{J}_...csv` for
   all 9 `(J,N)` in {100,200,500}×{10000,20000,50000}.
4. Decide the target: **verify existing** `result/SA/` (fast) or **regenerate** (slow).

### Step 1 — verify the existing results (no compute)

For every `(J,N)` in the grid read
`result/SA/J{J}_P10_N{N}_I0C0M0_D5+6_SIM30/MCMC_summary_{iter_max,early_stop}.csv` and count
`covered == True` rows (95% HDI). Compare to the `cov` columns in §2. Compute the roll-ups
(`sum / 90`) and check they equal **94.4% / 97.8%** (iter_max / early_stop). Also check that
`master seed` in each `.pkl` is 42.

### Step 2 — regenerate the early-stop MCMC only (fast, ~20 min for the 9 datasets; GP surrogates unchanged)

1. Run once per dataset. `gp_retrive` restores the pkl's *training* master seed and refits the GP
   on the points up to the early stop; the MCMC chain seed is fixed (`random_seed=42` in
   `pm.sample`):
   ```
   python -u run_bolfi_mcmc_alone.py --J <J> --N <N> --simulator_type SA
   ```
2. This overwrites `MCMC_summary_early_stop.csv` / `MCMC_trace_early_stop.nc` in the `result/`
   folder and writes `time_log_mcmc_only.txt`; `time_log.txt` of the full run is left untouched.
   Re-run Step 1. On the same machine and thread count the same summary is expected (checked for
   J100/N10k: byte-identical). The `iter_max` MCMC is redone only by a full run (Step 3).

### Step 3 — full retrain from scratch (slow: about 11 h for the 9 datasets on the machine of §1a)

1. Keep `train_gp` active in `main()`.
2. Back up `result/` first (retrain overwrites the pkls and every other file of the dataset).
3. The kept runs used `num_threads = 24` (§1a); another thread count gives a different search path.
4. Run **one process per dataset**, all nine at seed 42, the default of the script:
   ```
   python -u run_bolfi_canonical_v2.py --J <J> --N <N> --simulator_type SA
   ```
5. Expect, on the same machine and thread count: the same files as in `result/SA/` apart from time
   stamps and time records. With another seed, machine or thread count the search path differs:
   expect coverage within ±1–2 betas/dataset, and now and then a run that lands on a *different*
   point of the flat cuisine ridge → materially different coverage (as in the earlier run
   `J200/N10k` of `final_result/SA/`, 6/10). That is the documented seed-fragility, not a
   reproduction failure. The runs in `result/SA/` are single runs at seed 42; no seed was selected.

### Step 4 — refresh the derived docs

After Step 2 or 3, update the `iter_max` / `early_stop` numbers, the roll-ups and the run-cost
table in §2 of this file from the new CSVs and `time_log.txt` files. `final_result/README.md`
describes the earlier runs in `final_result/` only and is not affected.

### Non-negotiables (don't change and still call it "reproduced")

`--dis_type 5+6`, `--sim_num 30`, `--batch_size 2`, `--convergence_type fixed`,
`max_iters = 150*P`, GP = Matérn-2.5 ARD + `Standardize` + noise∈[1e-6,1e-2],
`est_sigma2` repeat = 50 at the incumbent, likelihood `trust` with `sigma_trust_c=3.0` /
`gate_sharpness=10.0`, `tol_quantile=0.85` both modes, `DEMetropolisZ(scaling=5e-4)` +
`draws=5000, tune=2500, chains=4`, prior `N(0,10)`, CPU / float64, `num_threads` as in §1a,
SA knobs from §1b, the current code version (§2) and training seed 42.
