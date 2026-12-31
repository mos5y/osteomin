# OsteoMin

OsteoMin is a 2D lattice-based simulator for osteogenic culture dynamics. It couples an on-lattice agent-based model (ABM) of cell behavior with field-level accumulation of ALP, collagen, and hydroxyapatite-like mineral output.

The repository is designed for three complementary tasks:

- running osteogenic simulations (`main.py`)
- analyzing endpoint assay datasets (`endpointaad/`)
- fitting model parameters and dose-response terms (`parameterfit/`)

## Scientific scope

OsteoMin represents osteogenic progression at hourly resolution on a fixed lattice.

- Cell dynamics: pre-osteoblast seeding, motility, proliferation, commitment to osteoblast state, and apoptosis.
- Matrix dynamics: ALP and collagen deposition plus mineral accumulation through the HA model.
- Environmental control: osteogenic induction timing, media refresh interval, ascorbic acid (AA) decay, and endpoint-specific Dex/MK-4 modulation.

The model is intended for comparative in silico experiments under controlled protocol-like conditions rather than direct patient-level prediction.

## Replaceable material-property interface

`src/material.py` defines the boundary between experimental GelMA conditions and
the material-property model. A property model receives `GelMACondition` and
returns `MaterialProperties`, such as effective modulus in kPa.
`src/cell_response.py` independently defines the boundary between those
properties and cell behavior. A cell-response model receives
`MaterialProperties` and returns a response such as the commitment rate
multiplier. `OsteoModel` applies that response to the ABM before construction
and records both models in `run.json`.

The bundled `GelMAPropertyModel` and `StiffnessCellResponseModel` are transparent
baselines for integration testing, not validated literature fits. Replace either
model through its protocol without changing the other model or the ABM.

For the first real-data model, prepare a curated CSV following
`data/README.md`, then select one compatible measurement family:

```bash
python main.py \
  --material-dataset data/processed/gelma_properties.csv \
  --material-measurement-method indentation \
  --material-property-type Youngs_modulus \
  --material-measurement-state hydrated \
  --gelma-concentration 10 \
  --gelma-dom 50 \
  --gelma-exposure-time 60
```

`DataBackedGelMAPropertyModel` defaults to `dataset_mode="all"`, which uses
every row with valid regression inputs regardless of source, measurement
method, measurement state, or `property_type`. Use `--dataset-mode filtered`
to apply the selected measurement method, property type, and state.
`youngs_modulus_kpa` is the manually prepared training target, while
`property_value` is retained as source metadata. The fitted model stores the
training-row count and source identifiers in its metadata. The data-backed
model uses nonlinear power-law regression over normalized GelMA concentration
and degree of methacrylation:

`E[kPa] = a * (concentration / 10)^p * (DoM / 50)^q`

## ExperimentEvaluator

`src/experiment_evaluator.py` provides the optimizer-facing bridge. Its default
models are `Nichol2010GelMAPropertyModel` and
`HillStiffnessCellResponseModel`, and it runs one GelMA condition through the
material model, cell-response model, and OsteoMin.
`evaluate` is available for a single seed, while `evaluate_many` is the default
for optimization and aggregates final metrics across five independent seeds.
The default objective is mean final `ha_total` and is suitable for Optuna
maximization:

```python
import optuna

from src.experiment_evaluator import ExperimentEvaluator

evaluator = ExperimentEvaluator(
    total_hours=672,
    initial_cells=72,
    evaluation_seeds=(101, 102, 103, 104, 105),
    validation_seeds=(201, 202, 203, 204, 205),
)
study = optuna.create_study(direction="maximize")
study.optimize(evaluator.objective, n_trials=20)

best_condition = evaluator.condition_from_trial(study.best_trial)
validation = evaluator.validate(best_condition)
print(validation.mean_metrics, validation.std_metrics)
```

For a persistent, production-style study, use `optuna_optimize.py`. It stores
the study in SQLite when `--storage` is supplied, evaluates each trial across
independent seeds, records trial metadata, and validates the best condition
with held-out seeds:

```bash
python optuna_optimize.py \
  --storage sqlite:///osteomin_optuna.db \
  --study-name gelma-search \
  --n-trials 50 \
  --evaluation-runs 5 \
  --validation-runs 5 \
  --output-root optimizer_runs/gelma-search
```

The best parameters and held-out validation metrics are written to
`optimizer_runs/gelma-search/optuna_summary.json`. Re-run an interrupted study
with the same `--storage` and `--study-name`, adding `--load-if-exists`.

Analyze a completed study with the same search bounds used during optimization:

```bash
python optuna_analyze.py \
  --storage sqlite:///osteomin_optuna.db \
  --study-name gelma-search \
  --output-root optimizer_analysis/gelma-search
```

The analysis report contains `trials.csv`, trial-history and parameter-trend
plots, a GelMA condition landscape, Optuna parameter importance, and local
sensitivity around the best condition. Local sensitivity reruns each active
parameter at -10%, baseline, and +10% using held-out seeds. To analyze UV
sensitivity, use non-identical UV bounds in both the optimization and analysis
commands, for example `--exposure-low 30 --exposure-high 120`.

The Nichol2010 model is calibrated for 5--15% GelMA and 53.8--81.4% DoM. It
uses the Nichol reference exposure conditions (60 s, 6.9 mW/cm2, 0.5% w/v)
and emits warnings when those conditions differ. Use the explicit `baseline`
or `dataset` model when those assumptions are not appropriate. The Hill model
parameters are configurable through `HillStiffnessCellResponseModel`.

Each seed run is written below `optimizer_runs/`, and each trial also receives
an `aggregate.json` containing the seeds, mean, standard deviation, and
per-seed metrics. The selected condition should be passed to `validate` with
held-out seeds before reporting final results. Material and cell-response model
metadata remain in each generated `run.json`.

## Parameter sensitivity analysis

`sensitivity_analysis.py` reuses `ExperimentEvaluator` and the fitted
data-backed material model. It does not introduce a separate simulator. The
condition set is the top ten trials (by mean `ha_total`) from `--source-runs`,
plus the 3 x 3 grid of concentrations 5/10/15% and DoM 53.8/67.6/81.4%.
The fixed protocol is 60 s, 6.9 mW/cm2, 365 nm, and 0.5% w/v photoinitiator;
the evaluation seeds are 12345--12349 and validation seeds are 13345--13349.

Cell-response sensitivity (five Hill cases):

```powershell
python sensitivity_analysis.py --mode cell-response `
  --source-runs optimizer_runs/gelma-search-all-20261231 `
  --material-dataset data/processed/gelma_properties.csv `
  --dataset-mode all `
  --output-root sensitivity_runs/cell-response-20261231
```

Material row-selection sensitivity can be generated without rerunning the ABM:

```powershell
python sensitivity_analysis.py --mode material-mode `
  --source-runs optimizer_runs/gelma-search-all-20261231 `
  --material-dataset data/processed/gelma_properties.csv `
  --output-root sensitivity_runs/material-mode-20261231
```

Both modes write `sensitivity_summary.json` and `sensitivity_table.csv`.
The JSON records the source folder, dataset mode, seeds, fixed FieldConfig
values (including AA defaults), model parameters, and generated 50-trial
optimizer commands for `all` and `filtered` material modes. The CSV ranks
conditions within each case. Material-mode simulation-only columns are blank
because that mode compares fitted material rows; run the recorded commands
with `optuna_optimize.py` for the corresponding optimizer summaries. Existing
optimizer summaries can then be included in the JSON with
`--optimizer-all-root <folder> --optimizer-filtered-root <folder>`. The Hill
normalization is explicitly recorded as `normalization_preserved` and
`normalization_check_phi_at_10_kpa` in cell-response output.

The CLI enables this coupling when all three material inputs are supplied:

```bash
python main.py --gelma-concentration 10 --gelma-dom 50 --gelma-exposure-time 60
```

## Repository layout

```text
.
├── main.py
├── src/
├── endpointaad/
├── parameterfit/
├── sanity/
├── result_report.md
└── README.md
```

### Folder guide

- `src/`: core simulation code (ABM engine, field manager, configuration, visualization, I/O).
- `endpointaad/`: endpoint analysis pipelines (ALP, collagen, ARS, DAPI, overlays).
- `parameterfit/`: parameter estimation scripts, fitted outputs, and metadata.
- `sanity/`: sanity/regression scenarios for model-change checks.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Default osteogenic run (from `main.py`)

The true defaults are already configured in `main.py`, so the default run is simply:

```bash
python main.py
```

For reproducibility, the expanded equivalent defaults are:

```bash
python main.py \
  --out main_out \
  --seed 12345 \
  --hours 672 \
  --cells 72 \
  --seed-mode random \
  --w 33 \
  --h 33 \
  --boundary-mode periodic \
  --update-order random \
  --media-interval 48 \
  --dex-conc 0.0 \
  --mk4-conc 0.0 \
  --alp-rb 0.0949 \
  --alp-ro 0.810 \
  --alp-p0 0.8 \
  --alp-dex-ref 2.51535 \
  --collagen-dex-ref 1.05263 \
  --ars-dex-ref 2.85714 \
  --alp-mk4-ref 0.78289 \
  --collagen-mk4-ref 0.347951 \
  --ars-mk4-ref 0.669239 \
  --collagen-rb 0.00336 \
  --collagen-ro 0.0130 \
  --aa0 50.0 \
  --aa-half-life 8.0 \
  --collagen-aa-km 5.0 \
  --ha-model ha \
  --ha-ro 0.102 \
  --ha-h0 2.34 \
  --ha-tau 384 \
  --ha-hill-n 2 \
  --ha-collagen-maturation-tau 48 \
  --ha-collagen-km 1.0 \
  --random-move \
  --move-prob 0.27 \
  --max-moves 1 \
  --proliferation \
  --ob-div-prob 0.0 \
  --min-div-hours 38 \
  --max-div-hours 52 \
  --osteogenic-commitment \
  --osteo-induction-hours 72 \
  --commit-delay 48 \
  --commit-k 0.0125 \
  --apoptosis \
  --apoptosis-prob 0.0010 \
  --apoptosis-osteo 0.0 \
  --secretion \
  --spatial-every 24 \
  --xlsx \
  --uniqueID \
  --snapshots \
  --no-hourly-exports \
  --alp-snapshots \
  --runtime \
  --runtime-every 1 \
  --alp-plot-hours 240 \
  --collagen-plot-hours 336 \
  --mineral-plot-hours 672
```

## Run outputs

A run writes to `--out` (default `main_out/`). Core artifacts include:

- `run.json`: complete runtime metadata and parameter configuration.
- `timeseries.xlsx`: daily simulation summary metrics.
- `cell_history.xlsx`: per-cell history export (when unique-ID tracking is enabled).
- figure panel (`*.png` + `figures_pdf/*.pdf`): counts, events, motility, field totals, modulation summary.
- spatial assets: daily `.npy` grids, collagen/HA overlays, and ALP snapshots (depending on export flags).

## Quick validation

To verify that major model pathways remain stable after changes:

```bash
python3 sanity/sanity_check1.py
```

## Parameter fitting and endpoint analysis

- `parameterfit/` contains scripts and fitted outputs for rate calibration and Dex/MK-4 endpoint modifiers.
- `endpointaad/` contains endpoint-focused pipelines for ALP, collagen, ARS, DAPI, and overlay analyses.

These modules are separate from runtime simulation execution and support model calibration and experimental comparison workflows.

# Preprint:
https://www.biorxiv.org/content/10.64898/2026.04.23.720356v1


# Experimental Data:
https://doi.org/10.18710/FWDTNY
