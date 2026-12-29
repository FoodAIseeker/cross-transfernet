# Food Microbial TransferNet (MicroTransNet)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

Code and trained-model release accompanying the manuscript *MicroTransNet enables
explainable few-shot transfer of microbial dynamics from culture media to foods*
(Zhou, An, Garre, Liu, Li, and Dong). Food Microbial TransferNet is abbreviated
as MicroTransNet in the code, model checkpoints, and documentation.

## Overview

Food Microbial TransferNet (MicroTransNet) is a physiology-guided semi-supervised
transfer-learning framework for predicting bacterial population dynamics in food
matrices. It uses ComBase culture-medium records as a data-rich source domain and
food matrices as a label-scarce target domain. Cardinal temperature, pH, and water
activity priors are supplied as explicit physiological inputs; the network combines
a residual mixture-of-experts backbone with a zone-residual output head. Target
adaptation uses a small labeled subset of food curves, in-fold teacher
pseudo-labeling, and explicit reliability filtering.

The repository contains the network implementation, the Step-1 culture-medium to
food transfer pipeline, the Step-2 adaptive cross-species transfer pipeline, a
record-ID data index, and `predict.py` for inference with the released model
weights. The manuscript and its supplementary material report the empirical
results, figures, interpretability, ablation, and uncertainty analyses; the
corresponding plotting and analysis assets are not part of this code release.

## Repository layout

| Path | Description |
|---|---|
| `microtransnet.py` | Core network, physiological features, loss, pseudo-label filtering, transparent guards, and Step-1 trainer |
| `preprocess_listeria.py` | Builds the Step-1 *Listeria monocytogenes* workbook from ComBase records |
| `run_step1.py` | Step-1 driver: culture-medium pretraining, food adaptation, and guard export |
| `scripts/export_fixed_085plus_repro.py` | Applies the frozen post-hoc guard protocol to Step-1 predictions |
| `preprocess_combase.py` | Builds the combined cross-species workbook for Step 2 |
| `build_species_inputs.py` | Splits the combined workbook into per-species Step-2 inputs |
| `run.py` | Shared Step-2 helpers and the progressive-chain teacher/adaptation script |
| `run_step2_adaptation.py` | Step-2 target adaptation: teacher warm start, pseudo-labeling, student refit, and evaluation |
| `adaptive_transfer_policy.py` | Maps label availability and teacher quality to a Step-2 transfer configuration |
| `run_step2.py` | Step-2 driver: resolves the policy and runs the selected species |
| `configs/step2_species_signals.json` | Pre-fit routing signals for the Step-2 target taxa |
| `data/` | Record-ID index for all modeled records and the frozen Step-1 split |
| `predict.py` | Prediction entry point for the released Step-1 and Step-2 model weights |
| `MODEL_WEIGHTS.md` | Weight archive layout, checksums, species keys, and input format |
| `example_input.csv` | Minimal example input table for `predict.py` |

## Installation

```bash
conda env create -f environment.yml
conda activate transfer-learning
```

The released protocols were run on CPU. The scripts set single-threaded BLAS
defaults to reduce run-to-run numerical variation.

## Data

Raw ComBase records are not redistributed in this repository. `data/record_ids.xlsx`
contains record identifiers and taxon assignments only: the Step-1 modeling set,
the Step-2 target taxa, and the screen-only taxa. ComBase records can be requested
from [ComBase](https://www.combase.cc) and retrieved using these identifiers.

`data/listeria_seed42_locked_split_record_ids.json` defines the frozen curve-level
Step-1 partition (culture-medium training/validation, food folds, supervised
curves, pseudo-label-only curves, and the locked food test set). See
[`data/README.md`](data/README.md) for the workbook structure, record acquisition,
and preprocessing order.

## Trained model weights and prediction

Trained weights are provided as GitHub Release assets and are not stored in the
repository history. Download the three weight archives from the
[latest release](https://github.com/FoodAIseeker/cross-transfernet/releases/latest)
and extract them into a `weights/` directory beside `predict.py`:

```bash
mkdir -p weights
unzip microtransnet_step1_weights.zip -d weights
unzip microtransnet_step2_single_weights.zip -d weights
unzip microtransnet_step2_oof_weights.zip -d weights
```

Run prediction from a CSV, TSV, or XLSX table:

```bash
# Step 1: Listeria monocytogenes food-matrix prediction
python predict.py step1 --input example_input.csv --output step1_predictions.csv

# Step 2: a single-held-out species
python predict.py step2 --species salmonella_spp --input example_input.csv --output step2_predictions.csv

# Step 2: one archived fold for a pooled out-of-fold species
python predict.py step2 --species staphylococcus_aureus --fold 0 --input example_input.csv --output step2_fold0_predictions.csv
```

The minimum input columns are `temperature`, `ph`, `aw`, `y_start`, and `t`
(hours). Optional columns, species keys, fold handling, output columns, and weight
archive checksums are documented in [`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md).

## Training from scratch

Preprocessing requires the original ComBase records selected using
`data/record_ids.xlsx`. Raw-data files are not included.

### Step 1: culture medium to food matrix

```bash
python preprocess_listeria.py --input /path/to/listeria-raw.xlsx \
  --locked-split data/listeria_seed42_locked_split_record_ids.json
python run_step1.py --seed 42
```

`run_step1.py` writes the Step-1 outputs under `results/seed42/step1/`. The
preprocessing step must retain the frozen split identifiers; `run_step1.py`
requires every record in the split file to be present in `data/listeria-data.xlsx`.
Use `--skip-export` to stop after the baseline fit.

### Step 2: adaptive cross-species transfer

Run Step 1 first so that its checkpoints are available to the Step-2 driver.

```bash
python preprocess_combase.py --input-dir /path/to/strict-standard-exports
python build_species_inputs.py --seed 42
python run_step2.py --seed 42
```

`--input-dir` expects a directory of per-organism `strict-standard-dataset.xlsx`
exports; `preprocess_combase.py --input <workbook.xlsx>` can be used instead when
all records are combined in one workbook. `build_species_inputs.py` writes per-species inputs to to
`results/seed42/step2/_species_inputs/`; `run_step2.py` writes adaptation outputs
to `results/seed42/step2_adaptive/<species>/`. To run selected taxa without
training, or to inspect the resolved configuration and commands for every species:

```bash
python run_step2.py --dry-run
python run_step2.py --seed 42 --species salmonella_spp staphylococcus_aureus
```

Each completed Step-2 run records its resolved adaptation policy in
`adaptive_policy.json` alongside the predictions. The Step-2 driver uses the
pre-fit routing signals in `configs/step2_species_signals.json` and the policy
rules in `adaptive_transfer_policy.py`.

## Scope

Included: network architecture, physiological feature construction, losses,
pseudo-label governance, transparent guards, Step-1 and Step-2 training and
evaluation code, adaptive transfer policy, routing signals, data index, prediction
code, and trained model weights.

Not included: raw ComBase records, manuscript figure and plotting scripts,
post-hoc interpretability and ablation scripts, and archived prediction tables.
Released weights support inference with `predict.py`; historical manuscript rows
may reflect archived runs with different configurations and evaluation splits, as
described in the manuscript.

## Environment notes

- The environment file targets Python 3.11 on macOS arm64. The code also runs on
  Linux CPU installations with the same core dependencies.
- Model weights were saved under Python 3.13 and may require the `pathlib._local`
  compatibility shim when loaded under Python 3.9–3.11.
- Fixed seeds control data splitting, initialization, and pseudo-label selection;
  CPU/GPU floating-point differences can affect the last decimal places.

## Citation

Please cite the accompanying manuscript and, if you use the code or trained
weights, the software repository.

```bibtex
@unpublished{zhou2026microtransnet,
  author = {Zhou, Ziwen and An, Haoxin and Garre, Alberto and Liu, Yangtai and Li, Zhuosi and Dong, Qingli},
  title  = {{MicroTransNet} enables explainable few-shot transfer of microbial dynamics from culture media to foods},
  year   = {2026},
  note   = {Manuscript}
}

@software{zhou2026microtransnetcode,
  author = {Zhou, Ziwen and An, Haoxin and Garre, Alberto and Liu, Yangtai and Li, Zhuosi and Dong, Qingli},
  title  = {{Food Microbial TransferNet (MicroTransNet)}},
  year   = {2026},
  url    = {https://github.com/FoodAIseeker/cross-transfernet}
}
```

## Contact and license

Questions about the code or protocol can be opened as a GitHub issue or sent to
zhouziwen18@gmail.com or qdong@usst.edu.cn.

MIT License. See [LICENSE](LICENSE).
