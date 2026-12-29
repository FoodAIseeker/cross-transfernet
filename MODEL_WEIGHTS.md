# Food Microbial TransferNet (MicroTransNet) model weights

Trained model weights for the manuscript are distributed as GitHub Release assets
because the complete paper ensembles total about 2.36 GB. They are not committed
to git history.

## Release assets

| Asset | Contents | Approx. size |
|---|---|---:|
| `microtransnet_step1_weights.zip` | Step-1 `listeria_monocytogenes` 5-fold snapshot ensembles (15 snapshot states) and the culture-medium source model | 217 MB |
| `microtransnet_step2_single_weights.zip` | Step-2 restart ensembles for the 10 single-held-out target groups (58 model files) | 786 MB |
| `microtransnet_step2_oof_weights.zip` | Step-2 fold-specific restart ensembles for the four pooled five-fold OOF groups (100 model files) | 1,355 MB |

Archive SHA-256 checksums:

```text
962063410d4730cdefddb7fe4ed7b17cdec9fe67266153c456a0d9b7aec4fc81  microtransnet_step1_weights.zip
b08ed1c8c5a07ff6e963a5131b9d2b5f7abe182f61e198da53b56d28fd515f73  microtransnet_step2_single_weights.zip
272b6cebc45560d0fcb3d418fecb1cdad38db62511eea4e98889f71060a0a5c0  microtransnet_step2_oof_weights.zip
```

Extract all three archives into one `weights/` directory beside `predict.py`:

```bash
mkdir -p weights
unzip microtransnet_step1_weights.zip -d weights
unzip microtransnet_step2_single_weights.zip -d weights
unzip microtransnet_step2_oof_weights.zip -d weights
```

The resulting layout is:

```text
weights/
├── step1/
│   ├── bundle.pt
│   ├── microtransnet_fold_1.pt ... microtransnet_fold_5.pt
│   └── microtransnet_source.pt
└── step2/
    ├── <single-split species>/bundle.pt + models/*.pt
    └── <pooled-OOF species>/fold_0 ... fold_4/{bundle.pt, models/*.pt}
```

All checkpoint configs were sanitized; no raw ComBase data, local paths or
restricted records are included. Each package contains model parameters only
plus the scaler/category maps required for inference. `SHA256SUMS.txt` is
provided with the release assets for file-level checking; the archive hashes are
listed above.

## Step 1

The Step-1 predictor loads the five fold checkpoints and averages all 15
snapshot states (`snapshot_ensemble.states`), matching the archived base
predictions. The frozen transparent guard export used for the Table 1 headline
metrics remains in `scripts/export_fixed_085plus_repro.py`.

```bash
python predict.py step1 --input example_input.csv --output step1_predictions.csv
```

## Step 2

The 14 reported groups and their released ensembles:

| Species key | Evaluation protocol | Model files |
|---|---|---:|
| `shigellae_s_flexneri_and_relatives` | single held-out | 5 |
| `lactic_acid_bacteria` | single held-out | 5 |
| `aeromonas_hydrophila` | single held-out | 5 |
| `yersinia_enterocolitica` | single held-out | 5 |
| `salmonella_spp` | single held-out | 6 |
| `enterobacteriaceae` | single held-out | 5 |
| `escherichia_coli` | single held-out | 6 |
| `pseudomonads` | single held-out | 6 |
| `clostridium_botulinum_non_prot` | single held-out | 5 |
| `bacillus_cereus` | single held-out | 10 |
| `staphylococcus_aureus` | pooled five-fold OOF | 25 (5 folds × 5 restarts) |
| `brochothrix_thermosphacta` | pooled five-fold OOF | 25 |
| `clostridium_perfringens` | pooled five-fold OOF | 25 |
| `campylobacteraceae` | pooled five-fold OOF | 25 |

```bash
# single-held-out species
python predict.py step2 --species salmonella_spp --input example_input.csv --output salmonella_predictions.csv

# pooled-OOF species: default averages all five fold ensembles for new samples
python predict.py step2 --species staphylococcus_aureus --input example_input.csv --output staph_predictions.csv

# reproduce the archived held-out predictions of one fold
python predict.py step2 --species staphylococcus_aureus --fold 0 --input example_input.csv --output staph_fold0_predictions.csv
```

The single held-out ensembles reproduce archived predictions exactly; the
pooled-OOF package contains each fold's own ensemble, so use `--fold 0`–`4` to
reproduce one archived fold. Without `--fold`, predictions for new samples are
averaged across all five folds.

## Input table

`predict.py` accepts CSV, TSV or XLSX. The minimum required columns are:

```text
temperature, ph, aw, y_start, t
```

Optional columns are `record_id`, `food_category`, `food_name`, `point_idx`,
`y`, `is_growth` and the ComBase composition/processing columns listed in
`BASE_NUMERIC_COLS` of `microtransnet.py`. Missing composition or
processing columns default to zero; missing `food_category`/`food_name` values
map to the saved `<UNK>` category. For a time series, reuse one `record_id`
across rows and include increasing `t` values in hours.

Output columns are the input columns plus:

- `pred`: ensemble predicted log CFU/g at time `t`
- `delta`: `pred - y_start`
- `p_growth`: ensemble growth-class probability
