# Data index

`record_ids.xlsx` indexes the ComBase records used in MicroTransNet.
It contains **record identifiers only**: no measured values, no experimental
conditions, no labels, no curve structure. Raw records stay with ComBase and are
retrieved by the reader using these identifiers.

## Workbook structure

| Sheet | Content |
|---|---|
| `00_README` | What the workbook is, what it excludes, and where to download the records |
| `01_Step1_Listeria` | 4,772 record IDs of the Step-1 modeling set, covering culture-medium training and validation, food folds and the locked food test set |
| `02_Taxon_manifest` | One row per taxon: organism, worksheet name, number of record IDs, and whether it entered Step 1, Step 2, or only the screening pool |
| one sheet per taxon | 36 curated taxa, 17,875 unique record IDs in total, single `record_id` column |

The 16 Step-2 targets are marked `Step 2` in the manifest. Nineteen further
taxa appear in the workbook because they formed the screening pool; they are
listed for transparency, not because they were modeled.

## How to obtain the records

1. Request ComBase access at https://www.combase.cc.
2. Pull the records listed in the relevant sheet, keeping `Record_ID` as the
   key, and export them as a workbook.
3. Step 1: run `python preprocess_listeria.py --input <raw_listeria_workbook>
   --locked-split data/listeria_seed42_locked_split_record_ids.json`
   (the default input path is `data/raw-data/listeria-raw.xlsx`).
   Step 2: run `python preprocess_combase.py --input-dir <strict_dataset_dir>`
   followed by `python build_species_inputs.py`.

## Partitions

`listeria_seed42_locked_split_record_ids.json` fixes the curve-level partition of
the Step-1 dataset (`cm_train`, `cm_val`, `food_train`, `food_test`,
`food_labeled_for_supervision`, `food_pseudo_only`, and the five folds). It is
passed to the trainer as `--reuse-split-record-ids`, so a reader who downloads
ComBase records and preprocesses them can sit on exactly the same partition.
The four disjoint partitions below cover all 4,772 records in `01_Step1_Listeria`.

| Frozen Step-1 partition | Curves | Observations before metric filtering |
|---|---:|---:|
| Culture-medium training | 2,673 | 27,221 |
| Culture-medium validation | 472 | 4,806 |
| Food non-test pool | 1,297 | 12,774 |
| Locked food test | 330 | 3,338 |
| Total | 4,772 | 48,139 |

Of the 1,297 non-test food curves, 266 retain observed labels and 1,031 are
eligible for pseudo-labeling. The locked food-test metrics use 2,887 observations
after excluding 451 known initial-concentration rows.

## Reproducing Table 1 exactly

The archived Step-1 workbook excluded 61 legacy food record IDs from the
4,833-curve raw export. The `--locked-split` preprocessing option selects the
archived record roster, retains time replicates and orders observations by
record ID and point index as in the archived workbook. The resulting workbook
should have 48,139 observations from 4,772 curves. The trainer requires every
frozen ID to be present after preprocessing. Changes in the source export can
affect the fitted model and reported metrics.
