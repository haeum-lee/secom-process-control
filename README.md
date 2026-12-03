# SECOM semiconductor fault detection

Can sensor data flag failed manufacturing runs early enough to justify a review? This project evaluates a class-weighted random forest on 1,567 timestamped runs from the UCI SECOM dataset. It selects a cutoff on validation data and measures the resulting missed failures and false alarms on a later test set.

## Results on the later test set

| Cutoff | Failures caught | False alarms | Failure recall | Failure precision |
| --- | ---: | ---: | ---: | ---: |
| Default 0.500 | 0 / 17 | 0 | 0.0% | 0.0%¹ |
| Validation-selected 0.120 | 12 / 17 | 155 | 70.6% | 7.2% |

¹ No alerts were issued, so precision is reported as zero by convention. Test average precision was **0.072**, compared with a failure prevalence of **0.054**. The lower cutoff catches more failures and sends 167 of 314 runs to review. That alert burden makes the model a useful baseline for studying the trade-off. It would need stronger discrimination before routine screening.

![Validation precision and recall by cutoff, alongside the test precision–recall curve](pr_curve_baseline_classweighted.png)

## Evaluation

- **Data.** The input has 590 anonymized sensor columns and 1,567 runs, with 104 failures. The feature and label files are aligned by row. [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom)
- **Time split.** The earliest 940 runs train the model, the next 313 select the cutoff, and the latest 314 evaluate it. There were 76, 11, and 17 failures in those partitions.
- **Preprocessing.** Training rows alone determine which features are constant or more than 50% missing and supply each imputation median. The same transform is applied to validation and test, with 444 features retained.
- **Operating point.** A class-weighted random forest produces failure scores. The cutoff maximizes F2 on validation, weighting recall more heavily than precision. The test results use that fixed cutoff.

## Reproduce

Install Python 3.12 and run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the UCI archive and extract `secom.data` and `secom_labels.data` into `data/`. Then run:

```bash
python src/train_baseline.py
```

The script prints the split sizes, validation cutoff, test average precision, and the confusion counts for each cutoff. It also regenerates the figure above. The earlier exploratory evaluation is recorded in [NOTES.md](NOTES.md).
