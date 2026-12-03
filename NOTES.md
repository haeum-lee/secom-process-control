# Experiment notes

## Chronological evaluation

Sensor distributions and failure prevalence can change over time. The current evaluation trains on earlier runs, selects the operating point on subsequent validation runs, and evaluates it on the latest runs. Missingness and constant-column filtering are learned on the training subset. Median imputation uses the training medians for all three partitions.

The project uses F2 to favor catching failures. It does not estimate the actual costs of false alerts or missed failures. The validation-selected cutoff would send about 53% of test runs to review, which is the main practical limitation of this baseline.

## Exploratory random-split evaluation

The initial random 80/20 split reduced 590 columns to 446, produced average precision of 0.183, and yielded 47.6% failure recall at 25.6% precision at a cutoff of 0.215 with scikit-learn 1.9.1. The earlier script filtered columns before splitting and selected the cutoff from the same split it reported. Those numbers describe that exploratory run. The current README reports the chronological evaluation with a separate validation set.
