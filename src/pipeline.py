import pandas as pd

from clean_data import select_feature_columns
from load_data import load_secom


def get_processed_data():
    """Split by time before fitting feature selection and median imputation."""
    features, labels = load_secom()
    dates = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
    order = dates.sort_values(kind="stable").index
    features = features.loc[order]
    outcomes = labels.loc[order, "label"]

    train_end = int(len(features) * 0.60)
    validation_end = int(len(features) * 0.80)
    X_train = features.iloc[:train_end]
    X_val = features.iloc[train_end:validation_end]
    X_test = features.iloc[validation_end:]
    retained = select_feature_columns(X_train)
    medians = X_train.loc[:, retained].median()

    def transform(partition):
        return partition.loc[:, retained].fillna(medians)

    splits = [
        (transform(X_train), outcomes.iloc[:train_end]),
        (transform(X_val), outcomes.iloc[train_end:validation_end]),
        (transform(X_test), outcomes.iloc[validation_end:]),
    ]
    print(f"Sensor features: {features.shape[1]} → {len(retained)}")
    for name, (X, y) in zip(("Train", "Validation", "Test"), splits):
        print(f"{name}: {len(X)} runs, {y.eq(1).sum()} failures")
    return splits
