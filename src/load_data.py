from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_secom(data_dir=DATA_DIR):
    """Load the row-aligned sensor and outcome files from UCI SECOM."""
    data_dir = Path(data_dir)
    features = pd.read_csv(data_dir / "secom.data", sep=r"\s+", header=None)
    labels = pd.read_csv(
        data_dir / "secom_labels.data",
        sep=r"\s+",
        header=None,
        names=["label", "timestamp"],
    )
    if len(features) != len(labels):
        raise ValueError("SECOM sensor and label files must have the same number of rows.")
    return features, labels
