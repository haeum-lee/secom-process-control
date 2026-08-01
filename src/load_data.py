# src/load_data.py
import pandas as pd

def load_secom():
    features = pd.read_csv('../data/secom.data', sep=r'\s+', header=None)
    labels = pd.read_csv('../data/secom_labels.data', sep=r'\s+', header=None, names=['label', 'timestamp'])
    return features, labels

if __name__ == '__main__':
    features, labels = load_secom()
    print(features.shape)
    print(labels.shape)