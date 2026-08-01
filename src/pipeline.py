import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import load_secom
from clean_data import clean_features

def get_processed_data():
    features, labels = load_secom()
    features = clean_features(features)

    X = features
    y = labels['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_processed_data()
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Missing values remaining:", X_train.isna().sum().sum() + X_test.isna().sum().sum())