from load_data import load_secom

def clean_features(features):
    print("Original shape:", features.shape)

    # --- Step 1: drop zero-variance columns ---
    zero_var_cols = features.columns[features.nunique() == 1]
    features = features.drop(columns=zero_var_cols)
    print(f"Dropped {len(zero_var_cols)} zero-variance columns")

    # --- Step 2: drop columns with >50% missing ---
    missing_pct = features.isna().mean()
    high_missing_cols = missing_pct[missing_pct > 0.50].index
    features = features.drop(columns=high_missing_cols)
    print(f"Dropped {len(high_missing_cols)} high-missingness (>50%) columns")

    print("Final shape:", features.shape)
    return features

# only runs when you execute this file directly
if __name__ == '__main__':
    features, labels = load_secom()
    clean_features(features)