def select_feature_columns(training_features):
    """Fit the missingness and variance screen using training rows only."""
    enough_values = training_features.isna().mean() <= 0.50
    nonconstant = training_features.nunique() > 1
    return training_features.columns[enough_values & nonconstant]
