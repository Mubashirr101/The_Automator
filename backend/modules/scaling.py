# Scaling numeric features: standardisation (mean 0, standard deviation 1) or
# normalisation (into 0..1). Missing values are filled with the column median
# first, and a 0/1 "was missing" column is added for columns that had gaps, so
# a model can still learn from the fact that a value was missing.
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
}


def numeric_pipeline(method="standard"):
    """Fill gaps, then scale. method: "standard", "minmax" or None (no scaling).

    Distance- and gradient-based models (logistic/linear regression, k-nearest
    neighbours) need scaled inputs; tree models don't care, so they skip it.
    """
    scaler = SCALERS[method]() if method else FunctionTransformer(feature_names_out="one-to-one")
    return Pipeline(
        [
            ("fill", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", scaler),
        ]
    )
