# Encoding text columns as numbers.
#
# Features: one-hot encoding (one 0/1 column per category). Rare categories
# are grouped into a single "infrequent" column, and categories that only
# appear in new data are ignored, so a model trained on one file can predict
# on another.
#
# Target: label encoding (each class becomes 0, 1, 2, ...), decoded back to
# the original labels for display.
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OneHotEncoder

MAX_CATEGORIES = 20  # per column; the rest share an "infrequent" column


def as_text(X):
    # one type per column (a column can mix numbers and text); missing values
    # become the category "nan"
    return np.asarray(X, dtype=object).astype(str)


def category_pipeline(max_categories=MAX_CATEGORIES):
    return Pipeline(
        [
            ("text", FunctionTransformer(as_text, feature_names_out="one-to-one")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=max_categories,
                    min_frequency=5,
                    sparse_output=False,
                ),
            ),
        ]
    )


class LabelCodec:
    """Class labels <-> 0..n-1 codes, keeping the original label values."""

    def __init__(self, y):
        self._encoder = LabelEncoder().fit(pd.Series(y).astype(str))
        # the original values (not their text form), in code order
        first = pd.Series(y).groupby(pd.Series(y).astype(str)).first()
        self.classes = [first[name] for name in self._encoder.classes_]

    def encode(self, y):
        return self._encoder.transform(pd.Series(y).astype(str))

    def decode(self, codes):
        return np.asarray(self.classes, dtype=object)[np.asarray(codes, dtype=int)]
