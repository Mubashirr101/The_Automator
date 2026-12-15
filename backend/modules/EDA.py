from itertools import combinations

import numpy as np
import pandas as pd


# above this many (row pairs x columns), kendall_matrix uses pandas instead
KENDALL_MAX_CELLS = 30_000_000


def kendall_matrix(num):
    """Kendall's tau-b for every pair of columns, like num.corr("kendall").

    pandas runs one scipy call per column pair, which takes seconds for
    wide data. Without missing values all pairs can be done at once: tau-b
    is the normalised dot product of the columns' sign(x_i - x_j) vectors
    over all row pairs i < j, so one matrix product gives every pair.
    """
    n, p = num.shape
    row_pairs = n * (n - 1) // 2
    if num.isna().any().any() or row_pairs * p > KENDALL_MAX_CELLS or n < 2:
        return num.corr(method="kendall")
    values = num.to_numpy(dtype=float)
    i, j = np.triu_indices(n, k=1)
    signs = np.sign(values[i] - values[j]).astype(np.float32)  # row pairs x columns
    concordance = signs.T @ signs  # (pairs not tied in x) on the diagonal
    norm = np.sqrt(np.outer(np.diag(concordance), np.diag(concordance)))
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(norm > 0, concordance / norm, np.nan)
    np.fill_diagonal(tau, 1.0)
    return pd.DataFrame(tau, index=num.columns, columns=num.columns)


class descriptive_stats:
    """Descriptive statistics for a DataFrame.

    Every method returns DataFrames with real (numeric where possible) values:
    one row per dataset column and one column per metric, except
    freq_analysis (one row per column/value) and relationships_mvar
    (one row per column pair, plus crosstabs).
    """

    # |excess kurtosis| below this counts as normal-tailed (mesokurtic)
    KURTOSIS_TOLERANCE = 0.5
    # crosstabs are only built for categorical columns with at most this many categories
    CROSSTAB_MAX_CATEGORIES = 20

    QUANTILE_COLUMNS = ["Q1 (25%)", "Q2 (50%)", "Q3 (75%)"]
    DECILE_COLUMNS = [f"D{i} ({i}0%)" for i in range(1, 10)]

    def __init__(self):
        pass

    def central_tendency(self, df):
        # Measures of Central Tendency (per column): MEAN,MEDIAN,MODE
        means, medians, modes = {}, {}, {}
        # 10% -> high cardinality threshold for mode
        mode_threshold = 0.1 * len(df)
        for col in df.columns:
            # mean and median (NaN for non-numeric columns)
            if pd.api.types.is_numeric_dtype(df[col]):
                means[col] = df[col].mean()
                medians[col] = df[col].median()
            else:
                means[col] = float("nan")
                medians[col] = float("nan")

            # mode
            if df[col].nunique() > mode_threshold:
                modes[col] = "No Mode - High Cardinality"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                modes[col] = f"Earliest: {df[col].min()}, Latest: {df[col].max()}"
            else:
                modes[col] = ", ".join(map(str, df[col].mode().tolist()))

        result = pd.DataFrame(
            {
                "Mean": pd.Series(means, dtype="float64"),
                "Median": pd.Series(medians, dtype="float64"),
                "Mode": pd.Series(modes, dtype="object"),
            }
        )
        result.index.name = "Column"
        return result

    def variability(self, df):
        # Measures of Variablility (Dispersion): Range,Variance,SD,IQR,MAD,CV
        num = df.select_dtypes(include="number")
        mean = num.mean()
        std = num.std()
        result = pd.DataFrame(
            {
                "Range": num.max() - num.min(),
                "Variance": num.var(),
                "Standard Deviation": std,
                "Inter Quartile Range": num.quantile(0.75) - num.quantile(0.25),
                "Mean Absolute Deviation": (num - mean).abs().mean(),
                # undefined when the mean is 0
                "Coefficient of Variation": std / mean.where(mean != 0),
            },
            index=num.columns,
        )
        result.index.name = "Column"
        return result

    def distribution(self, df):
        # Measures of Distribution: Skewness, Kurtosis, their labels,
        # Quantiles (Q1-Q3) and Deciles (D1-D9)
        num = df.select_dtypes(include="number")
        skew = num.skew()
        kurt = num.kurtosis()
        # pandas reports 0 for a constant column, but the shape is undefined
        constant = num.nunique() <= 1
        skew[constant] = float("nan")
        kurt[constant] = float("nan")

        quantiles = num.quantile([0.25, 0.5, 0.75]).T
        quantiles.columns = self.QUANTILE_COLUMNS
        deciles = num.quantile([i / 10 for i in range(1, 10)]).T
        deciles.columns = self.DECILE_COLUMNS

        result = pd.concat(
            [
                pd.DataFrame(
                    {
                        "Skewness": skew,
                        "Kurtosis": kurt,
                        "Positive/Negative Skewness": skew.map(self._skew_label),
                        "Heavy/Light Tail": kurt.map(self._tail_label),
                    },
                    index=num.columns,
                ),
                quantiles,
                deciles,
            ],
            axis=1,
        )
        result.index.name = "Column"
        return result

    @staticmethod
    def _skew_label(skew):
        if pd.isna(skew):
            # constant column or too few values
            return "Undefined"
        if skew > 0:
            return "Positive"
        if skew < 0:
            return "Negative"
        return "Zero"

    def _tail_label(self, kurt):
        # pandas' kurtosis() is *excess* kurtosis (Fisher): a normal distribution
        # scores 0, not 3. Values within the tolerance count as normal-tailed.
        if pd.isna(kurt):
            return "Undefined"
        if kurt > self.KURTOSIS_TOLERANCE:
            return "Heavy Tailed (Leptokurtic)"
        if kurt < -self.KURTOSIS_TOLERANCE:
            return "Light Tailed (Platykurtic)"
        return "Normal Tailed (Mesokurtic)"

    def shapeNspread(self, df):
        # Measures of shape & spread: Min/Max,5-numsum(min,q1,median,q3,max)
        result = df.describe().T
        result.index.name = "Column"
        return result

    def relationships_mvar(self, df):
        """Measures of Relationship: Corr Coeff, CoV, CrossTab.

        Returns {"pairs": DataFrame, "crosstabs": {(col1, col2): DataFrame}}.
        "pairs" has one row per pair of numeric columns, with the Pearson,
        Spearman and Kendall correlation coefficients and the covariance.
        Crosstabs are only built for low-cardinality categorical columns.
        """
        pair_columns = ["Column 1", "Column 2", "Pearson", "Spearman", "Kendall", "Covariance"]

        # Compute each matrix once instead of once per column pair
        num = df.select_dtypes(include="number")
        if num.shape[1] >= 2:
            pearson = num.corr(method="pearson")
            spearman = num.corr(method="spearman")
            kendall = kendall_matrix(num)
            cov = num.cov()
            # each unordered pair once: (a, b) but not also (b, a)
            i, j = np.triu_indices(num.shape[1], k=1)
            names = np.asarray(num.columns, dtype=object)
            pairs = pd.DataFrame(
                {
                    "Column 1": names[i],
                    "Column 2": names[j],
                    "Pearson": pearson.to_numpy()[i, j],
                    "Spearman": spearman.to_numpy()[i, j],
                    "Kendall": kendall.to_numpy()[i, j],
                    "Covariance": cov.to_numpy()[i, j],
                }
            )
        else:
            pairs = pd.DataFrame(columns=pair_columns)

        # Crosstabs of continuous columns are as big as rows x rows, so only
        # categorical columns with a small number of categories are used
        cat_cols = [
            col
            for col in df.select_dtypes(exclude="number").columns
            if 1 < df[col].nunique() <= self.CROSSTAB_MAX_CATEGORIES
        ]
        crosstabs = {
            (col1, col2): pd.crosstab(df[col1], df[col2])
            for col1, col2 in combinations(cat_cols, 2)
        }
        return {"pairs": pairs, "crosstabs": crosstabs}

    def freq_analysis(self, df):
        """Frequency Analysis: Counts, Proportions/percentages, Cumulative Frequency.

        One row per (column, value). Numeric columns are ordered by value,
        others by count (most frequent first). Missing values are not counted.
        """
        columns = ["Column", "Value", "Count", "Proportion (%)", "Cumulative Count"]
        frames = []
        for col in df.columns:
            counts = df[col].value_counts()
            if pd.api.types.is_numeric_dtype(df[col]):
                counts = counts.sort_index()
            frames.append(
                pd.DataFrame(
                    {
                        "Column": col,
                        # values of different columns have different types,
                        # so they are shown as text
                        "Value": counts.index.astype(str),
                        "Count": counts.to_numpy(),
                        "Proportion (%)": (counts / counts.sum() * 100).to_numpy(),
                        "Cumulative Count": counts.cumsum().to_numpy(),
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=columns)
        return pd.concat(frames, ignore_index=True)

    def dimensions(self, df):
        return pd.DataFrame({"Rows": [df.shape[0]], "Columns": [df.shape[1]]})

    def dataset_desc(self, df):
        # Datatypes, Missing Values, Unique Values & Duplicate Values per column
        # (see dimensions() for the dataset's size)
        result = pd.DataFrame(
            {
                "Datatype": df.dtypes.astype(str),
                "Missing Values": df.isna().sum(),
                "Unique Values": df.nunique(),
                "Duplicate Values": df.apply(lambda col: col.duplicated().sum()),
            },
            index=df.columns,
        )
        result.index.name = "Column"
        return result


def summarize(df, output_format="html"):
    if output_format == "html":
        return df.describe().to_html(classes="table table-striped")
    elif output_format == "text":
        return df.describe()


def quick_fill(df, columns):
    """Fill missing values with each column's median (numbers, dates) or
    most common value (text, booleans, categories). Instant, but ignores
    the relationships between columns that the smart fill learns."""
    out = df.copy()
    for col in columns:
        known = out[col].dropna()
        if known.empty:
            continue  # nothing to fill from
        if pd.api.types.is_bool_dtype(known) or not (
            pd.api.types.is_numeric_dtype(known) or pd.api.types.is_datetime64_any_dtype(known)
        ):
            value = known.mode().iloc[0]
        else:
            value = known.median()
            if pd.api.types.is_numeric_dtype(known) and np.all(np.mod(known, 1) == 0):
                value = round(value)  # whole-number columns stay whole numbers
        out[col] = out[col].mask(out[col].isna(), value)
    return out


def clean(df, method="smart", columns=None):
    """Fill missing values in `columns` (default: every column with any).

    method "smart": predict each value from the other columns
    (FastNaNImputer; columns over half empty are dropped, free text gets
    "Missing_data"). method "quick": median / most common value.
    """
    if columns is None:
        columns = [c for c in df.columns if df[c].isna().any()]
    if method == "quick":
        return quick_fill(df, columns)
    from modules.imputer import FastNaNImputer  # slow import: only when needed

    out = FastNaNImputer(train_sample_size=20000, verbose=False, columns=columns).impute(df)
    # verstack encodes and decodes every text column, which turns the gaps in
    # columns it didn't fill into the text "None": put those back as they were
    untouched = [c for c in out.columns if c not in set(columns)]
    out[untouched] = df[untouched]
    return out
