import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import combinations

from verstack import NaNImputer
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


logger = logging.getLogger(__name__)

# Parallel training uses worker processes once there are more than this many
# training rows in total (below it, starting the workers costs more than it saves).
PARALLEL_MIN_ROWS = 20_000
_pool = None
_pool_lock = threading.Lock()


def _train_column(params, X_train, y_train, X_test):
    """Train one column's model and predict its missing values (None on failure).
    Module-level so worker processes can run it."""
    try:
        return FastNaNImputer()._train_predict_decode(params, X_train, y_train, X_test)
    except Exception:  # leave this column's gaps; the others still get filled
        logger.exception("Couldn't impute column %r", getattr(y_train, "name", "?"))
        return None


def _train_in_pool(jobs, n_workers):
    """Run _train_column for each job in a shared pool of worker processes.
    The pool starts on first use (~1s) and is reused. Returns None if it
    can't be used, so the caller trains in-process instead."""
    global _pool
    try:
        with _pool_lock:
            if _pool is None:
                _pool = ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("spawn"))
            pool = _pool
        # biggest models first, so the slowest one doesn't start last
        order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1].get("num_classes", 1) * len(jobs[i][2]))
        futures = {i: pool.submit(_train_column, *jobs[i][1:]) for i in order}
        return [futures[i].result() for i in range(len(jobs))]
    except (BrokenProcessPool, OSError, RuntimeError):
        with _pool_lock:
            _pool = None  # start a fresh pool next time
        return None


class FastNaNImputer(NaNImputer):
    """verstack's NaNImputer with two speed fixes.

    - The training sample is capped at train_sample_size rows in total.
      verstack's stratified sampling caps each *class* instead, so a
      categorical column trained on the whole dataset however large it was.
    - LightGBM runs single-threaded (see _select_params).
    - Columns with many categories are predicted with a random forest
      instead of LightGBM. LightGBM grows one tree per class per boosting
      round (~20,000 trees for 200 categories); a forest's trees handle all
      classes at once. Same accuracy in testing, several times faster.

    - Models for different columns train in parallel, in worker processes
      (LightGBM models slow each other down when run in threads of one
      process). Their inputs are prepared one column at a time beforehand,
      so every model sees the data as uploaded rather than partly filled.
    - Only the columns given in `columns` are changed (all columns with
      missing values by default); the others are still used as features.

    Overrides internal methods of verstack 4.3.x (pinned in
    requirements.txt); everything else is verstack's own logic.
    """

    MANY_CLASSES = 10

    def __init__(self, train_sample_size=20000, verbose=False, columns=None, n_workers=None):
        super().__init__(train_sample_size=train_sample_size, verbose=verbose)
        self._selected = None if columns is None else set(columns)
        self._n_workers = n_workers or min(4, os.cpu_count() or 1)
        self.failed_columns = []

    def _chosen(self, col):
        return self._selected is None or col in self._selected

    # -- only touch the chosen columns -------------------------------------
    def _drop_hopeless_nan_cols(self, df, drop_hopeless):
        # verstack's rule (over half missing, or one known value), chosen columns only
        for col in list(df.columns):
            if self._chosen(col) and df[col].isnull().any():
                if df[col].dropna().nunique() == 1 or df[col].isnull().sum() > int(len(df) * 0.5):
                    df = self._drop_or_keep(df, col, drop_hopeless, f"dropped column {col}", order=2)
        return df

    def _fill_object_nan_cols_with_string(self, df, drop_hopeless=True):
        # free text (over 200 distinct values) can't be predicted: verstack
        # fills it with "Missing_data"; chosen columns only
        for col in df.select_dtypes(include="O").columns:
            if self._chosen(col) and df[col].isnull().any() and df[col].nunique() > 200:
                df[col] = df[col].fillna("Missing_data")
                self._imputed_with_string.append(col)
        return df

    def _get_cols_to_impute(self, df):
        for col in df.columns:
            if self._chosen(col) and df[col].isnull().any():
                self._cols_to_impute[col] = {"type": str(df[col].dropna().dtype)}

    # -- parallel training --------------------------------------------------
    def _impute_single_core(self, df):
        jobs = []
        for col in self._cols_to_impute:
            if col in self._imputed_with_string:
                continue
            objective = self._define_objective(df[col].dropna())
            X_train, y_train, X_test = self._get_splits(df, col)
            jobs.append((col, self._select_params(objective, y_train), X_train, y_train, X_test))

        predictions = None
        training_rows = sum(len(job[2]) for job in jobs)
        if self._n_workers > 1 and len(jobs) > 1 and training_rows > PARALLEL_MIN_ROWS:
            predictions = _train_in_pool(jobs, self._n_workers)
        if predictions is None:  # small job, or the pool isn't available
            predictions = [_train_column(*job[1:]) for job in jobs]

        for (col, *_), pred in zip(jobs, predictions):
            if pred is None:
                self.failed_columns.append(col)
            else:
                df.loc[df[col].isnull(), col] = pred
        return df

    def _sample_data(self, df, col):
        nan_ix = df.index[df[col].isnull()]
        non_nan = df[col].drop(nan_ix)
        size = self._train_sample_size
        if len(non_nan) <= size:
            return non_nan.index, nan_ix
        if self._define_objective(non_nan) in ("binary", "multiclass"):
            # proportional stratified sample, keeping at least one row of each class
            frac = size / len(non_nan)
            train_ix = non_nan.groupby(non_nan, group_keys=False).apply(
                lambda s: s.sample(max(1, round(len(s) * frac)), random_state=0)
            ).index
        else:
            train_ix = non_nan.sample(n=size, random_state=0).index
        return train_ix, nan_ix

    def _select_params(self, objective, y):
        params = super()._select_params(objective, y)
        # verstack uses every core (n_jobs=-1). LightGBM's threads spin-wait,
        # so when the CPU is busy (another user, another request) training
        # slows down dramatically: 74s instead of 2s in testing. One thread
        # is as fast on these small models and safe on a shared server.
        params["n_jobs"] = 1
        return params

    def _train_predict_decode(self, params, X_train, y_train, X_test):
        if params["objective"] == "multiclass" and params["num_classes"] > self.MANY_CLASSES:
            forest = RandomForestClassifier(
                n_estimators=50, min_samples_leaf=2, n_jobs=1, random_state=0
            )  # one thread: columns already train in parallel processes
            forest.fit(np.asarray(X_train, dtype=float), y_train)
            return forest.predict(np.asarray(X_test, dtype=float))
        return super()._train_predict_decode(params, X_train, y_train, X_test)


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
    out = FastNaNImputer(train_sample_size=20000, verbose=False, columns=columns).impute(df)
    # verstack encodes and decodes every text column, which turns the gaps in
    # columns it didn't fill into the text "None": put those back as they were
    untouched = [c for c in out.columns if c not in set(columns)]
    out[untouched] = df[untouched]
    return out
