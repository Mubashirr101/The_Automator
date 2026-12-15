"""Outlier detection.

Two families of methods, all returning the same OutlierResult:

* Per-column statistical tests (each numeric column checked on its own):
  z-score, modified z-score, IQR fences, Grubbs' test, generalized ESD.
* Multi-column methods (each row checked as a whole across the chosen
  columns): robust Mahalanobis distance, Isolation Forest, Local Outlier
  Factor, One-Class SVM, k-nearest-neighbour distance, DBSCAN, k-means
  distance, Gaussian mixture likelihood, PCA reconstruction error.

Multi-column methods that don't come with their own threshold flag the
`contamination` share of rows with the highest outlier scores. Rows with a
missing value in a checked column are not evaluated for that column (or, for
multi-column methods, at all). Expensive models are fit on a random sample of
at most MAX_FIT_ROWS rows and then used to score every row.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OutlierResult:
    method: str
    columns: list
    # one boolean column per checked column (per-column methods) or a single
    # "All columns" column (multi-column methods); False where not evaluated
    flags: pd.DataFrame
    # outlier scores, same shape as flags (higher = more unusual); NaN where
    # not evaluated
    scores: pd.DataFrame
    # rows that were checked (no missing values in the checked column(s))
    evaluated: pd.Series
    # how the threshold was decided, in words
    threshold: str

    @property
    def is_outlier(self):
        # a row is an outlier if it's flagged in any checked column
        return self.flags.any(axis=1)

    @property
    def score(self):
        # the row's highest score across the checked columns
        return self.scores.max(axis=1)

    def summary(self):
        # rows checked / flagged per flag column
        checked = self.scores.notna().sum()
        outliers = self.flags.sum()
        table = pd.DataFrame(
            {
                "Rows checked": checked,
                "Outliers": outliers,
                "Outliers (%)": (outliers / checked.where(checked > 0) * 100).fillna(0.0),
            }
        )
        table.index.name = "Column"
        return table


# Method catalogue used by the app: name -> description, family, parameters.
# Parameters: name -> (label, default, min, max, step, help)
CONTAMINATION = (
    "Expected share of outliers",
    0.05,
    0.005,
    0.5,
    0.005,
    "The share of rows with the highest outlier scores that get flagged.",
)
METHODS = {
    # ── per column ──────────────────────────────────────────────────────────
    "Z-score": {
        "func": "z_score",
        "family": "per_column",
        "help": "Flags values more than a number of standard deviations from the column's "
        "mean. Simple, but the mean and standard deviation are themselves pulled by outliers.",
        "params": {"threshold": ("Threshold (standard deviations)", 3.0, 1.0, 10.0, 0.5, None)},
    },
    "Modified Z-score": {
        "func": "modified_z_score",
        "family": "per_column",
        "help": "Like the z-score, but based on the median and the median absolute deviation, "
        "so it isn't distorted by the outliers it's looking for (Iglewicz & Hoaglin).",
        "params": {"threshold": ("Threshold", 3.5, 1.0, 10.0, 0.5, None)},
    },
    "IQR (Tukey's fences)": {
        "func": "iqr",
        "family": "per_column",
        "help": "Flags values below Q1 − k × IQR or above Q3 + k × IQR, like the whiskers of a box plot.",
        "params": {"k": ("k (IQR multiplier)", 1.5, 0.5, 5.0, 0.5, "1.5 is the usual choice, 3 flags only far-out values.")},
    },
    "Grubbs' test": {
        "func": "grubbs",
        "family": "per_column",
        "help": "A significance test for the single most extreme value, repeated while it "
        "finds one. Assumes the column is roughly normally distributed.",
        "params": {
            "alpha": ("Significance level (α)", 0.05, 0.001, 0.2, 0.001, None),
            "max_outliers": ("Max outliers per column", 10, 1, 100, 1, None),
        },
    },
    "Generalized ESD": {
        "func": "generalized_esd",
        "family": "per_column",
        "help": "Rosner's generalized extreme studentized deviate test: finds up to a given "
        "number of outliers in a roughly normal column, without Grubbs' masking problem.",
        "params": {
            "alpha": ("Significance level (α)", 0.05, 0.001, 0.2, 0.001, None),
            "max_outliers": ("Max outliers per column", 10, 1, 100, 1, None),
        },
    },
    # ── across columns ──────────────────────────────────────────────────────
    "Mahalanobis distance (robust)": {
        "func": "mahalanobis",
        "family": "multi_column",
        "help": "Distance from the centre of the data that takes correlations between columns "
        "into account, using a robust (MCD) estimate of the covariance. Flags rows beyond the "
        "chi-square cut-off. Assumes the data is one roughly elliptical cloud: if it has "
        "several groups, a whole group can be flagged; try Local Outlier Factor or DBSCAN instead.",
        "params": {"alpha": ("Significance level (α)", 0.01, 0.001, 0.2, 0.001, None)},
    },
    "Isolation Forest": {
        "func": "isolation_forest",
        "family": "multi_column",
        "help": "Random trees isolate rows; unusual rows get isolated in fewer splits. "
        "Works well on many columns and large data.",
        "params": {"contamination": CONTAMINATION},
    },
    "Local Outlier Factor": {
        "func": "local_outlier_factor",
        "family": "multi_column",
        "help": "Compares each row's local density with its neighbours': finds rows in "
        "sparse spots, even next to dense clusters.",
        "params": {
            "contamination": CONTAMINATION,
            "n_neighbors": ("Neighbours", 20, 5, 100, 1, None),
        },
    },
    "One-Class SVM": {
        "func": "one_class_svm",
        "family": "multi_column",
        "help": "Learns a boundary around the bulk of the data; rows outside it are outliers. "
        "Fit on a sample of at most 5,000 rows.",
        "params": {"contamination": CONTAMINATION},
    },
    "k-Nearest Neighbours distance": {
        "func": "knn_distance",
        "family": "multi_column",
        "help": "Rows far from their k-th nearest neighbour are outliers.",
        "params": {
            "contamination": CONTAMINATION,
            "n_neighbors": ("Neighbours (k)", 10, 1, 100, 1, None),
            "metric": ("Distance", "euclidean", None, None, None, None),
        },
    },
    "DBSCAN": {
        "func": "dbscan",
        "family": "multi_column",
        "help": "Density-based clustering: rows that don't belong to any dense region are "
        "noise (outliers). The neighbourhood radius is chosen from the data.",
        "params": {"min_samples": ("Min samples per dense region", 10, 3, 100, 1, None)},
    },
    "k-Means distance": {
        "func": "kmeans_distance",
        "family": "multi_column",
        "help": "Clusters the rows, then flags rows far from their cluster's centre.",
        "params": {
            "contamination": CONTAMINATION,
            "n_clusters": ("Clusters", 3, 1, 20, 1, None),
        },
    },
    "Gaussian Mixture": {
        "func": "gaussian_mixture",
        "family": "multi_column",
        "help": "Models the data as a mix of normal distributions and flags the least likely rows.",
        "params": {
            "contamination": CONTAMINATION,
            "n_components": ("Components", 3, 1, 20, 1, None),
        },
    },
    "PCA reconstruction error": {
        "func": "pca_reconstruction",
        "family": "multi_column",
        "help": "Compresses rows to fewer dimensions and back; rows that don't follow the main "
        "patterns between columns reconstruct badly. Needs at least 2 columns.",
        "params": {
            "contamination": CONTAMINATION,
            "variance": ("Variance kept", 0.9, 0.5, 0.99, 0.01, "Share of the variance the kept components explain."),
        },
    },
}
KNN_METRICS = ["euclidean", "manhattan", "chebyshev"]


class OutlierDetector:
    # expensive models are fit on a sample of at most this many rows
    MAX_FIT_ROWS = 20_000
    MAX_SVM_ROWS = 5_000

    def __init__(self, df):
        self.data = df

    def detect(self, method, columns, **params):
        """Run a method from METHODS on the given numeric columns."""
        spec = METHODS[method]
        columns = list(columns)
        if not columns:
            raise ValueError("Choose at least one numeric column")
        non_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(self.data[c])]
        if non_numeric:
            raise ValueError(f"Not numeric: {', '.join(map(str, non_numeric))}")
        if spec["family"] == "per_column":
            return self._per_column(method, spec["func"], columns, params)
        return self._multi_column(method, spec["func"], columns, params)

    # ── per-column methods ──────────────────────────────────────────────────
    # Each takes a column's non-missing values (1-D float array) and returns
    # (scores, flags, threshold description).

    def _per_column(self, method, func, columns, params):
        index = self.data.index
        flags = pd.DataFrame(False, index=index, columns=columns)
        scores = pd.DataFrame(np.nan, index=index, columns=columns)
        threshold = ""
        for col in columns:
            values = self.data[col].astype(float).replace([np.inf, -np.inf], np.nan)
            present = values.notna().to_numpy()
            if present.sum() == 0:
                continue
            col_scores, col_flags, threshold = getattr(self, func)(values.to_numpy()[present], **params)
            scores.loc[present, col] = col_scores
            flags.loc[present, col] = col_flags
        evaluated = scores.notna().any(axis=1)
        return OutlierResult(method, columns, flags, scores, evaluated, threshold)

    @staticmethod
    def z_score(x, threshold=3.0):
        std = x.std(ddof=1) if len(x) > 1 else 0.0
        z = np.abs(x - x.mean()) / std if std > 0 else np.zeros_like(x)
        return z, z > threshold, f"|z| > {threshold:g}"

    @staticmethod
    def modified_z_score(x, threshold=3.5):
        median = np.median(x)
        mad = np.median(np.abs(x - median))
        if mad > 0:
            m = 0.6745 * np.abs(x - median) / mad
        else:
            # more than half the values are identical: fall back to the mean
            # absolute deviation (scaled to match the standard deviation)
            meanad = np.mean(np.abs(x - median))
            m = np.abs(x - median) / (1.253314 * meanad) if meanad > 0 else np.zeros_like(x)
        return m, m > threshold, f"modified |z| > {threshold:g}"

    @staticmethod
    def iqr(x, k=1.5):
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        # score: distance outside the box, in IQRs (0 inside the box)
        outside = np.maximum(q1 - x, x - q3).clip(min=0)
        score = outside / iqr if iqr > 0 else (outside > 0).astype(float)
        return score, (x < lower) | (x > upper), f"outside [Q1 − {k:g}·IQR, Q3 + {k:g}·IQR]"

    @staticmethod
    def _extremes(x, r):
        """Repeatedly remove the value furthest from the mean of what's left.

        Yields (position in x, studentized deviation R, values left before
        removal) for up to r steps. Uses running sums over the sorted values,
        so it's O(n log n) rather than O(n·r).
        """
        order = np.argsort(x)
        s = x[order] - np.mean(x)  # centred for numerical precision
        lo, hi = 0, len(s) - 1
        total, total_sq = s.sum(), np.square(s).sum()
        for _ in range(r):
            m = hi - lo + 1
            if m < 3:
                return
            mean = total / m
            var = (total_sq - m * mean**2) / (m - 1)
            if var <= 0:
                return
            sd = np.sqrt(var)
            if s[hi] - mean >= mean - s[lo]:
                pos, dev = hi, s[hi] - mean
                hi -= 1
            else:
                pos, dev = lo, mean - s[lo]
                lo += 1
            total -= s[pos]
            total_sq -= s[pos] ** 2
            yield order[pos], dev / sd, m

    @staticmethod
    def _critical_value(m, alpha):
        # two-sided Grubbs / ESD critical value for a sample of size m
        t = stats.t.ppf(1 - alpha / (2 * m), m - 2)
        return (m - 1) / np.sqrt(m) * np.sqrt(t**2 / (m - 2 + t**2))

    def grubbs(self, x, alpha=0.05, max_outliers=10):
        flags = np.zeros(len(x), dtype=bool)
        for pos, g, m in self._extremes(x, int(max_outliers)):
            if g <= self._critical_value(m, alpha):
                break
            flags[pos] = True
        z = self._z(x)
        return z, flags, f"Grubbs' test at α = {alpha:g} (up to {int(max_outliers)} per column)"

    def generalized_esd(self, x, alpha=0.05, max_outliers=10):
        steps = list(self._extremes(x, int(max_outliers)))
        # the number of outliers is the largest i with R_i > λ_i
        n_out = 0
        for i, (_, r_stat, m) in enumerate(steps, start=1):
            if r_stat > self._critical_value(m, alpha):
                n_out = i
        flags = np.zeros(len(x), dtype=bool)
        for pos, _, _ in steps[:n_out]:
            flags[pos] = True
        z = self._z(x)
        return z, flags, f"generalized ESD at α = {alpha:g} (up to {int(max_outliers)} per column)"

    @staticmethod
    def _z(x):
        std = x.std(ddof=1) if len(x) > 1 else 0.0
        return np.abs(x - x.mean()) / std if std > 0 else np.zeros_like(x)

    # ── multi-column methods ────────────────────────────────────────────────
    # Each takes the scaled matrix X (complete rows only) and returns
    # (scores, flags, threshold description), higher score = more unusual.

    def _multi_column(self, method, func, columns, params):
        data = self.data[columns].astype(float).replace([np.inf, -np.inf], np.nan)
        complete = data.notna().all(axis=1)
        X_raw = data[complete].to_numpy()
        if len(X_raw) < 5:
            raise ValueError("Needs at least 5 rows without missing values in the chosen columns")

        from sklearn.preprocessing import StandardScaler

        constant = X_raw.std(axis=0) == 0
        if constant.all():
            raise ValueError("All the chosen columns are constant")
        X = StandardScaler().fit_transform(X_raw[:, ~constant])

        row_scores, row_flags, threshold = getattr(self, func)(X, **params)

        index = self.data.index
        flags = pd.DataFrame(False, index=index, columns=["All columns"])
        scores = pd.DataFrame(np.nan, index=index, columns=["All columns"])
        flags.loc[complete.to_numpy(), "All columns"] = row_flags
        scores.loc[complete.to_numpy(), "All columns"] = row_scores
        return OutlierResult(method, columns, flags, scores, complete, threshold)

    def _sample(self, X, n=None):
        n = n or self.MAX_FIT_ROWS
        if len(X) <= n:
            return X
        rng = np.random.default_rng(0)
        return X[rng.choice(len(X), n, replace=False)]

    @staticmethod
    def _top_share(scores, contamination):
        # flag the `contamination` share of rows with the highest scores
        cutoff = np.quantile(scores, 1 - contamination)
        flags = scores > cutoff
        return flags, f"top {contamination:.1%} of outlier scores"

    def mahalanobis(self, X, alpha=0.01):
        from sklearn.covariance import EmpiricalCovariance, MinCovDet

        sample = self._sample(X)
        try:
            cov = MinCovDet(random_state=0).fit(sample)
        except ValueError:
            # e.g. singular covariance: fall back to the classical estimate
            cov = EmpiricalCovariance().fit(sample)
        d2 = cov.mahalanobis(X)
        cutoff = stats.chi2.ppf(1 - alpha, df=X.shape[1])
        return np.sqrt(d2), d2 > cutoff, f"squared distance > χ²({X.shape[1]}) cut-off at α = {alpha:g}"

    def isolation_forest(self, X, contamination=0.05):
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=200, random_state=0, n_jobs=1).fit(self._sample(X))
        scores = -model.score_samples(X)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def local_outlier_factor(self, X, contamination=0.05, n_neighbors=20):
        from sklearn.neighbors import LocalOutlierFactor

        n_neighbors = int(min(n_neighbors, len(X) - 1))
        if len(X) <= self.MAX_FIT_ROWS:
            model = LocalOutlierFactor(n_neighbors=n_neighbors).fit(X)
            scores = -model.negative_outlier_factor_
        else:
            model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True).fit(self._sample(X))
            scores = -model.score_samples(X)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def one_class_svm(self, X, contamination=0.05):
        from sklearn.svm import OneClassSVM

        model = OneClassSVM(nu=contamination, gamma="scale").fit(self._sample(X, self.MAX_SVM_ROWS))
        scores = -model.decision_function(X)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def knn_distance(self, X, contamination=0.05, n_neighbors=10, metric="euclidean"):
        from sklearn.neighbors import NearestNeighbors

        k = int(min(n_neighbors, len(X) - 1))
        if len(X) <= self.MAX_FIT_ROWS:
            # k + 1 because each row is its own nearest neighbour
            model = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
            scores = model.kneighbors(X)[0][:, -1]
        else:
            # distance to the k-th nearest row of a sample (exact search over
            # every row is slow on large data); sampled rows skip themselves
            idx = np.random.default_rng(0).choice(len(X), self.MAX_FIT_ROWS, replace=False)
            model = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X[idx])
            distances = model.kneighbors(X)[0]
            in_sample = np.zeros(len(X), dtype=bool)
            in_sample[idx] = True
            scores = np.where(in_sample, distances[:, k], distances[:, k - 1])
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def dbscan(self, X, min_samples=10):
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors

        sample = self._sample(X)
        min_samples = int(min(min_samples, len(sample) - 1))
        # radius: the 95th percentile of each row's distance to its
        # min_samples-th neighbour (the "knee" heuristic, automated)
        dist, _ = NearestNeighbors(n_neighbors=min_samples + 1).fit(sample).kneighbors(sample)
        eps = float(np.quantile(dist[:, -1], 0.95))
        if eps <= 0:
            raise ValueError("Too many identical rows to find dense regions")
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(sample)
        core = sample[model.core_sample_indices_]
        if len(core) == 0:
            raise ValueError("No dense regions found: try a smaller 'min samples'")
        # a row is noise if no core point is within eps (DBSCAN's rule)
        scores = NearestNeighbors(n_neighbors=1).fit(core).kneighbors(X)[0][:, 0]
        return scores, scores > eps, f"farther than {eps:.3g} (scaled units) from any dense region"

    def kmeans_distance(self, X, contamination=0.05, n_clusters=3):
        from sklearn.cluster import KMeans

        n_clusters = int(min(n_clusters, len(X)))
        model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=0).fit(self._sample(X))
        scores = model.transform(X).min(axis=1)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def gaussian_mixture(self, X, contamination=0.05, n_components=3):
        from sklearn.mixture import GaussianMixture

        n_components = int(min(n_components, len(X)))
        model = GaussianMixture(n_components=n_components, random_state=0, reg_covar=1e-4)
        model.fit(self._sample(X))
        scores = -model.score_samples(X)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold

    def pca_reconstruction(self, X, contamination=0.05, variance=0.9):
        from sklearn.decomposition import PCA

        if X.shape[1] < 2:
            raise ValueError("PCA reconstruction needs at least 2 non-constant columns")
        model = PCA(n_components=float(variance), svd_solver="full").fit(self._sample(X))
        if model.n_components_ >= X.shape[1]:
            # keeping every component reconstructs perfectly: drop one
            model = PCA(n_components=X.shape[1] - 1).fit(self._sample(X))
        reconstructed = model.inverse_transform(model.transform(X))
        scores = np.square(X - reconstructed).sum(axis=1)
        flags, threshold = self._top_share(scores, contamination)
        return scores, flags, threshold
