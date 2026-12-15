"""Smart fill: verstack's NaNImputer, made faster.

Kept apart from EDA because verstack (with LightGBM, Optuna and
category_encoders) takes a second or more to import: EDA imports this
module only when a smart fill runs, so the app starts faster.
"""
import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from verstack import NaNImputer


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
