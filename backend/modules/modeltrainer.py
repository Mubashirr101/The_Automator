# Model creation: choose how each column is used, train several machine
# learning models, compare them on rows held back for testing, and predict
# with the best one.
#
#   plan_features(df, target)    how each column would be used as a feature
#   detect_task(series)          "classification" or "regression"
#   train(...)                   trains and compares models -> TrainingResult
#   predict(result, new_df)      predictions for new rows
#
# Every model is a scikit-learn Pipeline (preprocessing + model), so the
# preprocessing learned on the training rows is reused as-is on new data.
import math
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules import regulator
from modules.lblenc import MAX_CATEGORIES, LabelCodec, category_pipeline
from modules.scaling import numeric_pipeline

# a test split can lack a rare class; the scores handle that, so the warning is noise
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

# ── Limits ───────────────────────────────────────────────────────────────────
MIN_ROWS = 20  # rows with a known target needed to train
MAX_CLASSES = 50  # classification targets with more classes are refused
CLASSIFICATION_MAX_NUMBERS = 10  # a whole-number target with at most this many values is a class
COMPARE_MAX_ROWS = 20_000  # models are compared on a sample of this many training rows
FOREST_MAX_SAMPLES = 30_000  # each random forest tree learns from at most this many rows
COMPARE_TEST_ROWS = 10_000  # ...and scored on a sample of this many test rows
TRAIN_SCORE_ROWS = 5_000  # training rows used for the "score on training rows"
IMPORTANCE_ROWS = 1_000  # test rows used to measure feature importance
IMPORTANCE_SHUFFLES = 150  # total column shuffles (repeats x columns), at most 3 repeats
MAX_CATEGORY_RATIO = 0.5  # text columns with more distinct values than this share are free text
MAX_CATEGORY_VALUES = 200
MAX_MISSING_SHARE = 0.9  # columns emptier than this are skipped
LEAK_CHECK_ROWS = 50_000  # rows sampled to look for columns that give the answer away
LEAK_PURITY = 0.99  # a category column whose values pin down the target this often leaks it
LEAK_CORRELATION = 0.99  # a number column this correlated with a number target leaks it

# ── Models ───────────────────────────────────────────────────────────────────
# For each task: name -> (constructor, needs scaled inputs, description)
MODELS = {
    "classification": {
        "Logistic regression": (
            lambda: LogisticRegression(max_iter=1000),
            True,
            "A linear model: fast and easy to interpret, but only finds straight-line boundaries.",
        ),
        "k-nearest neighbours": (
            lambda: KNeighborsClassifier(n_neighbors=15),
            True,
            "Predicts the most common class among the 15 most similar training rows.",
        ),
        "Decision tree": (
            lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=0),
            False,
            "A single tree of yes/no questions: easy to follow, but less accurate.",
        ),
        "Random forest": (
            lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
            False,
            "Many decision trees voting together: accurate and robust with little tuning.",
        ),
        "Gradient boosting": (
            lambda: HistGradientBoostingClassifier(random_state=0),
            False,
            "Trees built one after another, each fixing the last one's mistakes: "
            "often the most accurate on tables of data.",
        ),
    },
    "regression": {
        "Linear regression (ridge)": (
            lambda: Ridge(alpha=1.0),
            True,
            "A straight-line model with a small penalty on large coefficients: fast and interpretable.",
        ),
        "k-nearest neighbours": (
            lambda: KNeighborsRegressor(n_neighbors=15),
            True,
            "Predicts the average of the 15 most similar training rows.",
        ),
        "Decision tree": (
            lambda: DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=0),
            False,
            "A single tree of yes/no questions: easy to follow, but less accurate.",
        ),
        "Random forest": (
            lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
            False,
            "Many decision trees averaged together: accurate and robust with little tuning.",
        ),
        "Gradient boosting": (
            lambda: HistGradientBoostingRegressor(random_state=0),
            False,
            "Trees built one after another, each fixing the last one's mistakes: "
            "often the most accurate on tables of data.",
        ),
    },
}

# metrics shown for each task; the first ranks the models
METRICS = {
    "classification": {
        "F1 (macro)": "How well every class is predicted, averaged over classes (1 = perfect).",
        "Accuracy": "Share of rows predicted correctly.",
        "Balanced accuracy": "Accuracy averaged over classes, so rare classes count as much as common ones.",
        "ROC AUC": "How well the model ranks rows of one class above the others (0.5 = guessing, 1 = perfect).",
    },
    "regression": {
        "R²": "Share of the target's variation the model explains (1 = perfect, 0 = no better than the average).",
        "MAE": "Mean absolute error: the typical size of a prediction's error, in the target's units.",
        "RMSE": "Root mean squared error: like MAE, but large errors count more.",
    },
}
SCORING = {"classification": "f1_macro", "regression": "r2"}
LOWER_IS_BETTER = {"MAE", "RMSE"}


# ── Columns ──────────────────────────────────────────────────────────────────
class DateParts(BaseEstimator, TransformerMixin):
    """Turns date columns into numbers: year, month, day of month, weekday."""

    PARTS = ("year", "month", "day", "weekday")

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        out = {}
        for col in self.columns_:
            dates = to_dates(X[col])
            out[f"{col}_year"] = dates.dt.year
            out[f"{col}_month"] = dates.dt.month
            out[f"{col}_day"] = dates.dt.day
            out[f"{col}_weekday"] = dates.dt.weekday
        return pd.DataFrame(out, index=X.index).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{p}" for c in self.columns_ for p in self.PARTS], dtype=object)


NUMBER_JUNK = r"[\s$€£¥₹,%]"


def as_number(series):
    """Numbers, also from text such as "$1,200" or "15%" (anything else becomes NaN)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return series.replace([np.inf, -np.inf], np.nan)
    text = series.astype("string").str.replace(NUMBER_JUNK, "", regex=True)
    return pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)


def looks_numeric(series):
    # a text column whose values are (nearly all) numbers with currency signs etc.
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    known = series.dropna()
    if known.empty:
        return False
    sample = known.head(500)
    if as_number(sample).notna().mean() < 0.95:
        return False
    return as_number(known).notna().mean() >= 0.95


def to_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def looks_like_dates(series):
    # text columns whose values are (nearly all) dates, e.g. "2024-03-01"
    sample = series.dropna().astype(str).head(200)
    if len(sample) < 5 or not sample.str.contains(r"\d").all():
        return False
    if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2}").mean() > 0.9:
        return False
    return to_dates(sample).notna().mean() > 0.9


def looks_like_id(series, name):
    name = str(name).lower()
    if name == "id" or name.endswith(("_id", " id", "id.")):
        return True
    return pd.api.types.is_integer_dtype(series) and series.is_unique and len(series) > 50


def leaks_target(feature, target, task):
    """Whether a column (nearly) gives the target away, e.g. "alive" (yes/no)
    next to "survived" (1/0), or a fee that is always 20% of the price."""
    both = pd.DataFrame({"f": feature, "t": target}).dropna()
    if len(both) < MIN_ROWS:
        return False
    if task == "regression":
        f = as_number(both["f"])
        t = as_number(both["t"])
        if f.notna().mean() < 0.95 or f.nunique() < 3:
            return False
        corr = f.corr(t)
        return bool(np.isfinite(corr) and abs(corr) >= LEAK_CORRELATION)
    if both["f"].nunique() > MAX_CLASSES:
        return False
    if both["t"].value_counts(normalize=True).iloc[0] > 0.97:
        return False  # almost one class: every column looks "pure"
    purity = pd.crosstab(both["f"].astype(str), both["t"].astype(str)).max(axis=1).sum() / len(both)
    return purity >= LEAK_PURITY


def plan_features(df, target):
    """How each column (except the target) would be used as a feature.

    Returns a DataFrame indexed by column with "Kind" (number, category,
    date or skip), "Use" (shown to the user) and "Default" (picked by
    default). Skipped columns say why.
    """
    rows = {}
    task = detect_task(df[target])
    sample = df.iloc[_sample(len(df), LEAK_CHECK_ROWS)]
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        n_known = int(s.notna().sum())
        n_unique = int(s.nunique())
        kind, use = None, None
        if n_known == 0 or s.isna().mean() > MAX_MISSING_SHARE:
            kind, use = "skip", "Skipped: mostly empty"
        elif n_unique <= 1:
            kind, use = "skip", "Skipped: has only one value"
        elif looks_like_id(s, col):
            kind, use = "skip", "Skipped: looks like an ID"
        elif pd.api.types.is_bool_dtype(s):
            kind, use = "category", "Category (yes / no)"
        elif pd.api.types.is_numeric_dtype(s):
            kind, use = "number", "Number"
        elif looks_numeric(s):
            example = str(s.dropna().iloc[0]).strip()
            kind, use = "number", f"Number (read from text like \"{example}\")"
        elif pd.api.types.is_datetime64_any_dtype(s) or looks_like_dates(s):
            kind, use = "date", "Date → year, month, day, weekday"
        elif n_unique > MAX_CATEGORY_VALUES or n_unique > MAX_CATEGORY_RATIO * n_known:
            kind, use = "skip", "Skipped: too many different values (free text?)"
        else:
            kind = "category"
            use = f"Category ({n_unique} values)"
            if n_unique > MAX_CATEGORIES:
                use = f"Category ({n_unique} values: the {MAX_CATEGORIES - 1} most common, the rest grouped)"
        if kind != "skip" and leaks_target(sample[col], sample[target], task):
            use = "Not picked: almost the same as the target, so it would give the answer away"
            rows[col] = {"Kind": kind, "Use": use, "Default": False}
            continue
        rows[col] = {"Kind": kind, "Use": use, "Default": kind != "skip"}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["Kind", "Use", "Default"])


def detect_task(series):
    """'classification' for text, yes/no or few whole-number values; else 'regression'."""
    s = series.dropna()
    if looks_numeric(s):
        s = as_number(s).dropna()
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"
    values = s.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    whole = bool(len(values)) and bool(np.all(np.mod(values, 1) == 0))
    if whole and s.nunique() <= CLASSIFICATION_MAX_NUMBERS:
        return "classification"
    return "regression"


def prepare_features(df, plan):
    """The feature columns, with numbers parsed as numbers (new files may hold them as text)."""
    columns = {}
    for col, kind in plan["Kind"].items():
        values = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if kind == "number":
            values = as_number(values)
        columns[col] = values
    return pd.DataFrame(columns, index=df.index)


def build_pipeline(model_name, task, plan, n_rows=0, balance=False):
    make, scaled, _ = MODELS[task][model_name]
    model = make()
    if balance and "class_weight" in model.get_params():
        # rare classes count as much as common ones while learning
        model.set_params(class_weight="balanced")
    if n_rows and "n_neighbors" in model.get_params():
        # tiny data: there may be fewer training rows than neighbours
        model.set_params(n_neighbors=max(1, min(model.n_neighbors, int(n_rows * 0.6))))
    if n_rows > FOREST_MAX_SAMPLES and "max_samples" in model.get_params():
        # bootstrap samples capped: much faster on big data, about as accurate
        model.set_params(max_samples=FOREST_MAX_SAMPLES)
    kinds = plan["Kind"]
    parts = []
    numbers = kinds.index[kinds == "number"].tolist()
    categories = kinds.index[kinds == "category"].tolist()
    dates = kinds.index[kinds == "date"].tolist()
    if numbers:
        parts.append(("number", numeric_pipeline("standard" if scaled else None), numbers))
    if categories:
        parts.append(("category", category_pipeline(), categories))
    if dates:
        parts.append(
            ("date", Pipeline([("parts", DateParts()), ("scale", numeric_pipeline("standard" if scaled else None))]), dates)
        )
    preprocess = ColumnTransformer(parts, sparse_threshold=0, verbose_feature_names_out=False)
    return Pipeline([("prepare", preprocess), ("model", model)])


# ── Scoring ──────────────────────────────────────────────────────────────────
def score(task, y_true, y_pred, proba=None, n_classes=None):
    if task == "regression":
        return {
            "R²": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": root_mean_squared_error(y_true, y_pred),
        }
    labels = np.arange(n_classes)
    scores = {
        "F1 (macro)": f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true), zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "ROC AUC": np.nan,
    }
    if proba is not None and len(np.unique(y_true)) > 1:
        try:
            if n_classes == 2:
                scores["ROC AUC"] = roc_auc_score(y_true, proba[:, 1])
            else:
                present = np.unique(y_true)
                if len(present) == n_classes:
                    scores["ROC AUC"] = roc_auc_score(y_true, proba, multi_class="ovr", labels=labels)
        except ValueError:
            pass
    return scores


def _predict(pipeline, task, X):
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X) if task == "classification" else None
    return pred, proba


def _full_proba(pipeline, proba, n_classes):
    # predict_proba only has columns for classes seen in training
    if proba is None or proba.shape[1] == n_classes:
        return proba
    full = np.zeros((proba.shape[0], n_classes))
    full[:, pipeline.classes_] = proba
    return full


# ── Training ─────────────────────────────────────────────────────────────────
@dataclass
class TrainingResult:
    task: str
    target: str
    plan: pd.DataFrame  # the feature columns used (rows of plan_features)
    model_name: str
    pipeline: Pipeline
    leaderboard: pd.DataFrame
    metrics: dict  # the final model on the test rows
    baseline: dict  # the baseline on the test rows
    train_score: float
    test_score: float
    diagnosis: regulator.Diagnosis
    test_frame: pd.DataFrame  # test rows: features, actual and predicted target
    importance: pd.DataFrame
    classes: list = None  # class labels, in code order
    test_proba: np.ndarray = None
    tuned_params: dict = None
    n_train: int = 0
    n_test: int = 0
    n_dropped: int = 0  # rows without a target value
    compared_on: int = 0  # training rows the models were compared on
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def main_metric(self):
        return next(iter(METRICS[self.task]))


class TrainingError(ValueError):
    """A problem with the data or settings, explained for the user."""


def _sample(n, size):
    if n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(0).choice(n, size, replace=False))


def train(df, target, features, task, model_names, test_size=0.2, tune=False, progress=None, balance=False):
    """Train the chosen models, compare them on held-back test rows, and keep the best.

    balance: weight the classes so rare ones count as much as common ones
    (classification; k-nearest neighbours can't be weighted).

    progress(fraction, message) is called as the work goes on.
    """
    started = time.perf_counter()
    report = progress or (lambda fraction, message: None)
    if not features:
        raise TrainingError("choose at least one feature column.")
    if not model_names:
        raise TrainingError("choose at least one model.")
    balance = balance and task == "classification"
    plan = plan_features(df, target).loc[list(features)]
    # columns that would be skipped by default but were picked anyway
    for col in plan.index[plan["Kind"] == "skip"]:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        plan.loc[col, "Kind"] = "number" if numeric or looks_numeric(s) else "category"

    y_raw = df[target]
    if task == "regression":
        y_raw = as_number(y_raw)
    known = y_raw.notna().to_numpy()
    n_dropped = int((~known).sum())
    data = df.loc[known]
    y_raw = y_raw[known]
    if len(data) < MIN_ROWS:
        raise TrainingError(f"only {len(data)} rows have a value in {target}; at least {MIN_ROWS} are needed.")

    notes = []
    classes = None
    if task == "classification":
        codec = LabelCodec(y_raw)
        classes = codec.classes
        if len(classes) < 2:
            raise TrainingError(f"{target} has only one value, so there is nothing to predict.")
        if len(classes) > MAX_CLASSES:
            hint = (
                "As it holds numbers, choose Regression instead."
                if looks_numeric(y_raw) or pd.api.types.is_numeric_dtype(y_raw)
                else "It looks like free text, a date or an ID, which can't be predicted as a category."
            )
            raise TrainingError(
                f"{target} has {len(classes):,} different values, and classification supports up "
                f"to {MAX_CLASSES}. {hint}"
            )
        y = codec.encode(y_raw)
    else:
        y = y_raw.to_numpy(dtype=float)
    X = prepare_features(data, plan)

    # held-back test rows (stratified, so every class is in both parts when possible)
    stratify = None
    if task == "classification":
        counts = np.bincount(y)
        if counts.min() >= 2:
            stratify = y
        else:
            notes.append("Some classes have a single row, so they can't appear in both training and test rows.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=0, stratify=stratify
    )
    n_classes = len(classes) if classes else None
    main = next(iter(METRICS[task]))

    # compare the models on (a sample of) the training rows
    pick = _sample(len(X_train), COMPARE_MAX_ROWS)
    X_cmp, y_cmp = X_train.iloc[pick], y_train[pick]
    test_pick = _sample(len(X_test), COMPARE_TEST_ROWS)
    X_test_cmp, y_test_cmp = X_test.iloc[test_pick], y_test[test_pick]
    train_pick = _sample(len(X_cmp), TRAIN_SCORE_ROWS)
    rows = []
    fitted = {}
    steps = len(model_names) + 2 + int(tune) + int(len(pick) < len(X_train))
    for i, name in enumerate(model_names):
        report(i / steps, f"Training {name} ({i + 1} of {len(model_names)})...")
        pipeline = build_pipeline(name, task, plan, len(X_cmp), balance)
        t0 = time.perf_counter()
        try:
            pipeline.fit(X_cmp, y_cmp)
        except Exception as e:  # one failing model shouldn't stop the others
            notes.append(f"{name} couldn't be trained: {e}")
            continue
        fit_seconds = time.perf_counter() - t0
        pred, proba = _predict(pipeline, task, X_test_cmp)
        test_scores = score(task, y_test_cmp, pred, _full_proba(pipeline, proba, n_classes), n_classes)
        train_pred = pipeline.predict(X_cmp.iloc[train_pick])
        train_main = score(task, y_cmp[train_pick], train_pred, None, n_classes)[main]
        fitted[name] = pipeline
        rows.append({"Model": name, **test_scores, f"{main} on training rows": train_main, "Training time (s)": fit_seconds})
    if not rows:
        raise TrainingError("none of the models could be trained. " + " ".join(notes))

    # the baseline: always predicts the most common class / the average
    baseline_model = DummyClassifier(strategy="most_frequent") if task == "classification" else DummyRegressor()
    baseline_model.fit(X_cmp, y_cmp)
    base_pred = baseline_model.predict(X_test_cmp)
    base_proba = _full_proba(baseline_model, baseline_model.predict_proba(X_test_cmp), n_classes) if task == "classification" else None
    baseline = score(task, y_test_cmp, base_pred, base_proba, n_classes)
    rows.append({
        "Model": "Baseline: most common class" if task == "classification"
        else "Baseline: average",
        **baseline,
        f"{main} on training rows": score(task, y_cmp, baseline_model.predict(X_cmp), None, n_classes)[main],
        "Training time (s)": 0.0,
    })
    leaderboard = pd.DataFrame(rows)
    leaderboard = leaderboard.sort_values(main, ascending=False, na_position="last").reset_index(drop=True)
    best = next(name for name in leaderboard["Model"] if name in fitted)
    step = len(model_names)

    # optionally tune the best model, then train it on all training rows
    tuned_params = None
    retrained = False
    final = fitted[best]
    if tune:
        report(step / steps, f"Tuning {best}...")
        step += 1
        candidate = build_pipeline(best, task, plan, min(len(X_train), regulator.TUNE_MAX_ROWS), balance)
        if "model__n_jobs" in candidate.get_params():
            candidate.set_params(model__n_jobs=1)  # the search itself runs in parallel
        folds = regulator.TUNE_FOLDS
        if task == "classification" and np.bincount(y_train).min() >= folds:
            cv = StratifiedKFold(folds, shuffle=True, random_state=0)
        else:
            cv = KFold(folds, shuffle=True, random_state=0)
        tuned_params = regulator.tune(candidate, best, X_train, y_train, SCORING[task], cv)
        if not tuned_params:
            notes.append(f"Tuning didn't find settings that beat {best}'s defaults, so the defaults are kept.")
        else:
            final = build_pipeline(best, task, plan, len(X_train), balance).set_params(**tuned_params)
            final.fit(X_train, y_train)
    if len(pick) < len(X_train) and final is fitted[best]:
        report(step / steps, f"Training {best} on all {len(X_train):,} training rows...")
        step += 1
        final = build_pipeline(best, task, plan, len(X_train), balance)
        final.fit(X_train, y_train)
        retrained = True

    pred, proba = _predict(final, task, X_test)
    proba = _full_proba(final, proba, n_classes)
    metrics = score(task, y_test, pred, proba, n_classes)
    train_rows = _sample(len(X_train), TRAIN_SCORE_ROWS)
    train_score = score(task, y_train[train_rows], final.predict(X_train.iloc[train_rows]), None, n_classes)[main]
    test_score = metrics[main]
    if tuned_params or retrained:
        # the final model goes first in the comparison table
        label = f"{best} (tuned)" if tuned_params else f"{best} (all {len(X_train):,} training rows)"
        final_row = {"Model": label, **metrics, f"{main} on training rows": train_score,
                     "Training time (s)": np.nan}
        leaderboard = pd.concat([pd.DataFrame([final_row]), leaderboard], ignore_index=True)

    report(step / steps, "Measuring which columns matter...")
    rows = _sample(len(X_test), IMPORTANCE_ROWS)
    importance = permutation_importance(
        final, X_test.iloc[rows], y_test[rows], scoring=SCORING[task],
        n_repeats=max(1, min(3, IMPORTANCE_SHUFFLES // X_test.shape[1])), random_state=0, n_jobs=1,
    )
    importance = (
        pd.DataFrame({"Column": list(X_test.columns), "Importance": importance.importances_mean,
                      "Spread": importance.importances_std})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    test_frame = data.loc[X_test.index, list(features)].copy()
    actual = codec.decode(y_test) if classes else y_test
    predicted = codec.decode(pred) if classes else pred
    test_frame.insert(0, "Actual", actual)
    test_frame.insert(1, "Predicted", predicted)
    if classes:
        test_frame.insert(2, "Confidence", proba.max(axis=1))

    report(1.0, "Done.")
    return TrainingResult(
        task=task,
        target=target,
        plan=plan,
        model_name=best,
        pipeline=final,
        leaderboard=leaderboard,
        metrics=metrics,
        baseline=baseline,
        train_score=train_score,
        test_score=test_score,
        diagnosis=regulator.diagnose(
            train_score, test_score, baseline[main],
            min_score=regulator.NO_SIGNAL_R2 if task == "regression" else -np.inf,
        ),
        test_frame=test_frame,
        importance=importance,
        classes=classes,
        test_proba=proba,
        tuned_params=tuned_params,
        n_train=len(X_train),
        n_test=len(X_test),
        n_dropped=n_dropped,
        compared_on=len(pick),
        seconds=time.perf_counter() - started,
        notes=notes,
    )


# ── Automatic settings ───────────────────────────────────────────────────────
# words in a column's name that suggest it's the thing to predict: strong ones
# are almost always outcomes; weak ones (a passenger's class, a rating) often
# are, but are also used as inputs
TARGET_WORDS = {
    "target", "label", "outcome", "result", "y", "survived", "churn", "churned", "default", "fraud",
    "price", "sales", "revenue", "profit", "salary", "income", "species", "diagnosis", "response",
    "converted", "purchased", "approved", "attrition", "sentiment", "won", "clicked", "readmitted",
}
WEAK_TARGET_WORDS = {
    "class", "score", "rating", "grade", "quality", "status", "cost", "amount", "total", "demand", "risk",
}
AUTO_TUNE_MAX_ROWS = 50_000  # above this, auto mode doesn't tune (it would take minutes)
AUTO_KNN_MAX_ROWS = 50_000  # k-nearest neighbours is slow to predict and rarely best on big data...
AUTO_KNN_MAX_FEATURES = 30  # ...or with many columns, where "nearest" means little
AUTO_BALANCE_RATIO = 0.25  # balance the classes when the rarest is under a quarter of the commonest


def _name_words(name):
    return set(re.split(r"[^a-z0-9]+", str(name).lower())) - {""}


def suggest_targets(df, limit=3):
    """Columns that look like something to predict, best first: a list of
    (column, reason). Skips IDs, dates, free text and near-empty columns;
    favours names like "price" or "churn", and the last column."""
    found = []
    last = df.columns[-1] if len(df.columns) else None
    for position, col in enumerate(df.columns):
        s = df[col]
        known = s.dropna()
        if len(known) < MIN_ROWS or known.nunique() < 2 or s.isna().mean() > 0.5:
            continue
        if looks_like_id(s, col) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not pd.api.types.is_numeric_dtype(s) and looks_like_dates(s):
            continue
        task = detect_task(s)
        n_unique = int(known.nunique())
        if task == "classification":
            if n_unique > MAX_CLASSES:
                continue  # free text or an ID-like code
            if known.value_counts(normalize=True).iloc[0] > 0.98:
                continue  # almost always the same value
            what = "yes / no" if n_unique == 2 else f"{n_unique} categories"
            points = 1.5 if n_unique <= 10 else 1.0
        else:
            what = "a number"
            points = 1.5
        reasons = []
        words = _name_words(col)
        if words & TARGET_WORDS:
            points += 1.5 if words == {"y"} else 3  # "y" is also a coordinate or a size
            reasons.append("named like an outcome")
        elif words & WEAK_TARGET_WORDS:
            points += 2
            reasons.append("named like an outcome")
        if col == last:
            points += 1
            reasons.append("the last column")
        elif position == 0:
            points += 0.5
            reasons.append("the first column")
        points -= s.isna().mean()
        # ties go to the later column: outcomes usually come after the inputs
        found.append((points, position, col, ", ".join([what] + reasons)))
    found.sort(reverse=True)
    return [(col, reason) for _, _, col, reason in found[:limit]]


SKIP_REASONS = {
    "mostly empty": "mostly empty", "only one value": "a single value", "an ID": "an ID",
    "too many different values": "free text", "give the answer away": "gives the answer away",
}


def _skip_reason(use):
    return next((short for key, short in SKIP_REASONS.items() if key in use), "not usable")


def auto_settings(df, target, plan=None):
    """The settings auto mode trains with, and why: a dict with task,
    features, models, test_size, tune, balance and reasons (plain-English
    lines, one per choice)."""
    if plan is None:
        plan = plan_features(df, target)
    task = detect_task(df[target])
    features = plan.index[plan["Default"]].tolist()
    n_rows = int(df[target].notna().sum())
    reasons = []

    if task == "classification":
        counts = df[target].value_counts()
        reasons.append(f"**Classification**: {target} has {len(counts):,} different values, so the model "
                       "predicts which one a row has.")
    else:
        reasons.append(f"**Regression**: {target} holds numbers with many different values, so the model "
                       "predicts a number.")

    skipped = plan.index[~plan["Default"]].tolist()
    line = f"**{len(features)} of {len(plan)} columns** to learn from"
    if skipped:
        why = [f"{col} ({_skip_reason(plan.loc[col, 'Use'])})" for col in skipped[:4]]
        line += "; left out " + ", ".join(why) + (f" and {len(skipped) - 4} more" if len(skipped) > 4 else "")
    reasons.append(line + ".")

    models = list(MODELS[task])
    knn = "k-nearest neighbours"
    if n_rows > AUTO_KNN_MAX_ROWS or len(features) > AUTO_KNN_MAX_FEATURES:
        models.remove(knn)
        why = f"{n_rows:,} rows" if n_rows > AUTO_KNN_MAX_ROWS else f"{len(features)} columns"
        reasons.append(f"**{len(models)} models** compared; k-nearest neighbours is left out, as it's slow and "
                       f"rarely the best with {why}.")
    else:
        reasons.append(f"**All {len(models)} models** compared, from a simple straight-line model to "
                       "gradient boosting.")

    if n_rows < 500:
        test_size = 0.25
    elif n_rows < 5_000:
        test_size = 0.2
    elif n_rows < 50_000:
        test_size = 0.15
    else:
        test_size = 0.1
    reasons.append(f"**{test_size:.0%} of the rows** held back for testing "
                   f"({math.ceil(n_rows * test_size):,} rows: enough to trust the scores, leaving the rest to learn from).")

    tune = n_rows <= AUTO_TUNE_MAX_ROWS
    reasons.append("**The best model is tuned** (its settings searched with cross-validation)."
                   if tune else f"**No tuning**: with {n_rows:,} rows it would take minutes for a small gain.")

    balance = False
    if task == "classification":
        counts = df[target].value_counts()
        balance = bool(counts.iloc[-1] < AUTO_BALANCE_RATIO * counts.iloc[0])
        if balance:
            reasons.append(f"**Classes balanced**: the rarest value ({counts.index[-1]}, {counts.iloc[-1]:,} rows) "
                           f"is much rarer than the commonest ({counts.index[0]}, {counts.iloc[0]:,} rows), so "
                           "rare ones are given more weight. Models are ranked by F1 (macro), which counts "
                           "every class equally.")
    return {"task": task, "features": features, "models": models, "test_size": test_size,
            "tune": tune, "balance": balance, "reasons": reasons}


# ── Prediction ───────────────────────────────────────────────────────────────
def predict(result, new_df):
    """Predictions for new rows: a DataFrame with "Prediction" (and, for
    classification, "Confidence" and one probability column per class).
    Missing feature columns are treated as missing values."""
    X = prepare_features(new_df, result.plan)
    pred = result.pipeline.predict(X)
    out = pd.DataFrame(index=new_df.index)
    if result.task == "regression":
        out["Prediction"] = pred
        return out
    proba = _full_proba(result.pipeline, result.pipeline.predict_proba(X), len(result.classes))
    out["Prediction"] = np.asarray(result.classes, dtype=object)[pred]
    out["Confidence"] = proba.max(axis=1)
    for i, label in enumerate(result.classes):
        out[f"P({label})"] = proba[:, i]
    return out


EXPLAIN_BACKGROUND = 100  # rows the explanation compares against
EXPLAIN_MAX_ROWS = 8_000  # rows scored per explanation (permutations x (columns + 1))


def explain(result, row, background=None, permutations=None):
    """How much each feature column pushed one prediction up or down.

    Shapley values, estimated by sampling: in random column orders, the
    row's values replace a typical row's values one column at a time, and
    each column is credited with the change in the prediction when it's
    swapped in. Typical rows come from the test rows (or `background`).

    Returns (table, base, value, unit): table has Column, Value and Effect
    (the change it caused), largest first; base is the average prediction
    for the typical rows and value the row's prediction, so base + the sum
    of the effects = value. For classification the prediction is the
    probability (0-1) of the row's predicted class.
    """
    columns = list(result.plan.index)
    x = prepare_features(row.iloc[[0]], result.plan)
    if background is None:
        background = result.test_frame
    bg = prepare_features(background, result.plan)
    bg = bg.iloc[_sample(len(bg), EXPLAIN_BACKGROUND)].reset_index(drop=True)
    m = len(columns)
    if permutations is None:
        permutations = int(max(20, min(200, EXPLAIN_MAX_ROWS // (m + 1))))
    rng = np.random.default_rng(0)
    orders = np.array([rng.permutation(m) for _ in range(permutations)])  # (P, m)
    rank = np.argsort(orders, axis=1)  # rank[p, j]: step at which column j is swapped in
    starts = rng.integers(0, len(bg), permutations)

    # hybrid rows: for permutation p and step k, columns ranked below k have the row's values
    p_idx = np.repeat(np.arange(permutations), m + 1)
    k_idx = np.tile(np.arange(m + 1), permutations)
    hybrid = bg.iloc[starts[p_idx]].reset_index(drop=True)
    for j, col in enumerate(columns):
        use_row = rank[p_idx, j] < k_idx
        if use_row.any():
            column = hybrid[col].astype(object)
            column[use_row] = x[col].iloc[0]
            hybrid[col] = pd.Series(column, index=hybrid.index).infer_objects()

    if result.task == "classification":
        label = int(result.pipeline.predict(x)[0])
        proba = _full_proba(result.pipeline, result.pipeline.predict_proba(hybrid), len(result.classes))
        f = proba[:, label]
        value = float(_full_proba(result.pipeline, result.pipeline.predict_proba(x), len(result.classes))[0, label])
        unit = f"probability of {result.classes[label]}"
    else:
        f = result.pipeline.predict(hybrid).astype(float)
        value = float(result.pipeline.predict(x)[0])
        unit = result.target
    f = f.reshape(permutations, m + 1)
    steps = np.diff(f, axis=1)  # (P, m): the change at each step
    effects = np.zeros(m)
    for p in range(permutations):
        effects[orders[p]] += steps[p]
    effects /= permutations
    base = float(f[:, 0].mean())
    # sampling leaves a small gap: share it out so the effects add up exactly
    gap = value - base - effects.sum()
    if np.abs(effects).sum() > 0:
        effects += gap * np.abs(effects) / np.abs(effects).sum()
    table = pd.DataFrame({
        "Column": columns,
        "Value": [row.iloc[0][c] if c in row.columns else np.nan for c in columns],
        "Effect": effects,
    })
    table = table.reindex(table["Effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return table, base, value, unit


def per_class_scores(result):
    """Precision, recall and F1 for each class on the test rows."""
    from sklearn.metrics import precision_recall_fscore_support

    actual = result.test_frame["Actual"].astype(str)
    predicted = result.test_frame["Predicted"].astype(str)
    labels = [str(c) for c in result.classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0
    )
    table = pd.DataFrame(
        {"Class": labels, "Test rows": support, "Precision": precision, "Recall": recall, "F1": f1}
    )
    return table[table["Test rows"] > 0].sort_values("Test rows", ascending=False).reset_index(drop=True)


def missing_columns(result, new_df):
    return [c for c in result.plan.index if c not in new_df.columns]
