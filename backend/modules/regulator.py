# Checking for overfitting and underfitting, and tuning a model's
# hyperparameters (how much it is regularised) when asked.
from dataclasses import dataclass

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

# how far the training score may be above the test score before the model
# is called overfitted (scores are on a 0..1 scale: F1 or R²)
OVERFIT_GAP = 0.10
# a test score this close to the baseline means no useful pattern was found
NO_SIGNAL_MARGIN = 0.02
NO_SIGNAL_R2 = 0.05  # regression: explaining under 5% of the variation is no real pattern
# below this training score (with a small gap), the model is too simple
UNDERFIT_SCORE = 0.60

TUNE_MAX_ROWS = 10_000  # tuning runs on a sample of this many training rows
TUNE_ITERATIONS = 12
TUNE_FOLDS = 3


@dataclass
class Diagnosis:
    status: str  # "good", "overfit", "underfit" or "no_signal"
    title: str
    advice: str


def diagnose(train_score, test_score, baseline_score, min_score=-np.inf):
    """How well a model fits, from its scores on training and test rows.
    min_score: below this test score nothing useful was learned (e.g. R² near 0)."""
    if (
        not np.isfinite(test_score)
        or test_score - baseline_score < NO_SIGNAL_MARGIN
        or test_score < min_score
    ):
        return Diagnosis(
            "no_signal",
            "No better than the baseline",
            "The model hasn't found a pattern that predicts the target. Try other "
            "feature columns, more rows, or check that the target can be predicted "
            "from this data.",
        )
    gap = train_score - test_score
    if gap > OVERFIT_GAP:
        return Diagnosis(
            "overfit",
            "Overfitting",
            f"The model scores {gap:.2f} higher on the rows it learned from than on new "
            "rows, so it has partly memorised the training data. Turn on tuning, use "
            "fewer feature columns, or pick a simpler model.",
        )
    if max(train_score, test_score) < UNDERFIT_SCORE:
        return Diagnosis(
            "underfit",
            "Underfitting",
            "The model scores low even on the rows it learned from, so it is too "
            "simple for this data. Try a more flexible model (random forest or "
            "gradient boosting), turn on tuning, or add feature columns.",
        )
    return Diagnosis(
        "good",
        "Good fit",
        "The model scores about as well on new rows as on the rows it learned from.",
    )


# Search spaces for the tunable models, as parameters of the pipeline step
# called "model". Keys are the model names in modeltrainer.MODELS.
SEARCH_SPACES = {
    "Logistic regression": {"model__C": loguniform(1e-3, 1e2)},
    "Linear regression (ridge)": {"model__alpha": loguniform(1e-3, 1e3)},
    "k-nearest neighbours": {
        "model__n_neighbors": randint(3, 51),
        "model__weights": ["uniform", "distance"],
    },
    "Decision tree": {
        "model__max_depth": [3, 5, 8, 12, 20, None],
        "model__min_samples_leaf": randint(1, 30),
    },
    "Random forest": {
        "model__max_depth": [None, 8, 16, 32],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", 0.5, 1.0],
    },
    "Gradient boosting": {
        "model__learning_rate": loguniform(0.02, 0.3),
        "model__max_leaf_nodes": randint(15, 64),
        "model__min_samples_leaf": randint(10, 60),
        "model__l2_regularization": loguniform(1e-3, 10),
    },
}


def tune(pipeline, model_name, X, y, scoring, cv):
    """Best hyperparameters for the pipeline's model, by a random search with
    cross-validation on (a sample of) the training rows. Returns {} for
    models with nothing to tune, or when no setting beat the defaults."""
    space = SEARCH_SPACES.get(model_name)
    if not space:
        return {}
    if len(X) > TUNE_MAX_ROWS:
        pick = np.random.default_rng(0).choice(len(X), TUNE_MAX_ROWS, replace=False)
        X, y = X.iloc[np.sort(pick)], y[np.sort(pick)]
    if "model__n_neighbors" in space:
        # no more neighbours than rows in a cross-validation training split
        rows = int(len(X) * (cv.get_n_splits() - 1) / cv.get_n_splits())
        space = {**space, "model__n_neighbors": randint(1, max(2, min(51, rows)))}
    search = RandomizedSearchCV(
        pipeline,
        space,
        n_iter=TUNE_ITERATIONS,
        scoring=scoring,
        cv=cv,
        random_state=0,
        n_jobs=-1,
        error_score=np.nan,
        refit=False,
    )
    search.fit(X, y)
    # keep the defaults unless the search found something better
    default = np.nanmean(cross_val_score(pipeline, X, y, scoring=scoring, cv=cv, n_jobs=-1, error_score=np.nan))
    if not np.isfinite(search.best_score_) or search.best_score_ <= default:
        return {}
    return search.best_params_
