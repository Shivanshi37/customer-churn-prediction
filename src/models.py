"""The model zoo and their search spaces.

One theme runs through every entry: **how each model is told that churners are
the minority**. Left alone, an accuracy-driven learner discovers that
predicting "nobody churns" is right 73.5% of the time, and stops there.

Two levers are used, and deliberately not a third:

* ``class_weight="balanced"`` (sklearn) and ``scale_pos_weight`` (boosters)
  re-weight the loss so a missed churner hurts ~2.8x as much as a false alarm.
* The decision threshold is tuned afterwards against real costs - see
  ``evaluate.optimal_threshold``. This is the lever that does most of the work,
  and the one beginners skip by leaving ``predict()`` at its 0.5 default.

**SMOTE is not used here.** Synthesising minority rows by interpolating between
customers invents people who do not exist ("0.6 of a fibre connection"), and on
a dataset this size and this mildly imbalanced it reliably trades precision for
recall without improving ranking quality (PR-AUC). Class weights achieve the
same intent without fabricating data. On a 0.2%-positive fraud problem the
trade-off would be worth revisiting.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .features import build_preprocessor

# 5174 non-churners / 1869 churners - the weight the boosters need.
POS_WEIGHT = 5174 / 1869

# A note on n_jobs, which is a real performance trap rather than a detail.
# cross_val_score and RandomizedSearchCV are already given n_jobs=-1, so they
# run one fold per core. If the estimator ALSO asks for every core, the two
# layers multiply: 4 worker processes x 4 threads each = 16 threads competing
# for 4 cores. The result is heavy context switching and a search that runs
# several times slower than a single-threaded one. Parallelism belongs at the
# outer loop, where the work is embarrassingly parallel, so the estimators are
# pinned to one thread here.

MODEL_REGISTRY = {
    "dummy": {
        "estimator": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
        "scale": False,
        "params": {},
        "label": "Baseline (always predict 'no churn')",
    },
    "logreg": {
        "estimator": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "scale": True,
        "params": {
            "model__C": np.logspace(-3, 2, 20),
            "model__penalty": ["l2"],
        },
        "label": "Logistic Regression",
    },
    "rf": {
        "estimator": RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1, class_weight="balanced"
        ),
        "scale": False,
        "params": {
            "model__n_estimators": [300, 500, 800],
            "model__max_depth": [None, 6, 10, 16],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__max_features": ["sqrt", 0.4, 0.7],
        },
        "label": "Random Forest",
    },
    "xgb": {
        "estimator": XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist",
            eval_metric="logloss",
            scale_pos_weight=POS_WEIGHT,
        ),
        "scale": False,
        "params": {
            "model__n_estimators": [300, 500, 800],
            "model__learning_rate": [0.01, 0.03, 0.08],
            "model__max_depth": [2, 3, 4, 6],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 5, 10],
            "model__reg_lambda": [1.0, 3.0, 10.0],
        },
        "label": "XGBoost",
    },
    "lgbm": {
        "estimator": LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
            class_weight="balanced",
        ),
        "scale": False,
        "params": {
            "model__n_estimators": [300, 500, 800],
            "model__learning_rate": [0.01, 0.03, 0.08],
            "model__num_leaves": [7, 15, 31, 63],
            "model__min_child_samples": [10, 30, 60],
            "model__subsample": [0.7, 0.9, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
        },
        "label": "LightGBM",
    },
}


def build_model(name: str) -> Pipeline:
    """Return an unfitted preprocessing + classifier pipeline."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Choose from {sorted(MODEL_REGISTRY)}")

    spec = MODEL_REGISTRY[name]
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=spec["scale"])),
            ("model", spec["estimator"]),
        ]
    )


def param_grid(name: str) -> dict:
    """Search space for ``name``."""
    return dict(MODEL_REGISTRY[name]["params"])
