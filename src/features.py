"""The preprocessing half of the pipeline.

As in any supervised project, every step that *learns* a statistic - the
scaler's mean, the encoder's category list - lives inside a transformer so
cross-validation refits it per fold. Fitting a scaler on the full dataset
before splitting is silent leakage: the score improves and the model does not.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Assemble the column-wise preprocessing.

    Parameters
    ----------
    scale_numeric:
        Standardise the numeric columns. Logistic regression needs it twice
        over - once because L2 regularisation would otherwise penalise
        `total_charges` (range 0-8,685) far harder than `spend_trend` (range
        0.64-1.45), and once because the solver converges slowly on unscaled
        inputs. Tree models split on rank order and do not care.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    numeric = Pipeline(numeric_steps)

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # drop=None keeps every level: tree models gain nothing from
            # dropping one, and the interpretability plots read better when
            # "Contract = Two year" exists as its own named column.
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            # Already 1/0 from clean() - nothing to learn, so pass them through.
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
