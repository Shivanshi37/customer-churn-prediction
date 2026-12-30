"""Loading, cleaning and feature engineering for the Telco churn dataset.

The dataset is small and tidy-looking, which is what makes it a good exercise:
the traps are semantic rather than structural. Nothing here raises an
exception if you get it wrong - you just end up with a worse model and no idea
why.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    ADDON_SERVICES,
    BINARY_FEATURES,
    NOT_APPLICABLE_LEVELS,
    RANDOM_STATE,
    RAW_CSV,
    TARGET,
)


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV exactly as published, with no transformation."""
    return pd.read_csv(path)


def _to_snake(name: str) -> str:
    """`MonthlyCharges` -> `monthly_charges`, `customerID` -> `customer_id`."""
    out = []
    for i, ch in enumerate(name):
        if ch.isupper() and i and not name[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw export into a modelling table.

    Four decisions here are worth defending in a review:

    1. ``TotalCharges`` is stored as text and 11 rows are blank. Every one of
       those customers has ``tenure == 0`` - they signed up and have not been
       billed yet. So the correct value is 0, not the column median. Imputing
       the median would invent $1,400 of history for a customer who joined
       yesterday, and tenure-0 customers are exactly the group a churn model
       needs to reason about honestly.
    2. "No internet service" is folded into "No". It is not a third state; it
       restates ``internet_service == "No"``. Leaving it in gives the model the
       same fact eleven times over.
    3. ``gender`` is dropped - see EXCLUDED_FEATURES in config.
    4. The target becomes an integer 1/0 with churn as the positive class,
       because every metric that matters here (recall, precision, PR-AUC) is
       defined with respect to the minority class.
    """
    df = df.copy()
    df.columns = [_to_snake(c) for c in df.columns]

    # Stored as text because of the blanks; coerce, then fill by meaning.
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    new_customers = df["tenure"] == 0
    df.loc[new_customers & df["total_charges"].isna(), "total_charges"] = 0.0

    # Collapse the redundant "not applicable" levels to plain "No".
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].replace(dict.fromkeys(NOT_APPLICABLE_LEVELS, "No"))

    # Yes/No -> 1/0 for the binary block, so it needs no encoder at all.
    for col in BINARY_FEATURES:
        if col in df.columns and df[col].dtype == object:
            df[col] = (df[col] == "Yes").astype(int)

    df[TARGET] = (df["churn"] == "Yes").astype(int) if df["churn"].dtype == object else df["churn"]

    return add_features(df).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the three engineered features.

    Each encodes something a human account manager would notice but no single
    raw column states.
    """
    df = df.copy()

    # What the customer has actually paid per month over their whole life,
    # which differs from their current bill whenever they have changed plan.
    # tenure 0 would divide by zero; those customers have paid nothing yet, so
    # their current monthly charge is the only sensible stand-in.
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["total_charges"] / df["tenure"].replace(0, np.nan),
        df["monthly_charges"],
    )

    # Above 1 means the current bill is higher than the historical average -
    # a recent upsell or price rise, and a plausible reason to start shopping
    # around. This is the strongest of the three engineered features.
    df["spend_trend"] = df["monthly_charges"] / df["avg_monthly_spend"].replace(0, np.nan)
    df["spend_trend"] = df["spend_trend"].fillna(1.0)

    # How embedded the customer is in the product. One line and nothing else is
    # trivial to cancel; six add-ons is a migration project.
    df["num_addon_services"] = df[list(ADDON_SERVICES)].sum(axis=1)

    return df


def load_clean(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw file and clean it in one call."""
    return clean(load_raw(path))


def train_test_split_df(df: pd.DataFrame, test_size: float, random_state: int = RANDOM_STATE):
    """Split into X/y train and test frames, stratified on the target.

    Stratifying is not optional with a 26.5% positive rate: an unlucky random
    split can shift the test-set churn rate by several points, which moves
    precision and recall enough to make model comparison meaningless.
    """
    from sklearn.model_selection import train_test_split

    from .config import FEATURES

    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
