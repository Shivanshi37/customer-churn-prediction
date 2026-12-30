"""Tests for the parts of the pipeline that fail silently.

The tests worth writing for an ML project are the ones that catch a wrong
number, not a crash: a leaked threshold, a mis-imputed column, a probability
that stopped being a probability.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATEGORICAL_FEATURES,
    CUSTOMER_LIFETIME_VALUE,
    EXCLUDED_FEATURES,
    FEATURES,
    RETENTION_OFFER_COST,
    RETENTION_SUCCESS_RATE,
    TARGET,
)
from src.data import add_features, clean, load_raw
from src.evaluate import campaign_value, classification_metrics, optimal_threshold
from src.models import build_model


@pytest.fixture(scope="module")
def cleaned():
    return clean(load_raw())


# --- cleaning contract -----------------------------------------------------


def test_blank_total_charges_become_zero_not_median(cleaned):
    """All 11 blanks belong to tenure-0 customers who have never been billed.

    Median-imputing them would invent ~$1,400 of payment history for someone
    who joined yesterday - and tenure-0 customers are precisely the group a
    churn model must reason about correctly.
    """
    new_customers = cleaned[cleaned["tenure"] == 0]
    assert len(new_customers) == 11
    assert (new_customers["total_charges"] == 0).all()
    assert cleaned["total_charges"].notna().all()


def test_not_applicable_levels_are_collapsed(cleaned):
    """'No internet service' restates internet_service == 'No'."""
    for col in ["online_security", "tech_support", "streaming_tv", "multiple_lines"]:
        assert set(cleaned[col].unique()) <= {0, 1}, f"{col} still has a third level"


def test_target_is_binary_with_churn_positive(cleaned):
    assert set(cleaned[TARGET].unique()) == {0, 1}
    assert cleaned[TARGET].mean() == pytest.approx(0.2654, abs=0.001)


def test_protected_attribute_is_excluded():
    """gender must not reach the model - it decides who gets a discount."""
    assert "gender" in EXCLUDED_FEATURES
    assert "gender" not in FEATURES


def test_no_missing_values_reach_the_model(cleaned):
    assert cleaned[FEATURES].isna().sum().sum() == 0


def test_engineered_features_survive_zero_tenure():
    """tenure == 0 is a division by zero in two of the three derived features."""
    df = pd.DataFrame(
        {
            "tenure": [0, 12],
            "monthly_charges": [50.0, 80.0],
            "total_charges": [0.0, 900.0],
            "online_security": [0, 1],
            "online_backup": [0, 1],
            "device_protection": [0, 0],
            "tech_support": [0, 1],
            "streaming_tv": [0, 0],
            "streaming_movies": [0, 0],
        }
    )
    out = add_features(df)
    assert np.isfinite(out["avg_monthly_spend"]).all()
    assert np.isfinite(out["spend_trend"]).all()
    assert out.loc[0, "avg_monthly_spend"] == 50.0  # falls back to current bill
    assert out.loc[1, "num_addon_services"] == 3


# --- the cost model --------------------------------------------------------


def test_campaign_value_matches_the_stated_accounting():
    """Hand-computed check of the arithmetic in the module docstring."""
    y_true = np.array([1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.2, 0.1])  # thr 0.5 -> 2 TP, 1 FP

    v = campaign_value(y_true, y_prob, 0.5)
    assert (v["tp"], v["fp"], v["fn"], v["tn"]) == (2, 1, 0, 2)

    expected = 2 * (RETENTION_SUCCESS_RATE * CUSTOMER_LIFETIME_VALUE - RETENTION_OFFER_COST)
    expected -= 1 * RETENTION_OFFER_COST
    assert v["net_value"] == pytest.approx(expected)


def test_optimal_threshold_is_below_the_default():
    """With a missed churner costing ~30x a wasted offer, 0.5 is far too strict.

    This is the project's central claim, so it gets a test.
    """
    df = clean(load_raw())
    model = build_model("logreg").fit(df[FEATURES], df[TARGET])
    prob = model.predict_proba(df[FEATURES])[:, 1]

    threshold = optimal_threshold(df[TARGET], prob, objective="value")
    assert 0.0 < threshold < 0.5

    tuned = campaign_value(df[TARGET], prob, threshold)["net_value"]
    default = campaign_value(df[TARGET], prob, 0.5)["net_value"]
    assert tuned >= default


def test_value_and_f1_thresholds_disagree():
    """F1 weights the two errors equally; the business does not.

    If these ever coincide, the cost model has stopped doing anything.
    """
    df = clean(load_raw())
    model = build_model("logreg").fit(df[FEATURES], df[TARGET])
    prob = model.predict_proba(df[FEATURES])[:, 1]

    assert optimal_threshold(df[TARGET], prob, "value") != optimal_threshold(
        df[TARGET], prob, "f1"
    )


# --- modelling -------------------------------------------------------------


def test_probabilities_are_valid():
    df = clean(load_raw()).head(1500)
    model = build_model("logreg").fit(df[FEATURES], df[TARGET])
    prob = model.predict_proba(df[FEATURES])[:, 1]
    assert ((prob >= 0) & (prob <= 1)).all()


def test_unseen_category_does_not_crash_prediction():
    """A new payment method must degrade gracefully at serving time."""
    df = clean(load_raw()).head(1500)
    model = build_model("logreg").fit(df[FEATURES], df[TARGET])

    row = df[FEATURES].head(1).copy()
    row[CATEGORICAL_FEATURES[-1]] = "Cryptocurrency"
    assert np.isfinite(model.predict_proba(row)).all()


def test_baseline_accuracy_is_the_number_to_beat():
    """The always-say-no model scores 73.5%, so accuracy alone proves nothing."""
    df = clean(load_raw())
    always_stay = np.zeros(len(df))
    m = classification_metrics(df[TARGET], always_stay, 0.5)
    assert m["accuracy"] == pytest.approx(0.7346, abs=0.001)
    assert m["recall"] == 0.0


def test_stratified_split_preserves_churn_rate():
    from src.data import train_test_split_df

    df = clean(load_raw())
    _, _, y_train, y_test = train_test_split_df(df, 0.2)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)
