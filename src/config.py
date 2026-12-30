"""Central configuration: paths, column groups, and the business cost model.

The cost constants at the bottom are the most important lines in this project.
A churn model is not judged by accuracy - it is judged by whether acting on it
makes money, and that depends entirely on what a mistake costs.
"""

from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "telco_churn.csv"
PROCESSED_CSV = DATA_DIR / "processed" / "telco_clean.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
FIGURE_DIR = ROOT / "reports" / "figures"

# --- reproducibility -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET = "churn"
POSITIVE_LABEL = 1  # 1 = the customer churned

# --- feature groups --------------------------------------------------------
NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "avg_monthly_spend",
    "spend_trend",
    "num_addon_services",
]

BINARY_FEATURES = [
    "senior_citizen",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "paperless_billing",
]

CATEGORICAL_FEATURES = [
    "internet_service",
    "contract",
    "payment_method",
]

FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# `gender` is deliberately excluded. It carries no signal here (churn is 26.9%
# for women and 26.2% for men) and building a protected attribute into a model
# that decides who receives a discount is a fairness problem with no upside.
# The notebook shows the check that justifies dropping it.
EXCLUDED_FEATURES = ["customerID", "gender"]

# --- the business cost model ----------------------------------------------
# Everything about threshold selection follows from these three numbers.
#
# CUSTOMER_LIFETIME_VALUE  what the company loses when a customer leaves
# RETENTION_OFFER_COST     what the discount costs, paid for every customer we
#                          contact - including the ones who were never leaving
# RETENTION_SUCCESS_RATE   the fraction of genuine churners the offer saves;
#                          contacting someone is not the same as keeping them
#
# Ratios matter more than absolute values: a missed churner costs roughly 30x a
# wasted offer, which is why the optimal threshold lands far below 0.5.
CUSTOMER_LIFETIME_VALUE = 1500.0
RETENTION_OFFER_COST = 50.0
RETENTION_SUCCESS_RATE = 0.35

# Yes/No columns that also carry a third "not applicable" level, e.g.
# "No internet service". That level is not extra information - it is already
# encoded by internet_service == "No" - so it is folded into "No" to avoid
# handing the model the same fact twice.
NOT_APPLICABLE_LEVELS = ("No internet service", "No phone service")

# The optional extras a customer can bolt onto a line. Counted into
# `num_addon_services`: the more of these a customer uses, the more painful
# switching provider becomes.
ADDON_SERVICES = (
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
)
