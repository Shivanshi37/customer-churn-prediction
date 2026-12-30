"""Streamlit front end for the churn model.

    streamlit run app/streamlit_app.py

Two tabs, matching the two ways the model gets used:

* **Single customer** - the account-manager view. One customer, their churn
  probability, and what is driving it.
* **Campaign planner** - the marketing view. Move the threshold and watch the
  contact list, the spend and the net value change. This is the tab that makes
  the point that a threshold is a business decision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CUSTOMER_LIFETIME_VALUE,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RETENTION_OFFER_COST,
    RETENTION_SUCCESS_RATE,
    TARGET,
)
from src.data import load_clean
from src.evaluate import campaign_value, threshold_sweep

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def get_bundle():
    """Load the trained pipeline. Returns ``(model, error_message)``.

    A pickled scikit-learn pipeline is tied to the library version that wrote
    it: loading a 1.5-era artifact under 1.7 dies on a private class that no
    longer exists, and the raw AttributeError says nothing useful. Translating
    it into the actual instruction - retrain in this environment - is the
    difference between a confusing stack trace and a fixable problem.
    """
    if not MODEL_PATH.exists():
        return None, "No trained model found. Run `python main.py train --tune` first."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, (
            f"**Could not load the saved model** — `{type(exc).__name__}: {exc}`\n\n"
            f"This almost always means the model was trained with a different "
            f"scikit-learn version than the one running now "
            f"(**{sklearn.__version__}**). Retrain in *this* environment:\n\n"
            "```bash\npython main.py train --tune\n```"
        )


@st.cache_data
def get_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_clean()


bundle, model_error = get_bundle()
if bundle is None:
    st.error(model_error)
    st.stop()

model = bundle["pipeline"]
default_threshold = bundle["threshold"]
metrics = get_metrics()
data = get_data()

# Loaded fine, but a version drift is still worth flagging: pickles can load
# under a nearby version and behave subtly differently rather than failing loudly.
_trained_with = metrics.get("sklearn_version")
if _trained_with and _trained_with != sklearn.__version__:
    st.warning(
        f"This model was trained with scikit-learn {_trained_with} but "
        f"{sklearn.__version__} is running. Predictions may differ from the "
        "reported scores — retrain with `python main.py train --tune`."
    )


st.title("📉 Customer Churn Predictor")
st.caption(
    "Predicts which telecom customers are about to leave, and turns that "
    "prediction into a retention campaign with a defensible budget."
)

if metrics:
    tuned = metrics.get("test_tuned_threshold", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", metrics.get("label", "-"))
    c2.metric("PR-AUC", f"{tuned.get('pr_auc', 0):.3f}", help="No-skill baseline is 0.265")
    c3.metric("Churners caught", f"{tuned.get('recall', 0):.0%}")
    c4.metric(
        "Value vs 0.5 threshold",
        f"+${metrics.get('campaign_uplift', 0):,.0f}",
        help="Extra profit from tuning the threshold instead of using predict()'s default",
    )

single, campaign = st.tabs(["Single customer", "Campaign planner"])

# --------------------------------------------------------------------------
with single:
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0, 0.5)
        total_charges = st.number_input(
            "Total charges to date ($)",
            0.0, 9000.0,
            float(round(monthly_charges * max(tenure, 1), 2)),
            step=50.0,
        )
        paperless_billing = st.checkbox("Paperless billing", value=True)

    with right:
        st.subheader("Services")
        internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        has_net = internet_service != "No"
        phone_service = st.checkbox("Phone service", value=True)
        multiple_lines = st.checkbox("Multiple lines", value=False, disabled=not phone_service)

        st.caption("Add-ons" + ("" if has_net else " (require internet)"))
        a1, a2 = st.columns(2)
        online_security = a1.checkbox("Online security", value=False, disabled=not has_net)
        online_backup = a1.checkbox("Online backup", value=False, disabled=not has_net)
        device_protection = a1.checkbox("Device protection", value=False, disabled=not has_net)
        tech_support = a2.checkbox("Tech support", value=False, disabled=not has_net)
        streaming_tv = a2.checkbox("Streaming TV", value=False, disabled=not has_net)
        streaming_movies = a2.checkbox("Streaming movies", value=False, disabled=not has_net)

        st.subheader("Demographics")
        d1, d2, d3 = st.columns(3)
        senior_citizen = d1.checkbox("Senior citizen")
        partner = d2.checkbox("Has partner")
        dependents = d3.checkbox("Has dependents")

    # Mirrors src/data.add_features exactly - see that module for the reasoning.
    avg_monthly_spend = total_charges / tenure if tenure > 0 else monthly_charges
    addons = [
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies,
    ]
    row = pd.DataFrame(
        [
            {
                "tenure": tenure,
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "avg_monthly_spend": avg_monthly_spend,
                "spend_trend": monthly_charges / avg_monthly_spend if avg_monthly_spend else 1.0,
                "num_addon_services": int(sum(bool(a) and has_net for a in addons)),
                "senior_citizen": int(senior_citizen),
                "partner": int(partner),
                "dependents": int(dependents),
                "phone_service": int(phone_service),
                "multiple_lines": int(multiple_lines and phone_service),
                "online_security": int(online_security and has_net),
                "online_backup": int(online_backup and has_net),
                "device_protection": int(device_protection and has_net),
                "tech_support": int(tech_support and has_net),
                "streaming_tv": int(streaming_tv and has_net),
                "streaming_movies": int(streaming_movies and has_net),
                "paperless_billing": int(paperless_billing),
                "internet_service": internet_service,
                "contract": contract,
                "payment_method": payment_method,
            }
        ]
    )[FEATURES]

    prob = float(model.predict_proba(row)[0, 1])

    st.divider()
    r1, r2, r3 = st.columns([1, 1, 2])
    r1.metric("Churn probability", f"{prob:.1%}")
    at_risk = prob >= default_threshold
    r2.metric("Action", "Contact" if at_risk else "No action")
    r3.progress(min(prob, 1.0), text=f"decision threshold is {default_threshold:.0%}")

    if at_risk:
        ev = RETENTION_SUCCESS_RATE * CUSTOMER_LIFETIME_VALUE * prob - RETENTION_OFFER_COST
        st.success(
            f"Flagged for retention. Expected value of making the offer: **${ev:,.0f}** "
            f"(a ${RETENTION_OFFER_COST:.0f} offer, saving a "
            f"${CUSTOMER_LIFETIME_VALUE:,.0f} customer {RETENTION_SUCCESS_RATE:.0%} of the time)."
        )
    else:
        st.info("Below the threshold - not worth a retention offer at current costs.")

    with st.expander("Why this customer?"):
        # Compare against the two population churn rates the customer sits in.
        # A single probability is hard to judge; the comparison makes it concrete.
        peers = data[data["contract"] == contract]
        st.write(
            f"- Base churn rate across all customers: **{data[TARGET].mean():.1%}**\n"
            f"- Among *{contract}* customers: **{peers[TARGET].mean():.1%}**\n"
            f"- Among customers with tenure under 12 months: "
            f"**{data[data['tenure'] < 12][TARGET].mean():.1%}**"
        )
        st.caption(
            "Contract type and tenure dominate this dataset: a month-to-month "
            "customer in their first year is the classic at-risk profile."
        )
        st.dataframe(row.T.rename(columns={0: "value"}).astype(str), width="stretch")

# --------------------------------------------------------------------------
with campaign:
    st.subheader("What threshold should the campaign use?")
    st.caption(
        "Every customer above the threshold gets a retention offer. Lower it and "
        "you catch more churners but waste more offers on people who were staying."
    )

    sweep_records = metrics.get("threshold_sweep")
    if not sweep_records:
        st.warning("Run training to generate the threshold sweep.")
    else:
        sweep = pd.DataFrame(sweep_records)
        chosen = st.slider(
            "Decision threshold", 0.05, 0.95, float(default_threshold), 0.01,
            help=f"Training picked {default_threshold:.2f} by maximising net value.",
        )
        nearest = sweep.iloc[(sweep["threshold"] - chosen).abs().idxmin()]
        best = sweep.loc[sweep["net_value"].idxmax()]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Customers contacted", f"{int(nearest['customers_contacted']):,}")
        m2.metric("Churners caught", f"{nearest['recall']:.0%}")
        m3.metric("Offers that were wasted", f"{1 - nearest['precision']:.0%}")
        m4.metric(
            "Net campaign value",
            f"${nearest['net_value']:,.0f}",
            delta=f"{nearest['net_value'] - best['net_value']:,.0f} vs best",
        )

        st.line_chart(
            sweep.set_index("threshold")[["net_value"]],
            height=260, width="stretch",
        )
        st.caption(
            f"Net value peaks at a threshold of **{best['threshold']:.2f}**. "
            "The curve is flat near the top and falls away sharply on the right - "
            "so erring towards contacting too many people is the cheaper mistake."
        )

        st.line_chart(
            sweep.set_index("threshold")[["precision", "recall", "f1"]],
            height=260, width="stretch",
        )
        st.caption(
            "Note that the F1-optimal threshold and the value-optimal threshold "
            "are not the same point. F1 treats a wasted offer and a lost customer "
            "as equally bad; the finance team does not."
        )
