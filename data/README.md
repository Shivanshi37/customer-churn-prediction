# Data

## `raw/telco_churn.csv`

7,043 customers of a fictional Californian telecom company. One row is one
customer at a snapshot in time. Published by IBM as a sample dataset.

**Target:** `Churn` — did the customer leave in the last month?
**Class balance:** 1,869 churned / 5,174 stayed → **26.54% positive.**

| Group | Columns |
|---|---|
| Identity | `customerID` (dropped), `gender` (dropped — see below) |
| Demographics | `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Phone | `PhoneService`, `MultipleLines` |
| Internet | `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

## Known data quality issues

Each is handled in `src/data.py` and covered by a test:

1. **`TotalCharges` is stored as text**, and 11 rows are blank. Every blank
   belongs to a customer with `tenure == 0` — they have signed up but not yet
   been billed. The correct fill is therefore **0, not the column median**.
   Median-imputing invents ~$1,400 of history for a day-old customer, and those
   customers are exactly the group a churn model needs to get right.
2. **Redundant "not applicable" levels.** `OnlineSecurity` has three values:
   `Yes`, `No`, `No internet service`. The third is not a state — it restates
   `InternetService == "No"`. Six columns carry it, so leaving them in hands the
   model the same fact six times over. They are collapsed to `No`.
3. **`gender` is dropped on purpose.** Churn is 26.9% for women and 26.2% for
   men — no usable signal — and building a protected attribute into a model that
   decides who receives a discount is a fairness problem with no upside. The
   notebook shows the check.
4. **Class imbalance.** Not an error, but the defining property of the problem:
   predicting "nobody churns" is 73.5% accurate and completely worthless.

## Engineered features

| Feature | Definition | Why |
|---|---|---|
| `avg_monthly_spend` | `total_charges / tenure` | What they have actually paid per month, which differs from the current bill after any plan change. |
| `spend_trend` | `monthly_charges / avg_monthly_spend` | Above 1 = the bill has recently gone up. A plausible trigger for shopping around. |
| `num_addon_services` | count of the 6 optional add-ons | Switching cost. One line is trivial to cancel; six add-ons is a migration project. |

## Processed data

`processed/` is git-ignored. Regenerate at any time:

```python
from src.data import load_clean
load_clean().to_csv("data/processed/telco_clean.csv", index=False)
```
