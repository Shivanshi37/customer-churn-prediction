# 📉 Telecom Customer Churn Prediction

**A supervised classification project** — predicting which telecom customers are
about to leave, and turning that prediction into a **retention campaign with a
defensible budget**.

| | |
|---|---|
| **Task** | Binary classification (26.5% positive — imbalanced) |
| **Best model** | Logistic Regression (`C=0.127`), tuned with `RandomizedSearchCV` |
| **Test PR-AUC** | **0.634** (no-skill floor: 0.265) |
| **Test ROC-AUC** | **0.841** |
| **Churners caught** | **96.8%** at the cost-optimal threshold |
| **Business impact** | **+$16,850** on 1,409 customers vs. the default 0.5 threshold |

![Threshold analysis](reports/figures/threshold_analysis.png)

---

## The one-sentence version

> The model was the easy part. **The value was in the threshold** — moving it
> from scikit-learn's default 0.5 to a cost-optimal 0.18 was worth more than the
> difference between logistic regression and a tuned gradient booster.

---

## Quickstart

```bash
pip install -r requirements.txt

python main.py train --tune   # train, tune, pick the threshold, evaluate
python main.py test           # 13 tests
python main.py app            # single-customer scoring + campaign planner
python main.py data           # regenerate data/processed/
```

`main.py` is a thin pass-through, so `python main.py train --tune --objective f1`
and `python -m src.train --tune --objective f1` are equivalent.

---

## The problem, and the trap in it

7,043 customers. 1,869 of them churned — **26.5%**.

That imbalance is the defining property of the problem, and it sets a trap
immediately:

> **A model that predicts "nobody churns" is 73.5% accurate — and worth exactly
> nothing.** It never identifies a single customer to save.

Everything downstream follows from that number:

| Metric | Why it is used here |
|---|---|
| **PR-AUC** ✅ | The honest headline. Its no-skill floor is the 26.5% churn rate. |
| ROC-AUC | Reported, but flattered by the large, easy negative class. |
| Recall / Precision | Always quoted **with the threshold** — they describe the *decision*, not the model. |
| Accuracy | Reported only to be argued with, against its 73.5% floor. |
| Brier score | Are the probabilities *meaningful*, or only correctly ordered? |

---

## Two data traps that fail silently

**1. `TotalCharges` is text, and 11 rows are blank — but they are not missing.**

```python
pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(median)   # ❌ wrong
```

Every one of the 11 blanks belongs to a customer with `tenure == 0`. They signed
up and have not been billed yet. Their true total is **0**, not the column median
of ~$1,400. Median-imputing invents fourteen hundred dollars of payment history
for a customer who joined yesterday — and brand-new customers are precisely the
segment a churn model has to reason about correctly.

One line to fix, but only if you looked.

**2. A redundant third category, repeated across six columns.**

`OnlineSecurity` has three values: `Yes`, `No`, `No internet service`. The third
is not a state — it exactly restates `InternetService == "No"` (verified for all
1,526 such customers). **Six columns carry it.** One-hot encoding them as-is
creates six columns encoding the same single fact, adding dimensions and diluting
importance scores without adding one bit of information.

**3. And one deliberate exclusion: `gender`.**

Churn is 26.9% for women and 26.2% for men — a 0.7-point gap, χ² p-value far
above any threshold. **No signal.** So the decision is easy on both grounds:
encoding a protected attribute into a model that decides *who receives a discount*
is a fairness liability for nothing in return. It is recorded in
`config.EXCLUDED_FEATURES` so the choice is visible rather than accidental.

Full documentation in [`data/README.md`](data/README.md).

---

## The core idea: a threshold is a business decision

`model.predict()` uses 0.5 — flag a customer if they are *more likely than not*
to churn. **That is only correct when both mistakes cost the same.** Here they do
not, and it is not close.

The cost model lives in [`src/config.py`](src/config.py) as three editable constants:

```python
CUSTOMER_LIFETIME_VALUE = 1500.0   # what we lose when a customer leaves
RETENTION_OFFER_COST    = 50.0     # paid for EVERYONE we contact
RETENTION_SUCCESS_RATE  = 0.35     # contacting ≠ keeping
```

Which gives the accounting per customer:

| Outcome | Meaning | Value |
|---|---|---:|
| True positive | Real churner, contacted | `0.35 × 1500 − 50` = **+$475** |
| False positive | Loyal customer, discounted for nothing | **−$50** |
| False negative | Churner we never contacted | **$0** (they walk) |
| True negative | Correctly left alone | **$0** |

**A missed churner costs ~9.5× a wasted offer.** So the campaign stays profitable
while it wastes up to nine offers per customer saved — meaning the model should
flag anyone above roughly a **1-in-10** chance of churning, not 1-in-2.

The break-even threshold works out analytically to
`offer_cost / (success_rate × CLV) = 50/525 ≈ 0.095`, and the empirical optimum
lands nearby — a good sign the cost model and the data agree.

### What that is worth

| Strategy | Threshold | Precision | Recall | F1 | Contacted | Missed churners | **Net value** |
|---|---:|---:|---:|---:|---:|---:|---:|
| scikit-learn default | 0.50 | 0.506 | 78.6% | **0.616** | 581 | 80 | $125,300 |
| **Cost-optimal** ✅ | **0.18** | 0.378 | **96.8%** | 0.544 | 958 | **12** | **$142,150** |

**Read that table carefully.** Moving to the tuned threshold *lowers* precision
and *lowers* F1 — by conventional metrics it looks like a worse model. It is the
same model. Only the decision changed, and it changed the way the economics point:
68 more churners caught at $475 each, in exchange for 377 more wasted offers at
$50 each.

Note also that the **F1-optimal threshold (~0.53) is not the value-optimal one**.
F1 weights precision and recall equally; the finance team does not.

![Confusion matrices](reports/figures/confusion_matrices.png)

### No leakage in the threshold

The threshold is chosen on **out-of-fold predictions from the training set**
(`cross_val_predict`), never on test. Picking a threshold on the test set is the
same leak as picking hyperparameters there, and would make the reported value an
optimistic fiction.

---

## Results

5-fold cross-validated PR-AUC on the training set:

| Model | CV PR-AUC |
|---|---:|
| Baseline (always "no churn") | 0.265 |
| XGBoost | 0.614 |
| Random Forest | 0.622 |
| LightGBM | 0.637 |
| **Logistic Regression** ✅ | **0.658** |

![Model comparison](reports/figures/model_comparison.png)

**Logistic regression won** — and that is worth saying out loud rather than
quietly reaching for XGBoost. Churn here is driven by a handful of strong,
largely additive effects (contract type, tenure, internet service), which is
exactly the shape linear models handle well. The simpler model is also far easier
to explain to a stakeholder.

### Handling the imbalance

Two levers, and deliberately **not** a third:

- `class_weight="balanced"` / `scale_pos_weight` — re-weights the loss so a
  missed churner hurts ~2.8× as much as a false alarm.
- **Threshold tuning** — which does most of the work, and is the step beginners
  skip by leaving `predict()` at 0.5.

**SMOTE is not used.** Synthesising minority rows by interpolating between
customers invents people who do not exist ("0.6 of a fibre connection"), and at
this size and this mild an imbalance it reliably trades precision for recall
without improving ranking quality. Class weights achieve the same intent without
fabricating data. On a 0.2%-positive fraud problem the trade-off would be worth
revisiting.

---

## Are the probabilities trustworthy?

The entire cost analysis assumes a predicted 0.30 means "roughly 30 in 100 such
customers churn". That needs checking, not asserting.

![Calibration](reports/figures/calibration.png)

The curve sits near the diagonal, so the threshold analysis rests on solid
ground. One wrinkle: `class_weight="balanced"` deliberately distorts the class
prior, which pushes predicted probabilities upward. It buys better ranking at
some cost to calibration. If the probabilities themselves had to be exact —
quoting customer-level risk to finance — the fix is `CalibratedClassifierCV` on
top. For *choosing a threshold*, where only the ordering and crossing point
matter, this is sufficient.

---

## Explaining individual predictions

![SHAP summary](reports/figures/shap_summary.png)

Feature importance says *which* features matter. A retention team needs to know
*which way* a feature pushes a **specific** customer.

Each dot is one customer; colour is the feature's value. The actionable
statements fall straight out: **a month-to-month contract pushes churn risk up;
long tenure pushes it down; fibre optic pushes it up; having tech support pushes
it down.**

---

## Testing

```bash
pytest tests/ -q   # 13 passed
```

These pin down the things that fail silently:

- blank `TotalCharges` become **0, not the median** — with the tenure-0 reasoning encoded
- the redundant "No internet service" level is collapsed
- `gender` never reaches the model
- `tenure == 0` does not divide by zero in the engineered features
- the campaign arithmetic matches the stated accounting, hand-computed
- **the value-optimal and F1-optimal thresholds disagree** — if they ever coincide, the cost model has stopped doing anything
- the always-say-no baseline really is 73.46% accurate

---

## Project structure

```
├── main.py                       # entry point: train / app / test / data
├── data/
│   ├── raw/telco_churn.csv       # never modified
│   └── README.md                 # every column + every known trap
├── src/
│   ├── config.py                 # paths, features, and THE COST MODEL
│   ├── data.py                   # cleaning + feature engineering
│   ├── features.py               # the ColumnTransformer
│   ├── models.py                 # model zoo + imbalance handling
│   ├── evaluate.py               # metrics, cost model, threshold search, plots
│   └── train.py                  # CLI: python -m src.train --tune
├── notebooks/01_eda_and_modelling.ipynb
├── app/streamlit_app.py          # 2 tabs: score a customer / plan a campaign
├── models/                       # generated: model + threshold + metrics.json
├── reports/figures/              # generated: charts
└── tests/test_pipeline.py
```

The saved artifact is a **dict containing the pipeline *and* its threshold** —
saving the estimator alone would leave the app to guess, and it would guess 0.5.

---

## Engineered features

| Feature | Definition | Reasoning |
|---|---|---|
| `avg_monthly_spend` | `total_charges / tenure` | What they actually paid per month, which diverges from the current bill after a plan change |
| `spend_trend` | `monthly_charges / avg_monthly_spend` | Above 1 = the bill recently went up — a plausible trigger for shopping around |
| `num_addon_services` | count of the 6 optional add-ons | Switching cost: one line is trivial to cancel, six add-ons is a migration project |

---

## Environment and reproducibility

The saved model is a **pickle, and a pickle is tied to the scikit-learn version
that wrote it**. Training under 1.5 and loading under 1.7 does not warn and
degrade — it fails outright:

```
AttributeError: Can't get attribute '_RemainderColsList' on
                sklearn.compose._column_transformer
```

`ColumnTransformer` pickled a reference to a private class that no longer exists
in the newer version. Three things guard against this:

1. `requirements.txt` pins scikit-learn to a minor range rather than `>=`.
2. `models/metrics.json` records the `sklearn_version` and `python_version` each
   artifact was trained with.
3. The Streamlit app catches the load failure and tells you to retrain, instead
   of showing a stack trace — and warns if the model loaded but was built with a
   different version, since a near-miss version can load *and behave subtly
   differently*, which is the more dangerous case.

Always train and serve from the same environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py train --tune
python main.py app
```

---

## Limitations

- **The cost model is assumed, not measured.** CLV, offer cost and success rate
  are plausible placeholders; real values come from finance. The optimal
  threshold moves with them — which is why they are three editable constants
  rather than hard-coded numbers.
- **The 35% success rate is the weakest assumption**, and the one the business
  case is most sensitive to. Only an experiment settles it.
- **A snapshot, not a time series.** No dated events, so this predicts "is this
  customer churn-shaped", not "will they churn next month". A real deployment
  needs a time-based split to avoid look-ahead bias.
- **Correlation, not causation.** Month-to-month customers churn at 43% vs under
  3% for two-year — but contract choice is partly a *consequence* of intent to
  stay, not only a cause of it. The model prioritises who to contact; it does not
  prove what offer will work.

## Next steps

1. **A holdout experiment** — randomly withhold offers from a control group to
   measure the true success rate and turn the assumed cost model into a measured one.
2. **Uplift modelling** instead of churn prediction. The right target is not "who
   will churn" but "whose behaviour the offer will *change*" — some churners are
   unsavable, and some loyal customers are annoyed by being discounted at.
3. **Drift monitoring** — a competitor's price change invalidates this overnight.

---

## License

MIT — see [LICENSE](LICENSE).
