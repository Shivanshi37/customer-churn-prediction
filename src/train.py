"""Training entry point.

    python -m src.train                  # compare every model, keep the best
    python -m src.train --model lgbm     # train one
    python -m src.train --tune           # add randomised hyperparameter search
    python -m src.train --objective f1   # tune the threshold for F1 instead of money

Writes the fitted pipeline and its chosen threshold (models/), a metrics JSON,
and the diagnostic figures (reports/figures/).
"""

from __future__ import annotations

import argparse
import sys
import time

import joblib
import numpy as np
import sklearn
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict

from . import config
from .data import load_clean, train_test_split_df
from .evaluate import (
    campaign_value,
    classification_metrics,
    format_metrics,
    optimal_threshold,
    plot_calibration,
    plot_confusion,
    plot_model_comparison,
    plot_roc_and_pr,
    plot_shap_summary,
    plot_threshold_analysis,
    save_metrics,
    threshold_sweep,
)
from .models import MODEL_REGISTRY, build_model, param_grid


def _cv() -> StratifiedKFold:
    """Stratified folds: with 26.5% positives, unstratified folds drift."""
    return StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )


def cross_val_scores(name: str, X, y) -> tuple[float, float]:
    """Mean and standard deviation of PR-AUC across folds.

    PR-AUC rather than accuracy or ROC-AUC: it is the metric that stays honest
    when the positive class is the minority and the positive class is the
    entire point.
    """
    from sklearn.model_selection import cross_val_score

    scores = cross_val_score(
        build_model(name), X, y, cv=_cv(), scoring="average_precision", n_jobs=-1
    )
    return float(scores.mean()), float(scores.std())


def tune(name: str, X, y, n_iter: int):
    grid = param_grid(name)
    model = build_model(name)
    if not grid:
        return model.fit(X, y), {}

    search = RandomizedSearchCV(
        model,
        grid,
        n_iter=n_iter,
        cv=_cv(),
        scoring="average_precision",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the customer churn model")
    parser.add_argument("--model", default="all", choices=["all", *MODEL_REGISTRY])
    parser.add_argument("--tune", action="store_true", help="Run a randomised hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=30)
    parser.add_argument(
        "--objective",
        default="value",
        choices=["value", "f1"],
        help="What the decision threshold is optimised for",
    )
    args = parser.parse_args()

    print("Loading data ...")
    df = load_clean()
    X_train, X_test, y_train, y_test = train_test_split_df(df, config.TEST_SIZE)
    print(f"  {len(df):,} customers -> {len(X_train):,} train / {len(X_test):,} test")
    print(f"  churn rate: {y_train.mean():.1%} train, {y_test.mean():.1%} test")

    candidates = list(MODEL_REGISTRY) if args.model == "all" else [args.model]

    # --- stage 1: compare candidates by cross-validated PR-AUC ---
    print(f"\nCross-validating ({config.CV_FOLDS}-fold, PR-AUC) ...")
    rows = []
    for name in candidates:
        started = time.perf_counter()
        mean, std = cross_val_scores(name, X_train, y_train)
        rows.append(
            {
                "model": name,
                "label": MODEL_REGISTRY[name]["label"],
                "cv_pr_auc": mean,
                "cv_pr_auc_std": std,
                "seconds": time.perf_counter() - started,
            }
        )
        print(f"  {MODEL_REGISTRY[name]['label']:<38} PR-AUC {mean:.4f} (+/- {std:.4f})")

    results = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    best_name = results.iloc[0]["model"]
    print(f"\nBest on cross-validation: {MODEL_REGISTRY[best_name]['label']}")

    if len(results) > 1:
        plot_model_comparison(results)

    # --- stage 2: fit the winner ---
    best_params: dict = {}
    if args.tune:
        print(f"Tuning {best_name} over {args.n_iter} sampled configurations ...")
        model, best_params = tune(best_name, X_train, y_train, args.n_iter)
        if best_params:
            print("  best parameters:")
            for k, v in best_params.items():
                print(f"    {k.split('__')[-1]:<20} {v}")
    else:
        model = build_model(best_name).fit(X_train, y_train)

    # --- stage 3: choose the threshold on the TRAINING data ---
    # Using out-of-fold predictions, never the test set. Picking the threshold
    # on test would be the same leak as picking hyperparameters there: the
    # reported campaign value would be an optimistic fiction.
    print("\nChoosing the decision threshold from out-of-fold training predictions ...")
    oof_prob = cross_val_predict(
        build_model(best_name), X_train, y_train, cv=_cv(), method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = optimal_threshold(y_train, oof_prob, objective=args.objective)
    print(f"  optimised for {args.objective}: threshold = {threshold:.3f} (default would be 0.500)")

    # --- stage 4: the test set, touched once ---
    test_prob = model.predict_proba(X_test)[:, 1]

    default_metrics = classification_metrics(y_test, test_prob, 0.5)
    tuned_metrics = classification_metrics(y_test, test_prob, threshold)
    default_value = campaign_value(y_test, test_prob, 0.5)
    tuned_value = campaign_value(y_test, test_prob, threshold)

    print("\nTest set:")
    print("  default 0.50 ", format_metrics(default_metrics))
    print(f"  tuned   {threshold:.2f} ", format_metrics(tuned_metrics))

    uplift = tuned_value["net_value"] - default_value["net_value"]
    print("\nRetention campaign on the test set:")
    print(
        f"  threshold 0.50 -> contact {default_value['customers_contacted']:,}, "
        f"catch {default_metrics['recall']:.1%} of churners, "
        f"net ${default_value['net_value']:,.0f}"
    )
    print(
        f"  threshold {threshold:.2f} -> contact {tuned_value['customers_contacted']:,}, "
        f"catch {tuned_metrics['recall']:.1%} of churners, "
        f"net ${tuned_value['net_value']:,.0f}"
    )
    print(f"  moving the threshold is worth ${uplift:,.0f} on {len(y_test):,} customers.")

    train_metrics = classification_metrics(y_train, model.predict_proba(X_train)[:, 1], threshold)
    gap = train_metrics["pr_auc"] - tuned_metrics["pr_auc"]
    if gap > 0.10:
        print(f"\n  note: train PR-AUC exceeds test by {gap:.3f} - the model is overfitting.")

    # --- figures ---
    plot_roc_and_pr(y_test, test_prob)
    plot_threshold_analysis(y_test, test_prob, threshold)
    plot_confusion(y_test, test_prob, threshold)
    plot_calibration(y_test, test_prob)
    if plot_shap_summary(model, X_test, X_background=X_train) is None:
        print("  (SHAP plot skipped - not available for this estimator)")

    # --- persist ---
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # The threshold is part of the model. Saving the estimator without it would
    # leave the app to guess, and it would guess 0.5.
    joblib.dump(
        {
            "pipeline": model,
            "threshold": threshold,
            "objective": args.objective,
            "features": config.FEATURES,
        },
        config.MODEL_PATH,
    )

    sweep = threshold_sweep(y_test, test_prob, steps=50)
    save_metrics(
        {
            # A pickled pipeline is tied to the scikit-learn version that
            # wrote it, so the artifact is only meaningful alongside this.
            "sklearn_version": sklearn.__version__,
            "python_version": sys.version.split()[0],
            "model": best_name,
            "label": MODEL_REGISTRY[best_name]["label"],
            "tuned": args.tune,
            "best_params": {
                k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()
            },
            "threshold": threshold,
            "threshold_objective": args.objective,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "churn_rate": float(df[config.TARGET].mean()),
            "cross_validation": results.drop(columns=["seconds"]).to_dict(orient="records"),
            "test_default_threshold": {**default_metrics, **default_value},
            "test_tuned_threshold": {**tuned_metrics, **tuned_value},
            "campaign_uplift": float(uplift),
            "cost_model": {
                "customer_lifetime_value": config.CUSTOMER_LIFETIME_VALUE,
                "retention_offer_cost": config.RETENTION_OFFER_COST,
                "retention_success_rate": config.RETENTION_SUCCESS_RATE,
            },
            "threshold_sweep": sweep.round(4).to_dict(orient="records"),
        },
        config.METRICS_PATH,
    )

    print(f"\nSaved model   -> {config.MODEL_PATH.relative_to(config.ROOT)}")
    print(f"Saved metrics -> {config.METRICS_PATH.relative_to(config.ROOT)}")
    print(f"Saved figures -> {config.FIGURE_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
