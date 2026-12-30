"""Metrics, the business cost model, and diagnostic plots.

This module is the heart of the project. A churn classifier outputs a
probability; turning that probability into an *action* requires a threshold,
and choosing that threshold is a business decision, not a modelling default.
Everything below exists to make that decision explicit and defensible.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

# Force a file-only backend when running headless - the training CLI and CI have
# no display. But do NOT clobber an already-active inline backend: importing this
# module from a notebook used to switch matplotlib to Agg, and every plot in every
# cell after that import silently rendered nothing. No error, just missing charts.
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import (
    CUSTOMER_LIFETIME_VALUE,
    FIGURE_DIR,
    RETENTION_OFFER_COST,
    RETENTION_SUCCESS_RATE,
)

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


# --- metrics ---------------------------------------------------------------


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Every number needed to judge the model, at one threshold.

    Note which of these depend on the threshold and which do not. ROC-AUC,
    PR-AUC and the Brier score measure the *probabilities* and are fixed for a
    given model. Precision, recall and F1 measure the *decisions* and move the
    moment the threshold moves - so quoting them without the threshold is
    meaningless.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        # Reported only to be argued with: the always-say-no baseline scores
        # 73.5% here, so accuracy above that is not evidence of anything.
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        # PR-AUC (average precision) is the honest headline for an imbalanced
        # problem: ROC-AUC is flattered by the large negative class, while
        # PR-AUC has the 26.5% churn rate as its no-skill floor.
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        # Are the probabilities meaningful, or only their ordering? A model
        # used to pick a threshold should be calibrated, not just discriminative.
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def confusion_counts(y_true, y_prob, threshold: float) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y_true).astype(int), (np.asarray(y_prob) >= threshold).astype(int), labels=[0, 1]
    ).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def format_metrics(m: dict[str, float]) -> str:
    return (
        f"thr {m['threshold']:.2f} | acc {m['accuracy']:.3f} | "
        f"prec {m['precision']:.3f} | recall {m['recall']:.3f} | "
        f"F1 {m['f1']:.3f} | ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f}"
    )


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))


# --- the business cost model ----------------------------------------------


def campaign_value(
    y_true,
    y_prob,
    threshold: float,
    clv: float = CUSTOMER_LIFETIME_VALUE,
    offer_cost: float = RETENTION_OFFER_COST,
    success_rate: float = RETENTION_SUCCESS_RATE,
) -> dict[str, float]:
    """Money made or lost by running a retention campaign at ``threshold``.

    The accounting, per customer:

    * **True positive**  - a real churner we contacted. We pay for the offer,
      and it works ``success_rate`` of the time.
      Value: ``success_rate * clv - offer_cost``
    * **False positive** - a loyal customer we discounted for no reason.
      Value: ``-offer_cost``
    * **False negative** - a churner we never contacted. No spend, no save; the
      customer walks. Value: ``0`` against a do-nothing baseline.
    * **True negative**  - correctly left alone. Value: ``0``

    With the defaults, one true positive is worth ``0.35 * 1500 - 50 = $475``
    and one false positive costs ``$50``. So the campaign stays profitable
    until it wastes about nine offers per customer saved - which is precisely
    why the optimal threshold sits nowhere near 0.5.
    """
    counts = confusion_counts(y_true, y_prob, threshold)
    value_per_tp = success_rate * clv - offer_cost
    total = counts["tp"] * value_per_tp - counts["fp"] * offer_cost

    contacted = counts["tp"] + counts["fp"]
    return {
        **counts,
        "customers_contacted": contacted,
        "customers_saved": counts["tp"] * success_rate,
        "campaign_cost": contacted * offer_cost,
        "net_value": float(total),
        "value_per_customer": float(total / len(y_true)),
    }


def threshold_sweep(y_true, y_prob, steps: int = 200) -> pd.DataFrame:
    """Precision, recall and campaign value across the whole threshold range."""
    thresholds = np.linspace(0.01, 0.99, steps)
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, y_prob, t)
        v = campaign_value(y_true, y_prob, t)
        rows.append(
            {
                "threshold": t,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "net_value": v["net_value"],
                "customers_contacted": v["customers_contacted"],
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(y_true, y_prob, objective: str = "value") -> float:
    """The threshold that maximises ``objective`` - "value" or "f1".

    "value" is the one to ship. F1 is included for contrast, because it weights
    precision and recall equally, and this business does not: a wasted $50
    offer and a lost $1,500 customer are not the same mistake.
    """
    sweep = threshold_sweep(y_true, y_prob)
    column = "net_value" if objective == "value" else "f1"
    return float(sweep.loc[sweep[column].idxmax(), "threshold"])


# --- plots -----------------------------------------------------------------


def _finish(fig, name: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_and_pr(y_true, y_prob, outdir: Path = FIGURE_DIR) -> Path:
    """ROC and precision-recall side by side, with their no-skill baselines."""
    y_true = np.asarray(y_true).astype(int)
    prevalence = y_true.mean()

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="no skill")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(
        recall, precision, lw=2, label=f"AP = {average_precision_score(y_true, y_prob):.3f}"
    )
    axes[1].axhline(prevalence, color="k", ls="--", lw=1, label=f"no skill = {prevalence:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve (the honest one here)")
    axes[1].legend(loc="upper right")
    return _finish(fig, "roc_pr_curves.png", outdir)


def plot_threshold_analysis(y_true, y_prob, chosen: float, outdir: Path = FIGURE_DIR) -> Path:
    """The project's headline figure: why the threshold is not 0.5."""
    sweep = threshold_sweep(y_true, y_prob)
    best = sweep.loc[sweep["net_value"].idxmax()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(sweep["threshold"], sweep["precision"], label="precision", lw=2)
    axes[0].plot(sweep["threshold"], sweep["recall"], label="recall", lw=2)
    axes[0].plot(sweep["threshold"], sweep["f1"], label="F1", lw=2, ls="--")
    axes[0].axvline(chosen, color="crimson", lw=1.5, label=f"chosen = {chosen:.2f}")
    axes[0].axvline(0.5, color="grey", ls=":", lw=1.5, label="default = 0.50")
    axes[0].set_xlabel("Decision threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title("The precision / recall trade-off")
    axes[0].legend(fontsize=8)

    axes[1].plot(sweep["threshold"], sweep["net_value"], lw=2, color="seagreen")
    axes[1].axvline(chosen, color="crimson", lw=1.5, label=f"chosen = {chosen:.2f}")
    axes[1].axvline(0.5, color="grey", ls=":", lw=1.5, label="default = 0.50")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].scatter([best["threshold"]], [best["net_value"]], color="crimson", zorder=5, s=40)
    axes[1].set_xlabel("Decision threshold")
    axes[1].set_ylabel("Net campaign value ($)")
    axes[1].set_title("What the threshold is actually worth")
    axes[1].legend(fontsize=8)
    return _finish(fig, "threshold_analysis.png", outdir)


def plot_confusion(y_true, y_prob, threshold: float, outdir: Path = FIGURE_DIR) -> Path:
    """Confusion matrix at the chosen threshold, next to the 0.5 default."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, t, title in zip(axes, [0.5, threshold], ["Default threshold 0.50", None]):
        title = title or f"Chosen threshold {t:.2f}"
        cm = confusion_matrix(
            np.asarray(y_true).astype(int), (np.asarray(y_prob) >= t).astype(int), labels=[0, 1]
        )
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["pred stay", "pred churn"])
        ax.set_yticks([0, 1], ["actual stay", "actual churn"])
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13,
            )
        caught = cm[1, 1] / cm[1].sum()
        ax.set_title(f"{title}\ncatches {caught:.0%} of churners")
    return _finish(fig, "confusion_matrices.png", outdir)


def plot_calibration(y_true, y_prob, outdir: Path = FIGURE_DIR) -> Path:
    """Do the predicted probabilities mean what they say?

    A threshold picked on a badly calibrated model is picked on a number that
    does not correspond to a real churn rate, so this plot is a prerequisite
    for trusting the cost analysis - not decoration.
    """
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", lw=2, label="model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title(f"Calibration (Brier = {brier_score_loss(y_true, y_prob):.4f})")
    ax.legend()
    return _finish(fig, "calibration.png", outdir)


def plot_model_comparison(results: pd.DataFrame, outdir: Path = FIGURE_DIR) -> Path:
    df = results.sort_values("cv_pr_auc")
    fig, ax = plt.subplots(figsize=(7, max(3, 0.55 * len(df))))
    ax.barh(df["label"], df["cv_pr_auc"], xerr=df.get("cv_pr_auc_std"), capsize=3)
    ax.set_xlabel("Cross-validated PR-AUC (higher is better)")
    ax.set_title("Model comparison")
    return _finish(fig, "model_comparison.png", outdir)


def plot_shap_summary(
    model, X_sample, X_background=None, outdir: Path = FIGURE_DIR, max_display: int = 15
):
    """SHAP beeswarm: not just which features matter, but which way they push.

    Impurity importance says "contract length matters". SHAP says "a
    month-to-month contract pushes this customer *towards* churning, by this
    much" - which is the form a retention team can actually act on.
    """
    try:
        import shap
    except ImportError:
        return None

    prep = model.named_steps["prep"]
    estimator = model.named_steps["model"]
    X_enc = pd.DataFrame(prep.transform(X_sample), columns=prep.get_feature_names_out())
    # LinearExplainer needs a background distribution to measure deviations from.
    background = prep.transform(X_background if X_background is not None else X_sample)

    # Pick the explainer that matches the model. TreeExplainer is exact and fast
    # for ensembles; LinearExplainer is the right one for logistic regression -
    # which is the model that actually wins here, so falling back to "no plot"
    # would silently drop the project's explainability story.
    try:
        if hasattr(estimator, "coef_"):
            explainer = shap.LinearExplainer(estimator, background)
        else:
            explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(X_enc)
        if isinstance(values, list):  # older APIs return one array per class
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
    except Exception:
        return None

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(values, X_enc, max_display=max_display, show=False)
    plt.title("SHAP: how each feature moves the churn probability", fontsize=11)
    return _finish(fig, "shap_summary.png", outdir)
