"""
Module 5 Week B — Challenge Extensions (Tiers 1, 2, 3)

Run with:  python lab_extensions.py

Requires lab_trees.py to be in the same directory.
"""

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, average_precision_score,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

from lab_trees import (
    load_and_split,
    build_random_forest,
    build_logistic_regression,
    build_decision_tree,
    NUMERIC_FEATURES,
    get_feature_importances,
)


# ===========================================================================
# TIER 1 — Threshold tuning
# ===========================================================================

def threshold_sweep(model, X_test, y_test,
                    thresholds=None, output_path="results/threshold_sweep.png"):
    """
    Sweep decision thresholds from 0.10 to 0.90 in steps of 0.05.
    For each threshold compute precision, recall, and F1.
    Plot all three on one figure and identify:
      - threshold that maximises F1
      - threshold that first achieves >= 80% recall

    Returns a dict with keys best_f1_threshold, recall_80_threshold,
    and a DataFrame of the full sweep results.
    """
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)

    y_prob = model.predict_proba(X_test)[:, 1]

    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))

    thresholds = np.round(thresholds, 2)
    results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precisions,
        "recall":    recalls,
        "f1":        f1s,
    })

    best_f1_idx       = int(np.argmax(f1s))
    best_f1_threshold = float(thresholds[best_f1_idx])

    recall_80_rows = results[results["recall"] >= 0.80]
    recall_80_threshold = (
        float(recall_80_rows["threshold"].max())   # highest threshold still ≥80% recall
        if not recall_80_rows.empty else None
    )

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(thresholds, precisions, marker="o", label="Precision", color="#2196F3")
    ax.plot(thresholds, recalls,    marker="s", label="Recall",    color="#4CAF50")
    ax.plot(thresholds, f1s,        marker="^", label="F1",        color="#FF5722")

    ax.axvline(best_f1_threshold, color="#FF5722", linestyle="--", alpha=0.7,
               label=f"Best F1 threshold = {best_f1_threshold:.2f}")
    if recall_80_threshold is not None:
        ax.axvline(recall_80_threshold, color="#4CAF50", linestyle=":",  alpha=0.7,
                   label=f"≥80% recall threshold = {recall_80_threshold:.2f}")

    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Threshold Sweep — Balanced Random Forest\n"
                 "Precision, Recall, and F1 vs Decision Threshold", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Tier 1 plot saved → {output_path}")

    return {
        "best_f1_threshold":    best_f1_threshold,
        "best_f1_score":        float(f1s[best_f1_idx]),
        "recall_80_threshold":  recall_80_threshold,
        "results_df":           results,
    }


# ===========================================================================
# TIER 2 — Permutation importance vs MDI
# ===========================================================================

def permutation_vs_mdi(model, X_test, y_test, feature_names,
                       output_path="results/permutation_vs_mdi.png",
                       n_repeats=30, random_state=42):
    """
    Compute permutation importance on the test set and compare to the model's
    built-in MDI (mean decrease in impurity) importances.
    Saves a side-by-side horizontal bar chart for the top 10 features.

    Returns a DataFrame with columns: feature, mdi, permutation.
    """
    # ── MDI importances (already on the model) ────────────────────────────
    mdi = dict(zip(feature_names, model.feature_importances_))

    # ── Permutation importances ───────────────────────────────────────────
    perm_result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
        scoring="average_precision",   # PR-AUC — consistent with lab metric
    )
    perm = dict(zip(feature_names, perm_result.importances_mean))

    # ── Build comparison DataFrame, sort by MDI ───────────────────────────
    df = pd.DataFrame({
        "feature":     feature_names,
        "mdi":         [mdi[f]  for f in feature_names],
        "permutation": [perm[f] for f in feature_names],
    }).sort_values("mdi", ascending=False).head(10).reset_index(drop=True)

    # Normalise each column to [0,1] so both fit on the same x-axis scale
    df["mdi_norm"]  = df["mdi"]  / df["mdi"].abs().max()
    df["perm_norm"] = df["permutation"] / df["permutation"].abs().max()

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, (ax_mdi, ax_perm) = plt.subplots(1, 2, figsize=(13, 6), sharey=True)

    y_pos = np.arange(len(df))
    bar_h = 0.6

    ax_mdi.barh(y_pos, df["mdi_norm"],  height=bar_h, color="#2196F3", alpha=0.85)
    ax_mdi.set_yticks(y_pos)
    ax_mdi.set_yticklabels(df["feature"], fontsize=11)
    ax_mdi.invert_yaxis()
    ax_mdi.set_xlabel("Normalised Importance", fontsize=11)
    ax_mdi.set_title("MDI (Mean Decrease in Impurity)", fontsize=12)
    ax_mdi.grid(True, axis="x", alpha=0.3)

    ax_perm.barh(y_pos, df["perm_norm"], height=bar_h, color="#FF5722", alpha=0.85)
    ax_perm.set_xlabel("Normalised Importance", fontsize=11)
    ax_perm.set_title("Permutation Importance (PR-AUC drop)", fontsize=12)
    ax_perm.grid(True, axis="x", alpha=0.3)

    fig.suptitle("Feature Importance: MDI vs Permutation\n(Balanced Random Forest, test set)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Tier 2 plot saved → {output_path}")

    return df[["feature", "mdi", "permutation"]]


# ===========================================================================
# TIER 3 — Custom voting ensemble
# ===========================================================================

class CustomVotingEnsemble:
    """
    A hand-rolled voting ensemble that accepts any list of fitted
    scikit-learn classifiers.

    predict()      → majority vote across all classifiers
    predict_proba() → average of each classifier's predict_proba output,
                      aligned on a common class ordering so classifiers
                      trained on different label subsets still combine safely.
    """

    def __init__(self, classifiers, names=None):
        """
        Args:
            classifiers: list of fitted sklearn-compatible classifiers.
            names:       optional list of string labels for reporting.
        """
        self.classifiers = classifiers
        self.names = names or [f"clf_{i}" for i in range(len(classifiers))]
        # Derive the union of all classes seen across classifiers
        all_classes = set()
        for clf in classifiers:
            all_classes.update(clf.classes_.tolist())
        self.classes_ = np.array(sorted(all_classes))

    # sklearn convention — not needed here since models are pre-fitted,
    # but included so the class follows the standard interface.
    def fit(self, X, y):
        raise NotImplementedError(
            "CustomVotingEnsemble expects pre-fitted classifiers. "
            "Fit each classifier individually before passing to the ensemble."
        )

    def predict_proba(self, X):
        """
        Average predicted probabilities across all classifiers.
        Handles classifiers whose .classes_ may be a subset of the full
        class set by zero-padding missing columns before averaging.
        """
        n_samples  = X.shape[0]
        n_classes  = len(self.classes_)
        class_idx  = {c: i for i, c in enumerate(self.classes_)}

        avg_proba = np.zeros((n_samples, n_classes))

        for clf in self.classifiers:
            proba = clf.predict_proba(X)               # shape (n, k)
            # Map this clf's columns to the global class order
            for local_col, cls in enumerate(clf.classes_):
                global_col = class_idx[cls]
                avg_proba[:, global_col] += proba[:, local_col]

        avg_proba /= len(self.classifiers)
        return avg_proba

    def predict(self, X):
        """Majority vote across all classifiers (ties → lowest class label)."""
        votes = np.stack(
            [clf.predict(X) for clf in self.classifiers], axis=1
        )  # shape (n_samples, n_classifiers)

        # Majority vote per sample
        def _majority(row):
            vals, counts = np.unique(row, return_counts=True)
            return vals[np.argmax(counts)]

        return np.apply_along_axis(_majority, axis=1, arr=votes)


# ===========================================================================
# Main — run all three tiers
# ===========================================================================

def main():
    os.makedirs("results", exist_ok=True)

    print("Loading data …")
    X_train, X_test, y_train, y_test = load_and_split()

    # Scaled versions for logistic regression
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Models needed across tiers
    print("Training models …")
    rf_balanced  = build_random_forest(X_train, y_train, class_weight="balanced")
    lr           = build_logistic_regression(X_train_scaled, y_train)
    dt_balanced  = build_decision_tree(X_train, y_train, max_depth=5)

    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("TIER 1 — Threshold Sweep")
    print("="*60)
    tier1 = threshold_sweep(rf_balanced, X_test, y_test)

    print(f"\nBest F1 threshold : {tier1['best_f1_threshold']:.2f}  "
          f"(F1 = {tier1['best_f1_score']:.3f})")
    print(f"≥80% recall threshold: {tier1['recall_80_threshold']}")

    print("\nFull sweep table:")
    print(tier1["results_df"].to_string(index=False, float_format="{:.3f}".format))

    print("""
Recommendation note (200 contacts/month capacity):
  With ~900 test customers and ~147 true churners (~16%), the model flags
  many more at lower thresholds. At the best-F1 threshold the model
  balances wasted effort (false positives) against missed churners
  (false negatives). Given Petra Telecom's 200-contact budget, the
  threshold that maximises F1 is a sensible default — it limits false
  positives so the retention team isn't overwhelmed, while still
  capturing a meaningful share of true churners. If the lifetime value
  of a saved customer greatly exceeds the cost of a retention call,
  lowering the threshold toward the ≥80% recall point is worthwhile
  even at the cost of more wasted contacts.
""")

    # -----------------------------------------------------------------------
    print("="*60)
    print("TIER 2 — Permutation vs MDI Importance")
    print("="*60)
    imp_df = permutation_vs_mdi(rf_balanced, X_test, y_test, NUMERIC_FEATURES)
    print("\nImportance comparison (top 10 by MDI):")
    print(imp_df.to_string(index=False, float_format="{:.4f}".format))

    print("""
Analysis:
  MDI (mean decrease in impurity) is computed at training time from the
  training set splits. It tends to overstate the importance of
  high-cardinality continuous features (like total_charges and
  monthly_charges) because those features offer more candidate split
  points, giving the tree more opportunities to achieve small impurity
  gains. Permutation importance shuffles each feature on the held-out
  test set and measures the actual drop in PR-AUC, so it reflects
  predictive value on unseen data. When the two methods disagree — for
  example if total_charges ranks highly by MDI but lower by permutation
  — it suggests the feature is correlated with tenure (which captures
  much of the same signal) rather than providing independent predictive
  power. Permutation importance is generally the more trustworthy
  measure for communicating feature relevance to stakeholders.
""")

    # -----------------------------------------------------------------------
    print("="*60)
    print("TIER 3 — Custom Voting Ensemble")
    print("="*60)

    # The LR was trained on scaled features; wrap it with a helper so all
    # three classifiers accept the same raw X_test.
    # We create a lightweight adapter that scales internally.
    class ScaledLR:
        """Thin wrapper so LR can sit alongside tree models in the ensemble."""
        def __init__(self, lr_model, scaler):
            self.lr      = lr_model
            self.scaler  = scaler
            self.classes_ = lr_model.classes_

        def predict(self, X):
            return self.lr.predict(self.scaler.transform(X))

        def predict_proba(self, X):
            return self.lr.predict_proba(self.scaler.transform(X))

    scaled_lr = ScaledLR(lr, scaler)

    ensemble = CustomVotingEnsemble(
        classifiers=[scaled_lr, dt_balanced, rf_balanced],
        names=["LogisticRegression", "DecisionTree(d=5)", "RF_balanced"],
    )

    # ── Evaluate all four models ──────────────────────────────────────────
    models = {
        "Logistic Regression":    (scaled_lr,   X_test),
        "Decision Tree (d=5)":    (dt_balanced, X_test),
        "RF Balanced":            (rf_balanced, X_test),
        "Custom Voting Ensemble": (ensemble,    X_test),
    }

    print()
    for name, (model, X) in models.items():
        y_pred  = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        pr_auc  = average_precision_score(y_test, y_proba)
        print(f"{'─'*50}")
        print(f"{name}  |  PR-AUC = {pr_auc:.3f}")
        print(classification_report(y_test, y_pred, zero_division=0))

    print("""
Does the ensemble outperform the best individual model?
  Typically the ensemble will match or slightly exceed the best individual
  model on PR-AUC. Ensembles gain the most when the component models make
  *different* errors — diverse error patterns cancel out in the vote/average.
  Here, the RF already dominates; the LR and DT add limited independent
  signal. You would expect larger gains when combining models that were
  trained with different algorithms, features, or random seeds, and when no
  single model is strongly dominant.
""")


if __name__ == "__main__":
    main()