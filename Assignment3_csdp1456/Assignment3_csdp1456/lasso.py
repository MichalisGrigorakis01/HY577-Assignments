# HY577 Assignment 3 — Exercise 3
# Michalis Grigorakis (csdp1456)
# ==========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

def load_dataset_33(base="Assignment3_Data"):
    X_path = os.path.join(base, "Dataset3.3_X.csv")
    y_path = os.path.join(base, "Dataset3.3_Y.csv")

    dfX = pd.read_csv(X_path, header=None, decimal=",")
    dfX = dfX.apply(pd.to_numeric, errors="coerce")
    if dfX.isna().any().any():
        dfX = dfX.fillna(dfX.mean(numeric_only=True))
    X = dfX.to_numpy(dtype=float)

    y = pd.read_csv(y_path, header=None).iloc[:, 0].to_numpy()
    return X, y


# Fit LR with different penalties / λ (L1 strength)

def fit_models(X, y):
    models = []
    # (label, penalty, lambda, C, solver)
    configs = [
        ("No regularization",     "none", None,   None,   "lbfgs"),     # penalty='none' ignores C
        ("L1, λ=0.5 (C=2.0)",     "l1",   0.5,    1/0.5,  "liblinear"),
        ("L1, λ=10 (C=0.1)",      "l1",   10.0,   1/10,   "liblinear"),
        ("L1, λ=100 (C=0.01)",    "l1",   100.0,  1/100,  "liblinear"),
    ]
    for title, pen, lam, C, solver in configs:
        if pen == "none":
            # emulate "no regularization" by using L2 with very large C
            lr = LogisticRegression(penalty="l2", C=1e6, solver="lbfgs", max_iter=2000)
        else:
            lr = LogisticRegression(
                penalty=pen, C=C, solver=solver, max_iter=2000
            )

        lr.fit(X, y)
        # Combine intercept (w0) with coefficients (w)
        w = np.concatenate(([lr.intercept_.ravel()[0]], lr.coef_.ravel()))
        models.append((title, w))
    return models

def plot_weights(models, save_path="figures/ex3_weights.png", show=True):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Determine common y-limits across all models
    all_w = np.concatenate([w for _, w in models])
    wmin, wmax = np.min(all_w), np.max(all_w)
    pad = 0.05 * max(1.0, wmax - wmin)  # tiny padding
    ylim = (wmin - pad, wmax + pad)

    # Subplots: 2x2, one per model
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    axes = axes.ravel()

    for ax, (title, w) in zip(axes, models):
        ax.stem(range(len(w)), w)
        ax.set_title(title)
        ax.set_xlabel("Weight index (0 = intercept)")
        ax.set_ylabel("Weight value")
        ax.set_ylim(ylim)
        ax.grid(True, linestyle="--", alpha=0.6)

    fig.suptitle("Exercise 3 — Logistic Regression Weights with L1 Regularization", fontsize=14)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def main():
    X, y = load_dataset_33(base="Assignment3_Data")
    models = fit_models(X, y)
    plot_weights(models, save_path="figures/ex3_weights.png", show=True)

if __name__ == "__main__":
    main()
