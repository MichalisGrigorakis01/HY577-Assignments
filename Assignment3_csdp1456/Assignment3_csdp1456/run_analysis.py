# HY577 Assignment 3 — Exercise 2
# Michalis Grigorakis (csdp1456)
# ==========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
import sklearn

def make_ohe():
    """Create version-safe OneHotEncoder."""
    kw = {"handle_unknown": "ignore"}
    ver = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    kw["sparse_output" if ver >= (1, 2) else "sparse"] = False
    return OneHotEncoder(**kw)

def coerce_numeric(df):
    """Convert DataFrame to numeric, fill invalids with mean."""
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.fillna(df.mean(numeric_only=True))

def impute_train_test(Xtr, Xte):
    """Fill NaNs in both train/test using training-set column means."""
    Xtr, Xte = np.array(Xtr, float), np.array(Xte, float)
    with np.errstate(all="ignore"):
        means = np.nanmean(Xtr, axis=0)
    means = np.where(np.isfinite(means), means, 0)
    for X in (Xtr, Xte):
        inds = np.where(np.isnan(X))
        X[inds] = np.take(means, inds[1])
    return Xtr, Xte

def load_data(dtype):
    """Load Dataset A/B/C according to type."""
    base = "Assignment3_Data/"
    paths = {
        "categorical": ("Dataset3.2_A_X.csv", "Dataset3.2_A_Y.csv"),
        "continuous":  ("Dataset3.2_B_X.csv", "Dataset3.2_B_Y.csv"),
        "mixed":       ("Dataset3.2_C_X.csv", "Dataset3.2_C_Y.csv")
    }
    X_path, Y_path = [base + p for p in paths[dtype]]
    dfX = pd.read_csv(X_path, header=None, decimal=",")
    dfX = coerce_numeric(dfX)
    X, Y = dfX.to_numpy(float), pd.read_csv(Y_path, header=None).to_numpy(int).ravel()
    if dtype == "categorical":
        X = make_ohe().fit_transform(X.astype(int))
    return X, Y

def trivial_train(X, y):
    """Predict the majority class."""
    vals, counts = np.unique(y, return_counts=True)
    return vals[np.argmax(counts)]

def trivial_predict(model, X):
    return np.full(len(X), model)

def nbc_train(X, y, L=1.0):
    """Naive Bayes for binary + continuous features."""
    X, y = np.asarray(X), np.asarray(y)
    classes = np.unique(y)
    is_bin = np.all(np.isin(np.unique(X, axis=0), [0, 1])) if X.ndim > 1 else np.array([])
    if X.ndim > 1:
        is_bin = np.array([set(np.unique(X[:, j])).issubset({0, 1}) for j in range(X.shape[1])])
    priors = {c: np.mean(y == c) for c in classes}
    bern, mu, var = {}, {}, {}
    for c in classes:
        Xc = X[y == c]
        if is_bin.any():
            Xb = Xc[:, is_bin]
            n = len(Xb)
            bern[c] = (Xb.sum(axis=0) + L) / (n + 2 * L)
        if (~is_bin).any():
            Xg = Xc[:, ~is_bin]
            mu[c], var[c] = Xg.mean(axis=0), Xg.var(axis=0) + 1e-9
    return {"classes": classes, "priors": priors, "bern": bern, "mu": mu, "var": var, "is_bin": is_bin}

def nbc_predict(model, X):
    """Predict using trained NBM."""
    X = np.asarray(X)
    scores = []
    for c in model["classes"]:
        logp = np.log(model["priors"][c]) * np.ones(X.shape[0])
        if model["is_bin"].any():
            Xb, pb = X[:, model["is_bin"]], np.clip(model["bern"][c], 1e-9, 1 - 1e-9)
            logp += (Xb * np.log(pb) + (1 - Xb) * np.log(1 - pb)).sum(axis=1)
        if (~model["is_bin"]).any():
            Xg = X[:, ~model["is_bin"]]
            mu, var = model["mu"][c], model["var"][c]
            logp += (-0.5 * (np.log(2 * np.pi * var) + ((Xg - mu) ** 2) / var)).sum(axis=1)
        scores.append(logp)
    return model["classes"][np.argmax(np.vstack(scores).T, axis=1)]

def run_experiment(X, y, dtype, seed):
    """Run one split and compute accuracies for each K."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = impute_train_test(Xtr, Xte)

    Ks = [50, 60, 70, 80, 90, 100]
    acc = {"K": Ks, "Baseline": [], "NBC": [], "LR": []}

    for K in Ks:
        n = max(1, int(len(Xtr) * (K / 100)))
        Xk, yk = Xtr[:n], ytr[:n]

        # Trivial
        m_triv = trivial_train(Xk, yk)
        acc["Baseline"].append(accuracy_score(yte, trivial_predict(m_triv, Xte)))

        # Naive Bayes
        m_nbc = nbc_train(Xk, yk)
        acc["NBC"].append(accuracy_score(yte, nbc_predict(m_nbc, Xte)))

        # Logistic Regression
        lr = LogisticRegression(max_iter=2000, random_state=seed).fit(Xk, yk)
        acc["LR"].append(accuracy_score(yte, lr.predict(Xte)))

    return acc

def main():
    os.makedirs("figures", exist_ok=True)
    datasets = ["categorical", "continuous", "mixed"]

    for dtype in datasets:
        X, y = load_data(dtype)
        results = [run_experiment(X, y, dtype, seed=42 + i) for i in range(100)]

        Ks = results[0]["K"]
        avg = {m: np.mean([r[m] for r in results], axis=0) for m in ["Baseline", "NBC", "LR"]}

        plt.figure()
        for m, style in zip(["Baseline", "NBC", "LR"], ["o-", "s-", "^-"]):
            plt.plot(Ks, avg[m], style, label=m)
        plt.xlabel("Percentage of Training Data")
        plt.ylabel("Average Accuracy")
        plt.title(f"{dtype.capitalize()} dataset — Accuracy vs Training Size (100 runs)")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Save CSV
        pd.DataFrame({"K": Ks, **avg}).to_csv(f"figures/{dtype}_avg.csv", index=False)

if __name__ == "__main__":
    main()
