# Michalis Grigorakis csdp1456
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib.pyplot as plt
from pathlib import Path

def load_dataset(path):
    data = pd.read_csv(str(path))
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    return X, y

# Few unique values - categorical features
def analyze_features(X):
    for i in range(X.shape[1]):
        unique_vals = np.unique(X[:, i])
        print(f"Feature {i}: {len(unique_vals)} unique values")

# Many unique values - continuous features
def feature_statistics(X, feature_idx):
    values = X[:, feature_idx]
    unique_vals = np.unique(values)

    if len(unique_vals) > 10:  # heuristic
        return {
            "type": "continuous",
            "mean": np.mean(values),
            "std": np.std(values)
        }
    else:
        percentages = {
            val: np.mean(values == val)
            for val in unique_vals
        }
        return {
            "type": "categorical",
            "percentages": percentages
        }

def plot_histogram(X, y, feature_idx):
    plt.figure()
    plt.hist(X[y == 0, feature_idx], bins=30, alpha=0.5, label="Class 0")
    plt.hist(X[y == 1, feature_idx], bins=30, alpha=0.5, label="Class 1")
    plt.legend()
    plt.title(f"Feature {feature_idx}")
    plt.show()

# Define Models - Hypeerparameters
# We need 2 classifiers
def get_configurations():
    configs = []

    # Logistic Regression
    for C in [0.01, 0.1, 1.0]:
        for scale in [True, False]:
            configs.append({
                "model": "logreg",
                "C": C,
                "scale": scale
            })

    # SVM
    for C in [0.1, 1, 10]:
        for gamma in [0.01, 0.1, 1]:
            for scale in [True, False]:
                configs.append({
                    "model": "svm",
                    "C": C,
                    "gamma": gamma,
                    "scale": scale
                })

    return configs

# Stratified K-Fold
def create_folds(X, y, k=5, seed=42):
    np.random.seed(seed)
    folds = [[] for _ in range(k)]

    classes = np.unique(y)

    for cls in classes:
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        split = np.array_split(idx, k)

        for i in range(k):
            folds[i].extend(split[i])

    return [np.array(fold) for fold in folds]


# Cross-Validation
def train_and_evaluate(X, y, folds, config):
    # For each fold:
    # We use k-1 folds for training,
    # 1 fold for validation,
    # apply scaling inside CV,
    # Compute ROC AUC
    aucs = []

    for i in range(len(folds)):
        val_idx = folds[i]
        train_idx = np.hstack([folds[j] for j in range(len(folds)) if j != i])

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        if config["scale"]:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_val = scaler.transform(X_val)

        if config["model"] == "logreg":
            model = LogisticRegression(C=config["C"], max_iter=1000)
        else:
            model = SVC(C=config["C"], gamma=config["gamma"], probability=True)

        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, probs))

    return np.mean(aucs)

# Loop over all configurations
# Tracks best AUC and the best configuration
# Returns final trained model
def CV(X, y, k=5):
    folds = create_folds(X, y, k)
    for i, fold in enumerate(folds):
        print(f"Fold {i} class distribution:", np.unique(y[fold], return_counts=True))
    configs = get_configurations()

    best_auc = -np.inf
    best_config = None

    for config in configs:
        mean_auc = train_and_evaluate(X, y, folds, config)

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_config = config

    # Train final model on all data
    X_final = X.copy()
    if best_config["scale"]:
        scaler = StandardScaler()
        X_final = scaler.fit_transform(X_final)

    if best_config["model"] == "logreg":
        final_model = LogisticRegression(C=best_config["C"], max_iter=1000)
    else:
        final_model = SVC(
            C=best_config["C"],
            gamma=best_config["gamma"],
            probability=True
        )

    final_model.fit(X_final, y)

    return final_model, scaler, best_config, best_auc

def evaluate_test(model, scaler, X_test, y_test):
    if scaler is not None:
        X_test = scaler.transform(X_test)

    probs = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, probs)


def plot_roc(model, scaler, X, y):
    if scaler is not None:
        X = scaler.transform(X)

    probs = model.predict_proba(X)[:, 1]

    # Best model ROC
    fpr, tpr, _ = roc_curve(y, probs, pos_label=2.0)

    # Naive classifier (class prior)
    naive_probs = np.full_like(y, np.mean(y == 2.0), dtype=float)
    fpr_n, tpr_n, _ = roc_curve(y, naive_probs, pos_label=2.0)

    plt.figure()
    plt.plot(fpr, tpr, label="Best Model")
    plt.plot(fpr_n, tpr_n, "--", label="Naive Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()

if __name__ == "__main__":

    DATA_DIR = Path("Assignment5_Data")
    X_train, y_train = load_dataset(DATA_DIR / "Dataset5.A_XY.csv")
    X_test, y_test = load_dataset(DATA_DIR / "Dataset5.B_XY.csv")

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    print("\nFeature analysis:")
    analyze_features(X_train)

    selected_features = [0, 3, 7, 15, 22]
    for f in selected_features:
        plot_histogram(X_train, y_train, f)
        print(f"Feature {f} stats:", feature_statistics(X_train, f))

    model, scaler, best_cfg, cv_auc = CV(X_train, y_train)
    test_auc = evaluate_test(model, scaler, X_test, y_test)

    print("\nBest configuration:", best_cfg)
    print("CV AUC:", cv_auc)
    print("Test AUC:", test_auc)

    plot_roc(model, scaler, X_test, y_test)