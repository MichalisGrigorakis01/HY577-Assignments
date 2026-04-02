import numpy as np
from sklearn.tree import DecisionTreeClassifier
from collections import Counter
from math import floor, sqrt

# Train a Random Forest using sklearn DecisionTreeClassifier as base learners.
def TrainRF(X, Y, n_trees, min_samples_leaf):
    """
    Parameters:
    X : array-like, shape (n_samples, n_features)
        Training data.
    Y : array-like, shape (n_samples,)
        Labels (0/1).
    n_trees : int
        Number of trees in the forest.
    min_samples_leaf : int
        Minimum number of samples required to be at a leaf node.

    Returns:
    model : dict
        A dictionary containing the trained trees and metadata.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    n_samples, n_features = X.shape

    max_features = floor(sqrt(n_features))

    trees = []

    for _ in range(n_trees):
        # Bootstrap sample indices
        bootstrap_idx = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[bootstrap_idx]
        Y_boot = Y[bootstrap_idx]

        # Create and train a decision tree
        tree = DecisionTreeClassifier(
            min_samples_leaf=min_samples_leaf,
            max_features=max_features
        )
        tree.fit(X_boot, Y_boot)
        trees.append(tree)

    model = {
        "trees": trees,
        "n_trees": n_trees,
        "max_features": max_features,
        "min_samples_leaf": min_samples_leaf,
    }

    return model

# Predict class labels using a trained Random Forest model.
def PredictRF(model, X):
    """
    Parameters:
    model : dict
        Model returned by TrainRF.
    X : array-like, shape (n_samples, n_features)
        Data to classify.

    Returns:
    predictions : np.ndarray, shape (n_samples,)
        Predicted classes (0 or 1).
    """
    X = np.asarray(X)
    trees = model["trees"]
    n_trees = model["n_trees"]
    n_samples = X.shape[0]

    # Collect predictions from all trees
    all_preds = np.zeros((n_trees, n_samples), dtype=int)
    for i, tree in enumerate(trees):
        all_preds[i, :] = tree.predict(X)

    # Majority vote
    final_preds = np.zeros(n_samples, dtype=int)
    for j in range(n_samples):
        votes = all_preds[:, j]
        # Count occurrences of each class
        counts = Counter(votes)
        # Choose class with maximum votes
        # In case of tie, min class
        final_preds[j] = max(counts.items(), key=lambda x: (x[1], -x[0]))[0]

    return final_preds
