import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from random_forest import TrainRF, PredictRF

# Load dataset
data = pd.read_csv("Dataset5_XY.csv", header=0)  # first row as header

X = data.iloc[:, :-1].values  # all columns except last
Y = data.iloc[:, -1].values   # last column = labels

# Train/test split (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42, stratify=Y
)

def evaluate_rf(min_samples_leaf, n_trees=100, title_suffix=""):
    # Train Random Forest
    model = TrainRF(X_train, y_train, n_trees=n_trees, min_samples_leaf=min_samples_leaf)

    # Accuracy of each individual tree
    tree_accuracies = []
    for tree in model["trees"]:
        tree_pred = tree.predict(X_test)
        acc = np.mean(tree_pred == y_test)
        tree_accuracies.append(acc)
    tree_accuracies = np.array(tree_accuracies)

    # Random Forest accuracy
    rf_pred = PredictRF(model, X_test)
    rf_accuracy = np.mean(rf_pred == y_test)

    print(f"min_samples_leaf = {min_samples_leaf}")
    print(f"Average tree accuracy: {tree_accuracies.mean():.4f}")
    print(f"Random Forest accuracy: {rf_accuracy:.4f}")

    plt.figure()
    plt.hist(tree_accuracies, bins=10, edgecolor='black')
    plt.axvline(tree_accuracies.mean(), linestyle='--', linewidth=2, label='Mean tree accuracy')
    plt.axvline(rf_accuracy, linestyle='-', linewidth=2, label='RF accuracy')
    plt.xlabel('Accuracy')
    plt.ylabel('Number of trees')
    plt.title(f'Tree accuracies vs RF accuracy (min_samples_leaf={min_samples_leaf}) {title_suffix}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    return tree_accuracies, rf_accuracy

if __name__ == "__main__":
    accs_leaf1, rf_acc1 = evaluate_rf(min_samples_leaf=1, n_trees=100, title_suffix="(leaf=1)")
    accs_leaf10, rf_acc10 = evaluate_rf(min_samples_leaf=10, n_trees=100, title_suffix="(leaf=10)")
