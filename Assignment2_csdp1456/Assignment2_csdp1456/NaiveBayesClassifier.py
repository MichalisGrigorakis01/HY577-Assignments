# Assignment 2 HY-577
# Michalis Grigorakis csdp1456

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import os

PLOT_RESULTS = True



# Function that ensures labels start at 0 and are contiguous.
def _validate_zero_based_labels(Y):
    # All categorical variables, including Y, must start at 0.
    
    if Y.ndim != 1:
        raise ValueError("Y must be a 1D vector. Use Y = Y.ravel().")
    if not np.issubdtype(Y.dtype, np.integer):
        raise ValueError("Y must contain integer class labels.")
    classes = np.unique(Y)
    if not (classes[0] == 0 and np.all(classes == np.arange(classes.size))):
        raise ValueError("Y must be 0-based and contiguous (0..C-1).")


# Function that ensures each categorical feature m uses only values in [0, D_vec[m]-1].
def _validate_categorical_ranges(X, D_vec):
    # Categorical values must be 0-based and respect D_categorical.
    
    if not np.issubdtype(X.dtype, np.integer):
        raise ValueError("Categorical X must be integer-typed.")
    M = X.shape[1]
    if D_vec.shape != (M,):
        raise ValueError("D_categorical must have shape (M,), one entry per feature.")
    for m in range(M):
        vmin, vmax = X[:, m].min(), X[:, m].max()
        if vmin < 0 or vmax >= D_vec[m]:
            raise ValueError(
                f"Feature {m} has values outside [0, {D_vec[m]-1}]. "
                "Categorical values must start at 0 and respect D_categorical."
            )


# Gaussian probability density function.
def gaussian_pdf(x, mean, std):
    # Inputs:
    #    x: A scalar. The point at which to calculate the probability density.
    #    mean: A scalar. The mean of the Gaussian distribution.
    #    std: A scalar. The standard deviation of the Gaussian distribution.
    # Output:
    #    pdf: A scalar. The probability density at point x.

    # We guard std with a tiny epsilon to avoid division by zero.
    eps = 1e-9
    std = max(float(std), eps)
    return (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2) #pdf

def train_NBC(X, X_dtype, Y, L, D_categorical):
    
    # Train a Naïve Bayes Classifier (NBC).

    #Inputs:
    #    X: IxM matrix of variables.
    #    X_dtype: 'categorical' or 'continuous'.
    #    Y: Ix1 or (I,) vector of class labels (integers starting at 0).
    #    L: smoothing parameter (L=0 -> MLE; L>0 -> add-L/MAP for categorical conditionals).
    #    D_categorical: 1xM or (M,) vector of possible values per categorical feature (ignored for continuous).

    #Output:
    #    Model: This model should contain all the parameters required by the NBC to classify new samples.
    
    # basic shapes and hygiene
    X = np.asarray(X)
    Y = np.asarray(Y).ravel().astype(int)  # ensure 1-D and int
    I, M = X.shape

    # enforce Y is 0-based contiguous
    _validate_zero_based_labels(Y)

    # classes and prior
    classes = np.unique(Y)
    C = classes.size
    samples_in_classes = np.array([(Y == c).sum() for c in range(C)], dtype=float)
    prior_probabilities = samples_in_classes / float(I) # !maybe wrong

    if X_dtype == 'categorical':
        # D_categorical must be provided and respected
        if D_categorical is None:
            raise ValueError("D_categorical must be provided for categorical X.")
        D_vec = np.asarray(D_categorical).ravel().astype(int)
        if D_vec.shape[0] != M:
            raise ValueError("D_categorical must have one entry per feature (M,).")

        # enforce categorical value
        X = X.astype(int)
        _validate_categorical_ranges(X, D_vec)

        # Frequency tables: counts for ALL values 0..D_m-1 (even if unseen)
        # If some values never occur, they must still be present with count 0.
        frequency_tables = {}
        for m in range(M):
            Dm = D_vec[m]
            freq = np.zeros((Dm, C), dtype=float)
            for c, class_label in enumerate(classes):
                idx_c = (Y == class_label)
                counts = np.bincount(X[idx_c, m].astype(int), minlength=Dm).astype(float)
                freq[:, c] = counts
            frequency_tables[m] = freq

        # Likelihood tables with add-L smoothing (MAP); when L=0 -> exact MLE (zeros allowed)
        likelihood_tables = {}
        for m in range(M):
            Dm = D_vec[m]
            like = np.zeros((Dm, C), dtype=float)
            freq = frequency_tables[m]
            for c in range(C):
                denom = samples_in_classes[c] + L * Dm
                if denom == 0:  # degenerate: no samples for class c
                    like[:, c] = 1.0 / Dm
                else:
                    like[:, c] = (freq[:, c] + L) / denom
            likelihood_tables[m] = like

        model = {
            'prior_probabilities': prior_probabilities,
            'likelihood_tables': likelihood_tables,
            'classes': classes,
            'dtype': 'categorical',
            'D_vec': D_vec  # predict-time range checks
        }

    else:
        # Continuous: Gaussian NB with MLE mean/std
        X = X.astype(float)
        mean = np.zeros((M, C), dtype=float)
        std = np.zeros((M, C), dtype=float)
        for m in range(M):
            for c, class_label in enumerate(classes):
                idx_c = (Y == class_label)
                xmc = X[idx_c, m]
                if xmc.size == 0:
                    # fallback to global stats if no samples for class c
                    mean[m, c] = float(np.mean(X[:, m])) if I else 0.0
                    std[m, c] = max(float(np.std(X[:, m], ddof=0)) if I else 1.0, 1e-9)
                else:
                    mean[m, c] = float(np.mean(xmc))
                    std[m, c] = max(float(np.std(xmc, ddof=0)), 1e-9)  # guard

        model = {
            'prior_probabilities': prior_probabilities,
            'mean': mean,
            'std': std,
            'classes': classes,
            'dtype': 'continuous'
        }

    return model

def predict_NBC(model, X, X_dtype):
    # Method to predict the class of new samples using a previously trained Naive Bayes Classifier (NBC).
    # Inputs:
    # Predict classes for a JxM matrix X using a trained model.
    # X: A JxM matrix of variables.
    # X_dtype: A string describing the data type of X ('categorical' or 'continuous').

    # Output:
    # Returns a (J,) int array of predicted labels.

    X = np.asarray(X)
    J, M = X.shape
    classes = model['classes']
    C = len(classes)
    prior_probabilities = model['prior_probabilities']

    predictions = np.zeros(J, dtype=int)

    if X_dtype == 'categorical':
        likelihood_tables = model['likelihood_tables']
        D_vec = np.asarray(model['D_vec']).astype(int)

        # enforce ranges again at predict time
        if not np.issubdtype(X.dtype, np.integer):
            raise ValueError("Categorical X must be integer-typed.")
        for m in range(M):
            vmin, vmax = X[:, m].min(), X[:, m].max()
            if vmin < 0 or vmax >= D_vec[m]:
                raise ValueError(f"Predict-time: feature {m} has values outside [0, {D_vec[m]-1}].")

        for i in range(J):
            probs = np.array(prior_probabilities, dtype=float)
            for c in range(C):
                for m in range(M):
                    v = int(X[i, m])
                    probs[c] *= likelihood_tables[m][v, c]
            predictions[i] = int(np.argmax(probs))

    else:
        mean = model['mean']
        std = model['std']

        for i in range(J):
            probs = np.array(prior_probabilities, dtype=float)
            for c in range(C):
                for m in range(M):
                    probs[c] *= gaussian_pdf(float(X[i, m]), mean[m, c], std[m, c])
            predictions[i] = int(np.argmax(probs))

    return predictions

if __name__ == '__main__':
    # CLI
    parser = argparse.ArgumentParser(description='Naive Bayes Classifier (CS577 Assignment 2)')
    parser.add_argument('--type', type=str, default='categorical',
                        choices=['categorical', 'continuous'],
                        help="Data type of X: 'categorical' or 'continuous'")
    parser.add_argument('--xa', type=str, default='Assignment2_Data/DatasetA_X_categorical.csv')
    parser.add_argument('--ya', type=str, default='Assignment2_Data/DatasetA_Y.csv')
    parser.add_argument('--da', type=str, default='Assignment2_Data/DatasetA_D_categorical.csv')
    parser.add_argument('--xb', type=str, default='Assignment2_Data/DatasetB_X_continuous.csv')
    parser.add_argument('--yb', type=str, default='Assignment2_Data/DatasetB_Y.csv')
    args = parser.parse_args()

    X_dtype = args.type

    # Load data per branch
    if X_dtype == 'categorical':
        X = pd.read_csv(args.xa, header=None).to_numpy()
        Y = pd.read_csv(args.ya, header=None).to_numpy().ravel().astype(int)
        D = pd.read_csv(args.da, header=None).to_numpy().ravel().astype(int)
        # enforce notes early
        _validate_zero_based_labels(Y)
        X = X.astype(int)
        _validate_categorical_ranges(X, D)
    else:
        X = pd.read_csv(args.xb, header=None).to_numpy().astype(float)
        Y = pd.read_csv(args.yb, header=None).to_numpy().ravel().astype(int)
        _validate_zero_based_labels(Y)
        D = None  # not used for continuous

    # L sweep and evaluation
    Ls = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    runs = 100  # repeat 100 times
    mean_accuracy = np.zeros(len(Ls), dtype=float)

    for i, L in enumerate(Ls):
        acc = np.zeros(runs, dtype=float)
        for run in tqdm(range(runs), desc=f"L={L}"):
            # split and 75/25 per spec
            X_train, X_test, y_train, y_test = train_test_split(
                X, Y, test_size=0.25, shuffle=True, stratify=Y
            )
            model = train_NBC(X_train, X_dtype, y_train, L, D)
            predictions = predict_NBC(model, X_test, X_dtype)
            acc[run] = accuracy_score(y_test, predictions)
        mean_accuracy[i] = np.mean(acc)
        print(f"Mean Accuracy over {runs} runs for L={L}: {mean_accuracy[i]:.4f}")

    # Plot
    if PLOT_RESULTS:
        if not os.path.isdir('figures'):
            os.mkdir('figures')

        # Plot for current run (categorical or continuous depending on --type)
        plt.figure(figsize=(10, 6))
        plt.plot(Ls, mean_accuracy, marker='o')
        plt.xlabel('L')
        plt.ylabel('Mean Accuracy (100 runs, stratified 75/25)')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'figures/naive_bayes_classifier_{X_dtype}.png', dpi=200)
        plt.show()

        # Run the continuous version too (if not already done)
        if X_dtype == 'categorical':
            print("\n\nNow running continuous dataset for comparison...\n")

            # Load continuous dataset
            X = pd.read_csv(args.xb, header=None).to_numpy().astype(float)
            Y = pd.read_csv(args.yb, header=None).to_numpy().ravel().astype(int)
            _validate_zero_based_labels(Y)
            D = None  # not used for continuous

            mean_accuracy = np.zeros(len(Ls), dtype=float)
            for i, L in enumerate(Ls):
                acc = np.zeros(runs, dtype=float)
                for run in tqdm(range(runs), desc=f"Continuous | L={L}"):
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, Y, test_size=0.25, shuffle=True, stratify=Y
                    )
                    model = train_NBC(X_train, 'continuous', y_train, L, D)
                    predictions = predict_NBC(model, X_test, 'continuous')
                    acc[run] = accuracy_score(y_test, predictions)
                mean_accuracy[i] = np.mean(acc)
                print(f"[Continuous] Mean Accuracy over {runs} runs for L={L}: {mean_accuracy[i]:.4f}")

            # Plot continuous graph
            plt.figure(figsize=(10, 6))
            plt.plot(Ls, mean_accuracy, marker='o', color='blue')
            plt.xlabel('L')
            plt.ylabel('Mean Accuracy (100 runs, stratified 75/25)')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('figures/naive_bayes_classifier_continuous.png', dpi=200)
            plt.show()

