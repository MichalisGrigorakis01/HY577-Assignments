# Michalis Grigorakis csdp1456

# Exercise 2

import numpy as np
import math
import matplotlib.pyplot as plt

# ==================================================================================================
# a. Bayesian Theorem: 
#   - Ph: event that a photon package reaches an Earth detector
#         with probability P(Ph) = 1e-7
#
#   - C: event that the detector correctly reports a detection 
# 
#   So the question is what is the probability of P(Ph | C)
#
#   (i), (ii) 
#      - Given:
#          - P(not C | not Ph) =  0.10 (False Positive Rate)
#          - P(C | Ph)   =  0.85 (True Positive Rate) 
#      - Bayesian Theorem: P(A|B) = P(B|A)P(A) / P(B)
#           So in our case we have:
#               P(Ph | C) = (P(C | Ph) * P(Ph)) / P(C) 
#           Since we don't know P(C): P(C) = P(C∣Ph)P(Ph) + P(C∣¬Ph)P(¬Ph)
#               P(C) = P(C | Ph)*P(Ph) + P(C | Ω\Ph)*(1 - P(Ph))
#           So lastly we have:
#               P(Ph | C) = (P(C | Ph) * P(Ph)) / [P(C | Ph)*P(Ph) + P(C | Ω\Ph)*(1 - P(Ph))]
# ==================================================================================================

def ex2a() :
    prior_Ph = 1e-7 # Prior Probability
    fpr = 1 - 0.10 # False Positive Rate    P(not C | not Ph) = 0.10 => fpr = 0.90
    tpr = 0.85 # True Positive Rate,        P(C | Ph)

    p_ph_c = (tpr * prior_Ph) / (tpr * prior_Ph + fpr * (1-prior_Ph))

    print("Probability that detection is real:")
    print(f"P(Ph | C) = {p_ph_c:.2e}\n")

# ==================================================================================================
# b. Distribution of total energy of a package
#   - 100 photons
#   - {10, 20, 30, 40} electron-volts with an equal probability
# ==================================================================================================

def simulate_total_energies(n_photons = 100, n_packages = 2000) :
    energies = np.array([10,20,30,40], dtype=float)
    totals = []
    np.random.seed(42)

    for _ in range(n_packages):
        # Randomly sample photon energies for each package
        sample = np.random.choice(energies, size = n_photons)
        # Sum the energies to get the total energy and store it
        totals.append(np.sum(sample))
    
    # Plot  the histogram of total Package Energy
    plt.hist(totals, bins=30, density=True, alpha=0.7, color='blue')
    plt.title("Distribution of Total Package Energy")
    plt.xlabel("Total Energy (eV)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.show()
    return np.array(totals) 

#totals = simulate_total_energies()

# ==================================================================================================
# c.
#   - random probability
#   - μ = 1e-7
#   - σ = 9e-8
#   - P(Ph) ~ N(μ,σ)
#   - We need to reject negative values
#   - For each sampled prior p, compute P(Ph|C) via Bayes
# ==================================================================================================

def photon_reach_destribution() :
    m = 1e-7    # mean of prior
    s = 9e-8    # std of prior
    n_samples = 10000

    priors = np.random.normal(m,s,size = n_samples * 2)
    priors = priors[priors >= 0]
    if priors.size <n_samples:
        extra = np.random.normal(m,s,size = n_samples)
        priors = np.concatenate([priors,extra[extra >= 0]])
    priors = priors[:n_samples]


    tpr = 0.85     # P(C | Ph)
    fpr = 0.90     # P(C | not Ph) = 0.10 => fpr = 0.90

    # compute posteriors
    posteriors = (tpr * priors) / (tpr * priors + fpr * (1 - priors))
    print("Posterior mean:", f"{posteriors.mean():.2e}")
    print("Posterior std :", f"{posteriors.std(ddof=1):.2e}")

    #Plots
    plt.hist(posteriors, bins=40, color="skyblue", edgecolor="black")
    plt.xlabel("Posterior probability P(Ph | C)")
    plt.ylabel("Count")
    plt.title("Distribution of P(Ph | C)")
    plt.show()

    return posteriors

if __name__ == "__main__":
    ex2a()
    simulate_total_energies()
    photon_reach_destribution()