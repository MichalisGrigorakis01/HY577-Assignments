# HY-577 Assignment 4
#Michalis Grigorakis  csdp1456
# ===============================================================

# sample n = 25, n = 100 and n = 500 values for X and Y

import random
import math
import os
from typing import List, Tuple

# nice for visual
MAKE_PLOTS = True
if MAKE_PLOTS:
    import matplotlib.pyplot as plt

ALPHA   = 0.05   # significance threshold
REPEATS = 20     # n
PERMS   = 200
NS       = [25, 100, 500]

JOINTS = {
    "A": [[0.05, 0.10],
          [0.25, 0.60]],
    "B": [[0.08, 0.23],
          [0.17, 0.52]],
    "C": [[0.10, 0.20],
          [0.20, 0.50]],
    "D": [[0.10, 0.10],
          [0.10, 0.70]],
    "E": [[0.15, 0.10],
          [0.10, 0.65]],
    "F": [[0.45, 0.05],
          [0.05, 0.45]],
}

#cumulative distribution function
def sample_from_joint(joint: List[List[float]], n: int, rng: random.Random) -> List[Tuple[int,int]]:
    # -Draw n samples (X,Y) from a categorical distribution defined by joint in order to
    #   create synthetic datasets to evaluate the tests behavior across n.
    
    # -Flatten to [p00, p01, p10, p11] and make a cumulative distribution (CDF)
    probs = [joint[0][0], joint[0][1], joint[1][0], joint[1][1]]
    s = sum(probs)
    probs = [p/s for p in probs]  # normalize just in case
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)

    out = []
    for _ in range(n):
        u = rng.random()
        if u < cdf[0]:
            out.append((0, 0))
        elif u < cdf[1]:
            out.append((0, 1))
        elif u < cdf[2]:
            out.append((1, 0))
        else:
            out.append((1, 1))
    return out


def counts_2x2(pairs: List[Tuple[int,int]]) -> List[List[int]]:
    # Convert (x,y) samples into a 2x2 table of counts.
    n00 = n01 = n10 = n11 = 0
    for x, y in pairs:
        if x == 0 and y == 0: n00 += 1
        elif x == 0 and y == 1: n01 += 1
        elif x == 1 and y == 0: n10 += 1
        elif x == 1 and y == 1: n11 += 1
    return [[n00, n01], [n10, n11]]

# X^2 statistic
def statistic_2x2(counts: List[List[int]]) -> float:
    # -When both variables are categorical, the standard classical statistical test for independence is:
    # -Pearson’s x-Square Test of Independence, so:
    # -We Compute Pearson's x-square test statistic for independence in a 2x2 table in order to
    #   measure how far observed counts deviate from expected counts under independence.
    # -Large values => evidence against independence.
    """
    Formula: sum_{cells} (O - E)^2 / E, where E = (rowSum * colSum)/n
    """
    n00, n01 = counts[0]
    n10, n11 = counts[1]
    row0 = n00 + n01
    row1 = n10 + n11
    col0 = n00 + n10
    col1 = n01 + n11
    n = row0 + row1
    if n == 0:
        return 0.0

    e00 = row0 * col0 / n
    e01 = row0 * col1 / n
    e10 = row1 * col0 / n
    e11 = row1 * col1 / n

    x2 = 0.0
    for o, e in [(n00, e00), (n01, e01), (n10, e10), (n11, e11)]:
        if e > 0:
            x2 += (o - e) ** 2 / e
    return x2

def pvalue(x2: float) -> float:
    #Compute the exact p-value for a x-square statistic with df=1.
    return math.erfc(math.sqrt(x2 / 2.0))

def permutation_test(pairs: List[Tuple[int,int]], perms: int, rng: random.Random) -> float:
    # -Shuffles Y while keeping X fixed.
    # -For each shuffle, recompute the x-square statistic.
    # -Builds a data-driven null distribution without relying on the x-square approximation.
    # -Returns: p-value estimated as (count_ge + 1) / (perms + 1) for stability.

    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    obs_stat = statistic_2x2(counts_2x2(pairs))
    ge = 0
    for _ in range(perms):
        rng.shuffle(ys)
        perm_pairs = list(zip(xs, ys))
        perm_stat = statistic_2x2(counts_2x2(perm_pairs))
        if perm_stat >= obs_stat:
            ge += 1
    return (ge + 1) / (perms + 1)

def test():

    for name, joint in JOINTS.items():
        for n in NS:
            rng = random.Random(2025 + n)  # deterministic seeds by n
            pvals_x2 = []
            pvals_perm = []
            for _ in range(REPEATS):
                pairs = sample_from_joint(joint, n, rng)
                # x-square test
                x2 = statistic_2x2(counts_2x2(pairs))
                p_x2 = pvalue(x2)
                pvals_x2.append(p_x2)
                # Permutation test
                p_perm = permutation_test(pairs, perms=PERMS, rng=rng)
                pvals_perm.append(p_perm)

            # Quick textual summary
            rej_x2 = sum(p < ALPHA for p in pvals_x2)
            rej_perm = sum(p < ALPHA for p in pvals_perm)
            print(f"Table {name}, n={n}: x2 rejects {rej_x2}/{REPEATS}, perm rejects {rej_perm}/{REPEATS}")

if __name__ == "__main__":
    test()
