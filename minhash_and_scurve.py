"""MinHash signatures, Jaccard similarity estimation, and LSH S-curve evaluation."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("assets", exist_ok=True)


def run_minhash_matrix():
    matrix = np.array([
        [1, 0, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [1, 0, 1, 0],
        [1, 1, 1, 0],
        [0, 0, 1, 0],
    ])
    hash_funcs = [
        lambda x: (2 * x + 1) % 6,
        lambda x: (3 * x + 2) % 6,
        lambda x: (5 * x + 2) % 6,
    ]

    signatures = []
    for col_idx in range(4):
        col = matrix[:, col_idx]
        ones = np.where(col == 1)[0]
        sig = [min(h(r) for r in ones) for h in hash_funcs]
        signatures.append(sig)
        print(f"S{col_idx + 1} signature: {sig}")

    print("\nPermutation check:")
    for i, h in enumerate(hash_funcs, 1):
        vals = [h(x) for x in range(6)]
        print(f"  h{i}: {vals} -> permutation={len(set(vals)) == 6}")

    def jaccard(c1, c2):
        inter = np.sum((c1 == 1) & (c2 == 1))
        union = np.sum((c1 == 1) | (c2 == 1))
        return inter / union if union else 0.0

    def jaccard_est(s1, s2):
        return np.mean([a == b for a, b in zip(s1, s2)])

    print("\nTrue vs Estimated Jaccard:")
    for i in range(4):
        for j in range(i + 1, 4):
            true_j = jaccard(matrix[:, i], matrix[:, j])
            est_j = jaccard_est(signatures[i], signatures[j])
            print(f"  S{i+1}-S{j+1}: true={true_j:.3f}, est={est_j:.3f}, err={abs(true_j-est_j):.3f}")


def run_scurve():
    s = np.linspace(0, 1, 1000)
    configs = [(3, 10, "blue"), (7, 20, "red"), (5, 40, "green")]

    plt.figure(figsize=(12, 8))
    for r, b, color in configs:
        p = 1 - (1 - s ** r) ** b
        plt.plot(s, p, color=color, linewidth=2, label=f"r={r}, b={b}")

        idx = np.argmin(np.abs(p - 0.5))
        s_actual = s[idx]
        s_est = (1 / b) ** (1 / r)
        print(f"(r={r}, b={b}): actual s={s_actual:.4f}, estimate={s_est:.4f}, diff={abs(s_actual-s_est):.4f}")

    plt.axhline(0.5, color="gray", linestyle="--", alpha=0.6)
    plt.xlabel("Jaccard Similarity (s)")
    plt.ylabel("Probability of Becoming a Candidate")
    plt.title("LSH S-Curve: 1 - (1 - s^r)^b")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("assets/scurve_plot.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_minhash_matrix()
    print()
    run_scurve()