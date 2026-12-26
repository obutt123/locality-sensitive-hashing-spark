"""PySpark pipeline: shingling, polynomial hashing, MinHashing, and Jaccard estimation."""

import os
import random
import re

import numpy as np
from numpy import uint32, uint64
from pyspark import SparkContext

DATA_GLOB = "data/*.txt"


def make_shingles(text, shingle_len, keep_spaces=False):
    text = text.lower()
    pattern = r"[^a-z\s]+" if keep_spaces else r"[^a-z]+"
    text = re.sub(pattern, "", text)
    for i in range(0, len(text) - shingle_len):
        yield text[i:i + shingle_len]


def generate_hash_params():
    A = random.getrandbits(64)
    P = random.getrandbits(64)
    while A >= P:
        A = random.getrandbits(64)
        P = random.getrandbits(64)
    return A, P


def string_hash(shingle, slen, A, P):
    tmp = uint64(ord(shingle[0]))
    for i in range(1, slen):
        tmp = (tmp * uint64(A) + uint64(ord(shingle[i]))) % uint64(P)
    return uint32(tmp & uint64(0xFFFFFFF))


def uint32_hash(stringhashes, A):
    for i in range(len(stringhashes)):
        stringhashes[i] = uint32((uint64(A) * uint64(stringhashes[i])) >> uint64(32))
    return stringhashes


def min_hash(hashes, minhash_A):
    result = []
    for A in minhash_A:
        result.append(min(uint32_hash(hashes, A)))
    return result


def run_experiment(sc, shingle_len=6, keep_spaces=False, num_minhashes=50):
    A_shingle, P_shingle = generate_hash_params()
    minhash_A = [random.getrandbits(64) for _ in range(num_minhashes)]

    def pipeline(file_pair):
        name = os.path.basename(file_pair[0])
        shingles = list(make_shingles(file_pair[1], shingle_len, keep_spaces))
        hashes = [int(string_hash(sh, shingle_len, A_shingle, P_shingle)) for sh in shingles if len(sh) == shingle_len]
        return name, min_hash(hashes, minhash_A)

    files = sc.wholeTextFiles(DATA_GLOB)
    minhashes = files.map(pipeline).cache()
    res = minhashes.collect()

    print(f"\n--- Config: shingle_len={shingle_len}, keep_spaces={keep_spaces}, minhashes={num_minhashes} ---")
    for name, sig in res[:3]:
        print(f"  {name}: {sig[:5]} ...")

    print("\nJaccard similarity matrix (selected pairs):")
    for i, (name1, sig1) in enumerate(res):
        row_matches = minhashes.map(
            lambda p: (p[0], float(np.mean(np.array(p[1]) == np.array(sig1))))
        ).collect()
        for name2, sim in row_matches[i + 1:]:
            if sim >= 0.05:
                print(f"  {name1:<20} vs {name2:<20}: {sim*100:.1f}%")
    minhashes.unpersist()


if __name__ == "__main__":
    sc = SparkContext("local", "LSHSimilarity")
    sc.setLogLevel("ERROR")

    # 1. Shingling preview
    files = sc.wholeTextFiles(DATA_GLOB)
    preview = files.map(lambda p: (os.path.basename(p[0]), list(make_shingles(p[1], 6, False))[:5])).take(3)
    print("Shingle preview (len=6):", preview)

    # 2. Error-rate bounds: N = (1 / error)^2
    for err in [0.3, 0.2, 0.1, 0.05]:
        print(f"Error {err} -> required minhashes: {int((1 / err) ** 2)}")

    # 3. Run 4 configurations with 50 minhashes
    for keep_spaces in [False, True]:
        for slen in [4, 6]:
            run_experiment(sc, shingle_len=slen, keep_spaces=keep_spaces, num_minhashes=50)

    sc.stop()