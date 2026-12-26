# Locality-Sensitive Hashing & MinHash (PySpark)

Implementation of MinHash signatures, Jaccard similarity estimation, LSH S-curve threshold evaluation, and a PySpark shingling pipeline.

## Contents

- `minhash_and_scurve.py` — MinHash signature computation, true vs. estimated Jaccard, and S-curve plot generation
- `spark_lsh.py` — PySpark shingling (with/without spaces), polynomial rolling hashes, MinHash signatures, and pairwise Jaccard similarity
- `assets/scurve_plot.png` — S-curve visualization
- `data/` — 14 small text documents for similarity comparison

## Key Concepts

- **Shingling**: short shingles increase recall; longer shingles increase precision.
- **MinHash**: estimates Jaccard similarity via shared minimum hash values.
- **Error bound**: \(N = (1 / \text{error})^2\) minhash functions for target error rate.
- **S-curve**: \(P(s) = 1 - (1 - s^r)^b\), threshold near \((1/b)^{1/r}\).

## Run

```bash
pip install -r requirements.txt
python minhash_and_scurve.py
python spark_lsh.py