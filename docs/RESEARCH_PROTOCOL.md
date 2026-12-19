# Matched comparison

Full FB15k-237 has 14,541 entities and 237 relations with 272,115 train,
17,535 validation and 20,466 test triples. Both models use seed 0, width 32,
one head, dropout 0.2, 4,831 positives per batch and 10 negatives per positive.
There are 57 updates per epoch including the last 1,579 positives. Use mean
logistic loss, AdaGrad 0.01, clipping 1, zero explicit L2 and zero weight decay.

Choose the first highest scheduled validation MRR at epochs 5 through 300.
Initial validation is diagnostic. Filtered head and tail ranking uses average
exact ties. All known positives are filtered for evaluation only. Both models
finish before optional held-out evaluation. Reports check paired initial weights,
manifest and numerical policy. Seeds are paired with sample standard deviations
for multiple runs. Relative changes use E0 as denominator. Single-seed results
do not establish statistical significance. Runtime includes worker setup and
evaluation. GPU memory measures peak PyTorch allocation and reservation.
