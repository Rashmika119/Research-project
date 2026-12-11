# E0 recovery evidence

Original T4 E0 run (4bc18e1): full FB15k-237, width32, AdaGrad0.5, L2=0.01.
Drive checkpoint audit on CPU using the saved full graph confirmed:

| Measurement | best.pt epoch5 | last.pt epoch100 |
|---|---:|---:|
| Maximum pre-ReLU activation | -0.546435 | -0.557154 |
| Zero fraction after ReLU | 1.0 | 1.0 |
| Maximum difference between final entity vectors | 0 | 0 |
| Input entity norm | 0.325387 | 0.001415 |

The dead-ReLU failure is confirmed. The relative causal roles of learning rate
and L2 still require controlled pilots.

## Local recovery attempt

A five-epoch full-dataset CPU pilot was attempted with AdaGrad0.01, L2=0,
unchanged architecture, batch4831 and 10 negatives. Initial validation MRR was
0.000410235, with ReLU zero fraction0.511257 and distinct entity embeddings.
Backpropagation failed with RuntimeError: bad allocation before completing an
epoch. No learned recovery result is claimed. No test scoring was performed.
This machine has no CUDA GPU. Local artifacts are retained under the gitignored
experiments/research/e0_recovery_cpu_v1/B_lower_lr_no_l2 directory.

Run notebooks/e0_recovery_pilots.ipynb on Colab GPU for actual candidate evidence.
No settings have been promoted to the final study based on this failed CPU run.
