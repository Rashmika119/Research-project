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

## Completed five-epoch GPU pilots (user-provided notebook)

Source: Desktop/e0_recovery_pilots.ipynb saved outputs, code d3be733, Tesla T4,
Python3.13.18/PyTorch2.14.1+cu130. Full FB15k-237, seed0, unchanged architecture.
All three completed 285 updates. Test scoring was disabled.

| Candidate | LR | L2 | Validation MRR | Hits@1 | Hits@10 | ReLU zero fraction | Mean ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.01 | 0.01 | 0.091623 | 0.060336 | 0.140034 | 0.216956 | 1.026861 |
| B | 0.01 | 0 | 0.110268 | 0.042258 | 0.243085 | 0.028190 | 1.026404 |
| C | 0.5 | 0 | 0.003582 | 0.001625 | 0.002595 | 0.979622 | 1861.324219 |

All selected epoch5. A/B passed the preliminary screen, C failed. This confirms
five-epoch GPU execution; it does not establish 20/100-epoch stability. Lower LR
restored learning even with original L2. Disabling L2 alone at LR0.5 was inadequate.
B leads on MRR/Hits@10, but A leads on Hits@1. Keep both for longer confirmation.
The notebook's legacy phrase 'requires GPU verification' is superseded by this
actual GPU evidence; the assessment wording now refers to the recorded device.
