# E7 Shared C gated with embedding L2

[Open E7 in Colab](https://colab.research.google.com/github/Rashmika119/Research-project/blob/experiment/e7-gated-l2/notebooks/experiment.ipynb)

Choose a fresh GPU runtime and Run all. The notebook fetches experiment/e7-gated-l2
and loads experiment_config.yaml. The variant remains e5-gated-refinement because
E7 uses the E5 model unchanged. The E7 run tag isolates its checkpoints.

The default 100 epochs include 10 structural warmup epochs. To inspect the run
before continuing, set PAUSE_AT_30=True in section 5 before starting. Review
health_epoch30.json and section 6, then set it to False and rerun section 5.
Resume uses last.pt with matching source, environment and data. Benchmark or
E5 weights are never loaded. See [study details](docs/EXPERIMENTS.md).
