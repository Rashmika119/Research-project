# FB15k-237 | E0 baseline and E2 residual refinement

[Run the comparison in Google Colab](https://colab.research.google.com/github/Rashmika119/Research-project/blob/main/notebooks/final_experiment.ipynb)

Choose a fresh GPU runtime, mount Drive and run all cells. The notebook fetches
main and reads experiment_config.yaml. E0 runs first. E2 uses a new process and
fresh weights. Default budget per model is 300 epochs, 17,100 updates and seed 0.
The report uses measured validation results. Test evaluation defaults to off.

- [Training, recovery and outputs](docs/EXPERIMENT_GUIDE.md)
- [Architecture equations](docs/ARCHITECTURE.md)
- [Comparison protocol](docs/RESEARCH_PROTOCOL.md)

Run python run_static_checks.py for offline tests including synthetic training.
Regenerate the notebook with python notebooks/build_final_experiment.py.
