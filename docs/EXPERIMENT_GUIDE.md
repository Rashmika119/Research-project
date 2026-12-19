# Run and recover

Open notebooks/final_experiment.ipynb on a fresh GPU and run all cells.
Keep Drive mounted. If main changes, set REPO_REF in section 2 to the recorded
commit when resuming. Match the GPU, dependency lock, data and settings.

MyDrive/Research/final_comparison/<run_tag> holds the resolved commit, configuration,
environment, statistics, manifest, logs and comparison. Each E0 or E2 seed folder
has last.pt, best.pt, metrics, histories, results.json and PNG/PDF figures.
Shared data and text caches live under Research/scratch_pipeline_v1.
Recovery commits every five epochs. Run all again to skip verified completed
runs and restore last.pt. Work after that checkpoint is repeated. Use a fresh
run_tag after changing training settings or seeds.

Local CUDA launch after installing requirements.txt

    python run_experiment.py --output-dir results/fb15k237_e0_e2_300_v1 --data data/raw

Use --stage report to regenerate figures after both models finish. To evaluate
held-out test data enable test_evaluation in the YAML and rerun on a matching
runtime after freezing the training settings. Test scoring uses best.pt.
