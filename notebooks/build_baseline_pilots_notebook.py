"""E0 validation-only recovery pilots, fetched from the E0 branch."""
from notebooks.build_experiment_notebook import notebook as experiment

def notebook():
    n = experiment()
    def cell(i, text):
        n['cells'][i]['source'] = text.strip() + '\n'
    cell(0, "# E0 recovery: 20-epoch confirmation\nA and B each start from scratch for 20 epochs in new output folders. Fresh full-FB15k-237 runs; unchanged RGAT architecture. Validation only; no test scoring. Root baseline_pilots.yaml controls candidates. A screening pass is provisional, not a final result.")
    cell(3, '## 2. Fetch E0, mount Drive and install dependencies')
    cell(4, n['cells'][4]['source'].replace('experiment_config.yaml', 'baseline_pilots.yaml').replace('latest pushed main', 'latest pushed E0 branch'))
    cell(6, """import json
import pandas as pd
from IPython.display import display
from training.baseline_pilots import pilot_config
from training.ablation_study import budget, verify_manifest
from training.experiment_io import prepare_data
from training.process import run_logged
RAW_DIR = SHARED_ROOT/'data'/'fb15k237'
protocol = yaml.safe_load(CONFIG_PATH.read_text())
LOG_DIR = RUN_ROOT/'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
RUN_STATIC_CHECKS = True
configs = {name: pilot_config(protocol, name, RAW_DIR) for name in protocol['candidates']}
display(pd.DataFrame([{'candidate': name, 'lr': cfg.lr, 'l2': cfg.l2_coefficient, **budget(cfg)} for name, cfg in configs.items()]))
data, graph, known, manifest = prepare_data(str(RAW_DIR), 0, 0, RUN_ROOT/'dataset_manifest.json', dataset='fb15k237')
verify_manifest(manifest)
del data, graph, known, manifest
print('Pilot outputs:', RUN_ROOT)
""")
    cell(9, '## 5. Run independent pilots\nEach candidate starts from scratch in its own directory. Resume only an interrupted run with identical code/config/environment. A diagnosed collapse is recorded and the next candidate runs. Other errors stop execution. No automatic settings changes. Validation every epoch; test is not scored.')
    cell(10, """for candidate in protocol['candidates']:
    command = [sys.executable, '-u', 'run_baseline_pilots.py', '--config', str(CONFIG_PATH),
               '--candidate', candidate, '--output-dir', str(RUN_ROOT/candidate),
               '--raw-dir', str(RAW_DIR), '--resume', '--skip-completed']
    run_logged(command, LOG_DIR/(candidate+'.log'))
""")
    cell(11, '## 6. Compare validation-only pilot evidence')
    cell(12, """rows = []
for candidate in protocol['candidates']:
    path = RUN_ROOT/candidate/'pilot_summary.json'
    if path.exists():
        summary = json.loads(path.read_text())
        rows.append({'candidate': candidate, **{k:v for k,v in summary.items() if k not in ('settings','environment','health')}})
        if 'health' in summary: print(candidate, summary['health'])
display(pd.DataFrame(rows))
print('Do not promote settings automatically. Compare A and B over the complete 20 epochs, then confirm the selected configuration for 100 epochs from scratch. Use new YAML run tags and output directories for changed budgets. GPU verification is separate from CPU evidence.')
""")
    cell(13, '## 7. Plot learning and health')
    cell(14, """import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for candidate in protocol['candidates']:
    path = RUN_ROOT/candidate/'run'/'history.json'
    if not path.exists(): continue
    history = json.loads(path.read_text())
    x = [h['epoch'] for h in history]
    axes[0].plot(x, [h['data_loss'] for h in history], label=candidate+' data')
    axes[0].plot(x, [h['l2_loss'] for h in history], '--', label=candidate+' L2')
    axes[1].plot(x, [h['validation']['MRR'] for h in history], label=candidate)
    axes[2].plot(x, [h['health']['relu_zero_fraction'] for h in history], label=candidate)
for ax, title in zip(axes, ['Separated losses', 'Validation MRR', 'Zero fraction after ReLU']):
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=.2)
plt.tight_layout(); plt.show()
""")
    n['metadata']['colab']['name'] = 'e0_recovery_pilots.ipynb'
    for i, c in enumerate(n['cells']): c['id'] = f'e0-pilot-{i:03d}'
    return n
