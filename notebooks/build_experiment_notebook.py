"""Build the branch-specific Colab launcher in main's notebook format."""
import json
from pathlib import Path
import yaml
from notebooks.build_fb15k_baseline_notebook import notebook as baseline_notebook


def notebook():
    protocol=yaml.safe_load((Path(__file__).resolve().parents[1]/'experiment_config.yaml').read_text())
    n=baseline_notebook()
    def setcell(index,source):n['cells'][index]['source']=source.strip()+'\n'
    setcell(0,f"# Experiment E{protocol['experiment']}: {protocol['name']}\n"
              "Full FB15k-237, packed width32 (complex16),seed0,100 epochs. "
              "Settings come from root experiment_config.yaml. Section5 alone launches training. "
              "No new graph-memory optimizations; retain main's full-graph update procedure.")
    setup=n['cells'][4]['source'].replace("REPO_REF = 'main'",f"REPO_REF = {protocol['branch']!r}")
    setup=setup.replace('baseline_config.yaml','experiment_config.yaml').replace('run_baseline_fb15k.py','run_experiment.py')
    setup=setup.replace("Path('/content/drive/MyDrive/Research/fb15k_baseline_300')","Path('/content/drive/MyDrive/Research/controlled_ablation')")
    setcell(3, '## 2. Fetch the experiment branch, mount Drive and install dependencies')
    setcell(4,setup.replace('latest pushed main','latest experiment branch'))
    setcell(6,'''import json
import pandas as pd
from datetime import datetime
from IPython.display import display, Image, Markdown
from training.ablation_study import make_config, load_protocol, verify_manifest, budget
from training.experiment_io import prepare_data, write_json, environment
from training.process import run_logged
EXPERIMENT_DIR=RUN_ROOT/'runs'
RAW_DIR=SHARED_ROOT/'data'/'fb15k237'
TEXT_DIR=SHARED_ROOT/'data'/'text_fb15k237'
POOLED_CACHE=SHARED_ROOT/'pooled_text_cache'
MANIFEST=EXPERIMENT_DIR/'dataset_manifest.json'
LOG_DIR=RUN_ROOT/'logs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
LOG_DIR.mkdir(parents=True,exist_ok=True)
SKIP_COMPLETED=True
RESUME_INTERRUPTED=True
RUN_STATIC_CHECKS=False
protocol=load_protocol(CONFIG_PATH)
cfg=make_config(CONFIG_PATH,RAW_DIR,TEXT_DIR)
print('Fetched configuration:',protocol)
display(pd.DataFrame([budget(cfg)]))
data,graph,known_train,manifest=prepare_data(str(RAW_DIR),0,0,MANIFEST,dataset='fb15k237')
verify_manifest(manifest)
assert len(graph.edge_type)==544230
assert set(data.train)==set(known_train)
write_json(LOG_DIR/'environment.json',environment())
write_json(LOG_DIR/'requested_configuration.json',protocol)
write_json(RUN_ROOT/'dataset_statistics.json',manifest['statistics'])
if cfg.variant != 'baseline':
    from models.pretrained import prepare_pretrained
    prepared=prepare_pretrained(cfg.lm_name)
    write_json(LOG_DIR/'pretrained_files.json',{'revision':prepared.revision,'files':prepared.files})
print('Persistent output:',EXPERIMENT_DIR)
del data,graph,known_train,manifest
''')
    setcell(9,'''## 5. Train this experiment
Full-graph encoding is recomputed each optimizer update, as on main.
Batch size 4,831; 57 updates per epoch; final batch 1,579.
AdaGrad LR 0.01, embedding L2 0.01. Validate and save last.pt every five epochs. Select best.pt by validation MRR without scoring test triples.
Epochs 1-10 train the graph only. Epochs 11-100 add cached RoBERTa features and shared RGAT refinement.
Warmup validation is diagnostic. Epoch 15 is the first eligible best checkpoint.
The default run continues after printing epoch 30 diagnostics. Set PAUSE_AT_30=True to stop there.
To continue set it back to False and rerun section 5. Resume requires the same code, YAML, package environment and run tag.
'''.replace('101? No: ',''))
    setcell(10,'''PAUSE_AT_30=False
command=[sys.executable,'-u','run_experiment.py','--config',str(CONFIG_PATH),
         '--output-dir',str(EXPERIMENT_DIR),'--raw-dir',str(RAW_DIR),
         '--text-dir',str(TEXT_DIR),'--cache-dir',str(POOLED_CACHE)]
if PAUSE_AT_30:command.append('--pause-at-30')
if SKIP_COMPLETED:command.append('--skip-completed')
if RESUME_INTERRUPTED:command.append('--resume')
run_logged(command,LOG_DIR/'training.log')
''')
    setcell(12,'''from training.ablation_reports import PLOTS
history_path=EXPERIMENT_DIR/'run/history.json'
if history_path.exists():
    history=json.loads(history_path.read_text())
    display(pd.DataFrame([{'epoch':h['epoch'], **h['validation']} for h in history if 'validation' in h]))
    if len(history)>=30:
        print('E5 reference MRR at epoch 30: 0.178201. E7:',history[29]['validation']['MRR'])
    display(pd.DataFrame([{k:v for k,v in h.items() if k not in ('step_losses','validation')} for h in history]).tail(10))
if (EXPERIMENT_DIR/'summary.json').exists():
    display(pd.read_csv(EXPERIMENT_DIR/'metrics.csv'))
    display(Markdown((EXPERIMENT_DIR/'research_analysis.md').read_text()))
    for name in PLOTS:display(Image(filename=str(EXPERIMENT_DIR/(name+'.png'))))
else:print('No completed report yet; training may still be in progress.')
''')
    setcell(13,'## 7. Regenerate reports without training')
    setcell(14,'''result_path=EXPERIMENT_DIR/'run/results.json'
if result_path.exists():
    from training.ablation_reports import report
    report(EXPERIMENT_DIR,json.loads(result_path.read_text()))
else:print('Complete this experiment before generating final reports.')
''')
    n['metadata']['colab']['name']='experiment.ipynb'
    for i,c in enumerate(n['cells']):c['id']=f'ablation-{i:03d}'
    return n
