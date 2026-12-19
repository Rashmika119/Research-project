"""Generate the final full-dataset notebook without overwriting research evidence."""
import json
from pathlib import Path
RUNTIME_SETUP = r"""import os
import sys
import subprocess
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HOME'] = '/content/hf_cache'
os.environ['HF_HUB_CACHE'] = '/content/hf_cache/hub'
os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache/hub'
os.environ.pop('TRANSFORMERS_CACHE', None)
import torch
print('Python:', sys.version, '; PyTorch:', torch.__version__, '; CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'Select Runtime > Change runtime type > GPU.'
print('GPU:', torch.cuda.get_device_name(0))
print('Total GPU GiB:', torch.cuda.get_device_properties(0).total_memory / 2**30)
print('Free / total bytes:', torch.cuda.mem_get_info())
print('Keep GPU, packages and numerical policy consistent across both runs.')

torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
"""

REPOSITORY_SETUP = r"""from google.colab import drive
drive.mount('/content/drive')
SHARED_ROOT = Path('/content/drive/MyDrive/Research/scratch_pipeline_v1')
STAGE_ROOT = Path('/content/drive/MyDrive/Research/final_comparison')
os.environ['RESEARCH_MODEL_BACKUP'] = str(SHARED_ROOT / 'verified_roberta_backup')
REPO_URL = 'https://github.com/Rashmika119/Research-project.git'
REPO_REF = 'main'  # Fetch the latest pushed main; record its resolved commit below.
REPO_DIR = Path('/content/Research-project')
if not REPO_DIR.exists():
    subprocess.run(['git', 'clone', REPO_URL, str(REPO_DIR)], check=True)
dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO_DIR, text=True).strip()
assert not dirty, 'Repository has local edits. Preserve them before selecting the research commit.'
subprocess.run(['git', 'fetch', 'origin', REPO_REF], cwd=REPO_DIR, check=True)
subprocess.run(['git', 'checkout', '--detach', 'FETCH_HEAD'], cwd=REPO_DIR, check=True)
os.chdir(REPO_DIR)
assert Path('run_experiment.py').is_file(), 'Select the commit containing this full study.'
COMMIT = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
print('Exact repository SHA:', COMMIT)
import yaml
CONFIG_PATH = REPO_DIR/'experiment_config.yaml'
tag = yaml.safe_load(CONFIG_PATH.read_text())['run_tag']
assert tag and all(c.isalnum() or c in '_-' for c in tag)
RUN_ROOT = STAGE_ROOT/tag
RUN_ROOT.mkdir(parents=True,exist_ok=True)
LOCK = RUN_ROOT / 'dependencies.txt'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(LOCK if LOCK.exists() else Path('requirements.txt'))], check=True)
# The lock covers packages used by run identity. CUDA/Python are provided by Colab:
# a changed runtime must be made compatible, never silently accepted for resume.
import importlib.metadata as metadata
packages = ('torch', 'torch-geometric', 'transformers', 'huggingface-hub', 'safetensors',
            'numpy', 'matplotlib', 'pandas', 'pyyaml', 'nbformat', 'ipython')
versions = {name: metadata.version(name) for name in packages}
print('Package versions:', versions)
fresh_torch = subprocess.check_output([sys.executable, '-c', 'import torch; print(torch.__version__)'], text=True).strip()
assert str(torch.__version__) == fresh_torch, 'PyTorch changed during installation; restart runtime and rerun setup.'
if not LOCK.exists():
    LOCK.write_text(''.join(f'{name}=={version}\n' for name, version in versions.items()))
print('Persistent dependency lock:', LOCK)
print('Verified weights load locally from:', os.environ['HF_HUB_CACHE'])
"""


def notebook():
    cells=[]
    def add(text,code=False):
        cell=dict(cell_type='code' if code else 'markdown',metadata={},source=text.strip()+'\n',id=f'final-{len(cells):02d}')
        if code:
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add("""# FB15k-237  /  E0 and E2
Use a fresh Colab GPU runtime and **Run all**. The main branch YAML controls both runs.
The default is 300 epochs per model, seed 0. Test scoring is off. Keep your Drive
folder and pin the printed commit if main changes before you resume.""")
    add('## 1. GPU and runtime')
    add(RUNTIME_SETUP,True)
    add('## 2. Mount Drive and fetch main')
    add(REPOSITORY_SETUP,True)
    add('## 3. Check configuration, dataset and model diagrams')
    add("""import pandas as pd
import json
from IPython.display import display, Image, Markdown
from training.process import run_logged
from training.comparison import load, folder
p=load(CONFIG_PATH)
print(yaml.safe_dump(p,sort_keys=False))
print('Output directory',RUN_ROOT)
def stage(name):
    run_logged([sys.executable,'-u','run_experiment.py','--config',str(CONFIG_PATH),
                '--data',str(SHARED_ROOT/'data'),'--output-dir',str(RUN_ROOT),'--stage',name],
               RUN_ROOT/'logs'/f'{name}.log')
def picture(path):
    display(Image(filename=str(path),width=1000))
comparison_dir=RUN_ROOT/'comparison'
stage('prepare')
display(pd.DataFrame([json.loads((RUN_ROOT/'dataset_statistics.json').read_text())]))
picture(comparison_dir/'figures/architecture_comparison.png')
def show_run(model):
    for seed in p['seeds']:
        path=folder(RUN_ROOT,model,seed)
        r=json.loads((path/'results.json').read_text())
        display(pd.DataFrame([dict(model=model,seed=seed,best_epoch=r['best_epoch'],
                loss=r['history'][-1]['loss'],updates=r['optimizer_steps'],
                hours=r['duration_seconds']/3600,mean_epoch_seconds=sum(h['epoch_seconds'] for h in r['history'])/len(r['history']),
                peak_GiB=r['peak_gpu_memory_bytes']/2**30,**r['validation'],**r['architecture_diagnostics'])]).T)
        for figure in ('training_loss','validation','gpu_memory'):
            picture(path/'figures'/(figure+'.png'))""",True)
    add('## 4. Optional offline regression tests')
    add("""RUN_CHECKS=False
if RUN_CHECKS:
    run_logged([sys.executable,'run_static_checks.py'],RUN_ROOT/'logs/checks.log')""",True)
    add('## 5. E0 structural baseline\nValidation runs every five epochs by default. The worker exits and releases model memory before E2.')
    add("stage('E0')\nshow_run('E0')",True)
    add('## 6. E2 residual refinement\nThe new worker verifies frozen RoBERTa, prepares the pooled text cache and trains independently.')
    add("stage('E2')\nshow_run('E2')",True)
    add('## 7. Compare selected checkpoints\nOptional held-out scoring runs here only when enabled in YAML. The figures and tables below are calculated from saved runs.')
    add("""stage('report')
display(Markdown((comparison_dir/'research_report.md').read_text()))
for csv in sorted(comparison_dir.glob('*.csv')):
    if not p['test_evaluation'] and csv.name.startswith('test_'):
        continue
    print(csv.name)
    display(pd.read_csv(csv))
for img in sorted((comparison_dir/'figures').glob('*.png')):
    if img.name.startswith('architecture') or (img.name.startswith('test_') and not p['test_evaluation']):
        continue
    picture(img)
print('Reports and vector PDFs saved in',comparison_dir)""",True)
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='final_experiment.ipynb'),
                kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=cells)


if __name__ == '__main__':
    Path(__file__).with_name('final_experiment.ipynb').write_text(
        json.dumps(notebook(),indent=2,ensure_ascii=False)+'\n',encoding='utf8')
