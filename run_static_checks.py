import os
import subprocess
import sys

if __name__ == '__main__':
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1')
    env.pop('RESEARCH_MODEL_BACKUP', None)
    raise SystemExit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-v'], env=env))
