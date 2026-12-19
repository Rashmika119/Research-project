import ast
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat
import torch

from notebooks.build_final_experiment import notebook
from training.comparison import make_config, load, main
from training.research_pipeline import run_experiment
from training.variants import build_scratch_model
from tests.helpers import fake_lm, tiny_data, make_tokens


class ComparisonTests(unittest.TestCase):
    def test_notebook(self):
        n=json.loads(Path('notebooks/final_experiment.ipynb').read_text(encoding='utf8'))
        self.assertEqual(n,notebook())
        nbformat.validate(nbformat.from_dict(n))
        code=''.join(c['source'] for c in n['cells'] if c['cell_type']=='code')
        ast.parse(code)
        self.assertIn("REPO_REF = 'main'",code)
        self.assertLess(code.index("stage('E0')"),code.index("stage('E2')"))
        self.assertLess(code.index("stage('E2')"),code.index("stage('report')"))

    def test_order(self):
        import sys
        with tempfile.TemporaryDirectory() as d, patch.object(sys,'argv',[
                'run_experiment.py','--data',d,'--output-dir',d]), patch(
                'training.comparison.prepare_data',return_value=(None,None,None,{'statistics':{}})), patch(
                'training.comparison.verify_manifest'), patch('training.figures.architectures'), patch(
                'training.comparison.run_logged') as logged, patch('training.comparison.paired',
                return_value={}), patch('training.figures.comparison'):
            main()
            commands=[call.args[0] for call in logged.call_args_list]
            self.assertEqual([c[c.index('--worker')+1] for c in commands],['E0','E2'])
            self.assertTrue(all('--test-only' not in c for c in commands))

    def test_settings(self):
        a,b=make_config(),make_config('E2')
        self.assertEqual((a.epochs,a.eval_every,a.train_batch_size,a.warmup),(300,5,4831,0))
        self.assertEqual(replace(b,variant='baseline',text_dir='',lm_name=''),a)
        self.assertFalse(load()['test_evaluation'])

    @patch('models.frozen_lm.load_pretrained_model',side_effect=fake_lm)
    def test_e2_equation(self,_):
        model=build_scratch_model('e2-residual-refinement',4,2).eval()
        edges=torch.tensor([[0,1,2,3,1,2,3,0],[1,2,3,0,0,1,2,3]])
        types=torch.tensor([0,1,0,1,2,3,2,3])
        a,b=make_tokens(4),make_tokens(2)
        x,y=[model.bridge.lm.encode_text(**t) for t in (a,b)]
        e,r=model(edges,types,torch.arange(4),torch.arange(2),a,b,edges,2,x,y)
        h=model.structural.encode(edges,types)
        u=h+model.bridge(pooled=x)
        torch.testing.assert_close(e,u+model.structural.refine(u,edges,types))
        torch.testing.assert_close(r,model.structural.scorer.relation_emb.weight+model.bridge(pooled=y))
        self.assertFalse(any('gate' in k for k,_ in model.named_parameters()))
        (e.square().sum()+r.square().sum()).backward()
        self.assertTrue(any(p.grad is not None for p in model.bridge.lm_to_kg.parameters()))
        self.assertTrue(all(p.grad is None for p in model.bridge.lm.parameters()))

    @patch('models.frozen_lm.load_pretrained_model',side_effect=fake_lm)
    def test_synthetic_pair(self,_):
        from training.figures import comparison
        torch.set_num_threads(1)
        runs={}
        data=tiny_data()
        with tempfile.TemporaryDirectory() as directory:
            for m in ('E0','E2'):
                cfg=replace(make_config(m),epochs=2,eval_every=1,num_negatives=2)
                path=Path(directory)/m
                opts=dict(full_dataset=data,tokens=None if m=='E0' else (make_tokens(12),make_tokens(3)))
                result=run_experiment(cfg,path,**opts)
                self.assertIsNone(result['test'])
                from training.experiment_io import save_checkpoint
                other=path.parent/(m+'-resumed')
                def stop(file, state):
                    save_checkpoint(file,state)
                    if file.name=='last.pt' and state['epoch']==1:
                        raise InterruptedError()
                with patch('training.research_pipeline.save_checkpoint',side_effect=stop), self.assertRaises(InterruptedError):
                    run_experiment(cfg,other,**opts)
                resumed=run_experiment(cfg,other,resume=True,**opts)
                self.assertEqual(resumed['validation'],result['validation'])
                original,recovered=[torch.load(d/'last.pt',map_location='cpu',weights_only=True)
                                    for d in (path,other)]
                for key in ('model_state','optimizer_state','optimizer_steps','best_epoch'):
                    torch.testing.assert_close(original[key],recovered[key],rtol=0,atol=0)
                self.assertEqual(run_experiment(cfg,path,skip_completed=True,**opts)['run_id'],result['run_id'])
                result['test']=run_experiment(cfg,path,test_only=True,**opts)
                runs[m,0]=result
            self.assertEqual(runs['E0',0]['initial_structural_sha256'],runs['E2',0]['initial_structural_sha256'])
            from training.figures import individual
            import os
            from contextlib import nullcontext
            render=os.environ.get('RENDER_TEST')=='1'
            with nullcontext() if render else patch('matplotlib.figure.Figure.savefig'):
                individual(Path(directory)/'E2','E2',runs['E2',0])
                comparison(Path(directory),runs,[0])
            if render:
                self.assertGreaterEqual(len(list((Path(directory)/'figures').glob('*.pdf'))),15)
            self.assertTrue((Path(directory)/'test_metrics_comparison.csv').exists())
