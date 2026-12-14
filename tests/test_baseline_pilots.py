"""Pilot contracts, diagnostics and validation-only orchestration; optimizer mocked."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import yaml
from tests.helpers import tiny_data
from training.research_pipeline import ExperimentConfig, run_experiment
from training.baseline_pilots import pilot_config
from training.baseline_health import activation_stats, is_collapsed, assess

class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_primary_protocol_matches_successful_recovery(self):
        from training.ablation_study import make_config
        protocol = yaml.safe_load(Path('baseline_pilots.yaml').read_text())
        b = pilot_config(protocol, 'B_lower_lr_no_l2', 'unused')
        self.assertEqual((b.lr,b.l2_coefficient,b.epochs,b.eval_every),(.01,0,100,5))
        self.assertEqual(list(protocol['candidates']), ['B_lower_lr_no_l2'])
        self.assertEqual(protocol['run']['tag'], 'e0_recovery_b_100_v1')
        from training.ablation_study import budget
        self.assertEqual(budget(b)['optimizer_steps'],5700)
        self.assertTrue(b.baseline_pilot)
        primary = make_config(raw_dir='unused')
        self.assertTrue(primary.validation_only and primary.baseline_health)
        b.baseline_pilot = False
        self.assertEqual(primary, b)

    def test_health_detects_dead_relu_and_rejects_flat_metrics(self):
        h = activation_stats(torch.tensor([[-1.,-2.],[-3.,-4.]]))
        h['entity_max_difference'] = 0.
        self.assertTrue(is_collapsed(h))
        r = {'selected_health':h,'validation':{'MRR':.1,'Hits@10':.2,'Mean_tied_candidates':100},
             'initial_validation':{'MRR':.1,'Hits@10':.2},'candidate_entities':100,'best_epoch':1}
        self.assertFalse(assess(r)['screen_passed'])

    def test_pilot_never_scores_test_and_saves_separate_losses(self):
        import training.research_pipeline as pipeline
        data = tiny_data()
        cfg = ExperimentConfig(variant='baseline',warmup=0,epochs=5,validation_only=True,
                               lr=.01,optimizer='Adagrad',loss='regularized_logistic',
                               weight_decay=0.,l2_coefficient=0.,num_negatives=2,eval_every=5,
                               model={'encoder_type':'rgat','scorer_type':'complex','dim':8,
                                      'heads':1,'num_layers':2,'dropout':.2,'num_bases':None})
        original = pipeline.evaluate_filtered
        seen = []
        def evaluate(model,e,triples,*args,**kwargs):
            self.assertEqual(triples,data.valid)
            seen.append(triples)
            return original(model,e,triples,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline,'evaluate_filtered',side_effect=evaluate), patch('torch.optim.Adagrad.step'):
            result = run_experiment(cfg,directory,full_dataset=data)
            self.assertIsNone(result['test'])
            self.assertEqual(len(seen),3)
            self.assertEqual([r['epoch'] for r in result['history'] if 'validation' in r], [5])
            row = result['history'][-1]
            self.assertAlmostEqual(row['loss'],row['data_loss']+row['l2_loss'])
            self.assertIn('relu_zero_fraction',row['health'])
            self.assertNotIn('test,',(Path(directory)/'metrics.csv').read_text())
            self.assertTrue((Path(directory)/'last.pt').exists())

    def test_notebook_matches_builder(self):
        from notebooks.build_baseline_pilots_notebook import notebook
        nb=json.loads(Path('notebooks/e0_recovery_pilots.ipynb').read_text())
        self.assertEqual(nb,notebook())
        for c in nb['cells']:
            if c['cell_type']=='code':ast.parse(c['source'])
        self.assertIn("REPO_REF = 'experiment/e0-structural-baseline'",nb['cells'][4]['source'])

    def test_collapse_stops_after_saving_checkpoint(self):
        import training.research_pipeline as pipeline
        from training.baseline_health import BaselineCollapsed
        data = tiny_data()
        cfg = ExperimentConfig(variant='baseline', warmup=0, epochs=2, baseline_pilot=True,
                               eval_every=1, optimizer='Adagrad', weight_decay=0.,
                               model={'encoder_type':'rgat','scorer_type':'complex','dim':8,
                                      'heads':1,'num_layers':2,'dropout':.2,'num_bases':None})
        factory = pipeline.build_scratch_model
        def dead_model(*args, **kwargs):
            model = factory(*args, **kwargs)
            with torch.no_grad():
                model.encoder.layers[0].weight.zero_()
                model.encoder.layers[0].bias.fill_(-1.)
            return model
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline,'build_scratch_model',side_effect=dead_model), patch('torch.optim.Adagrad.step'):
            with self.assertRaises(BaselineCollapsed):
                run_experiment(cfg,directory,full_dataset=data)
            root = Path(directory)
            self.assertTrue((root/'last.pt').exists())
            self.assertFalse((root/'results.json').exists())
            self.assertEqual(json.loads((root/'collapse.json').read_text())['epoch'],1)
            self.assertEqual(torch.load(root/'last.pt',weights_only=True)['epoch'],1)
