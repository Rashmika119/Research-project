"""E0 settings and validation-only orchestration; optimizer mocked."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from tests.helpers import tiny_data
from training.research_pipeline import ExperimentConfig, run_experiment

class E0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_primary_protocol_matches_successful_recovery(self):
        from training.ablation_study import make_config
        cfg = make_config()
        self.assertEqual((cfg.lr, cfg.l2_coefficient, cfg.epochs, cfg.eval_every), (.01, 0, 100, 5))
        self.assertTrue(cfg.validation_only)

    def test_baseline_never_scores_test_and_saves_separate_losses(self):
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
            self.assertNotIn('test,',(Path(directory)/'metrics.csv').read_text())
            self.assertTrue((Path(directory)/'last.pt').exists())
